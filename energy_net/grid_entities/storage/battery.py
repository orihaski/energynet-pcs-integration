from typing import Any, Dict, Optional, Tuple
import numpy as np

from energy_net.foundation.grid_entity import ElementaryGridEntity
from energy_net.foundation.dynamics import EnergyDynamics
from energy_net.foundation.model import State, Action


class Battery(ElementaryGridEntity):
    """
    Battery component managing energy storage.
    """

    def __init__(self, dynamics: EnergyDynamics, config: Dict[str, Any]):
        """
        Initializes the Battery with dynamics and configuration parameters.

        Args:
            dynamics (EnergyDynamics): The dynamics defining the storage's behavior.
            config (Dict[str, Any]): Configuration parameters for the storage.
                Optional parameters with defaults:
                - min: Minimum energy level (default: 0.0)
                - max: Maximum energy level (default: inf)
                - charge_rate_max: Maximum charge rate (default: inf)
                - discharge_rate_max: Maximum discharge rate (default: inf)
                - inverter_power_max: Maximum net power through the inverter in
                  either direction, shared by all actions of a step (default: inf)
                - init: Initial energy level (default: 0.0)
                - dt_hours: Duration of a simulation step in hours (default: 1.0)
                Efficiencies are not accepted here; they belong to the dynamics.

        Raises:
            ValueError: If config contains an efficiency parameter,
                or if dt_hours or inverter_power_max is not positive,
                or if the dynamics have a charge taper or inverter losses
                but the power limit that they depend on is not set.
        """
        super().__init__(dynamics)

        for key in ('charge_efficiency', 'discharge_efficiency'):
            if key in config:
                raise ValueError(
                    f"'{key}' must be set in the dynamics' model_parameters, "
                    "not in the Battery config."
                )

        # Set parameters with least restrictive defaults
        self.energy_min: float = config.get('min', 0.0)
        self.energy_max: float = config.get('max', float('inf'))
        self.charge_rate_max: float = config.get('charge_rate_max', float('inf'))
        self.discharge_rate_max: float = config.get('discharge_rate_max', float('inf'))
        self.inverter_power_max: float = config.get('inverter_power_max', float('inf'))
        if not self.inverter_power_max > 0:
            raise ValueError("inverter_power_max must be positive.")
        self.initial_energy: float = config.get('init', 0.0)
        self.dt_hours: float = config.get('dt_hours', 1.0)
        if not self.dt_hours > 0:
            raise ValueError("dt_hours must be positive.")
        self.energy_level: float = self.initial_energy
        self.energy_change: float = 0.0
        # Total energy moved in and out of the cells since the last reset
        self.energy_throughput: float = 0.0
        # Net energy through the battery's terminals since the last reset
        self.terminal_energy: float = 0.0
        # terminal_energy at the start of the current step, None between steps
        self._step_start_energy: Optional[float] = None
        # Energy level at the start of the current step
        self._step_start_level: float = self.energy_level
        # Total wear since the last reset, in full-depth cycles
        self.wear: float = 0.0
        self.current_time: float = 0.0


        # Fails here, and not in the first step, if a power limit is missing
        self._get_charge_ceiling()

        state_config = config.get('state_attributes', {})
        # Initialize internal state using State class

        self._state = State({
            'energy_level': self.energy_level,
            'energy_change': self.energy_change,
            'time': self.current_time,
            **state_config  # Allow users to add custom state attributes
        })

    @property
    def charge_efficiency(self) -> float:
        """Charging efficiency, as defined by the dynamics."""
        return self.dynamics.charge_efficiency

    @property
    def discharge_efficiency(self) -> float:
        """Discharging efficiency, as defined by the dynamics."""
        return self.dynamics.discharge_efficiency

    @property
    def equivalent_cycles(self) -> float:
        """
        Number of equivalent full cycles since the last reset.

        One cycle is a full charge plus a full discharge of the nominal
        capacity. Always 0 for a battery with infinite capacity.
        """
        return self.energy_throughput / (2 * self.energy_max)

    @property
    def state_of_health(self) -> float:
        """Remaining fraction of the nominal capacity, as defined by the dynamics."""
        return self.dynamics.get_state_of_health(self.wear)

    @property
    def wear_cost(self) -> float:
        """Cost of the wear since the last reset, 0 if the battery has no replacement cost."""
        return self.dynamics.get_wear_cost(self.wear)

    @property
    def effective_capacity(self) -> float:
        """Maximum energy level after wear, never below the minimum level."""
        return max(self.energy_max * self.state_of_health, self.energy_min)

    def perform_action(self, action: Action) -> None:
        """
        Performs charging or discharging based on the action by delegating to the dynamic.

        Args:
            action: Action object containing the power to apply over the step (MW).
                   Positive for charging, negative for discharging.
        """
        # Extract action value from Action object
        action_value = action.get_action('value')
        if action_value is None:
            action_value = 0.0

        # Energy stored before the capacity shrank stays until it is discharged
        max_energy = max(self.effective_capacity, min(self.energy_level, self.energy_max))
        if self.energy_max > self.energy_min >= max_energy:
            # Worn down to the minimum level: nothing left to charge or discharge
            action_value = 0.0
            max_energy = self.energy_max
        if action_value > 0:
            max_energy = min(max_energy, self._get_charge_ceiling())

        # The limits apply at the terminals, before the inverter losses
        charge_power_max, discharge_power_max = self._get_power_limits()
        power = np.clip(action_value, -discharge_power_max, charge_power_max)
        if power < 0 and self.get_available_discharge_capacity() <= 0:
            # What is left does not even cover the inverter losses
            power = 0.0
        cell_power = self.dynamics.to_cell_power(
            power, self._get_step_energy() / self.dt_hours, self.inverter_power_max
        )

        # Delegate the calculation to the dynamics
        previous_energy = self.energy_level
        self.energy_level = self.dynamics.get_value(
            time=self.current_time,
            action=cell_power,
            current_energy=self.energy_level,
            min_energy=self.energy_min,
            max_energy=max_energy,
            charge_rate_max=max(charge_power_max, cell_power),
            discharge_rate_max=max(discharge_power_max, -cell_power),
            dt_hours=self.dt_hours
        )
        self.energy_change = self.energy_level - previous_energy
        # Count the actual change, after rate and capacity limits
        self.energy_throughput += abs(self.energy_change)
        self.terminal_energy += self._to_terminal_energy(self.energy_change)
        self.wear += self.dynamics.get_wear(previous_energy, self.energy_level, self.energy_max)

        # Update internal state
        self._state.set_attribute('energy_level', self.energy_level)
        self._state.set_attribute('energy_change', self.energy_change)

    def apply_energy(self, energy: float) -> None:
        """
        Charges or discharges a given amount of energy over one step.

        Args:
            energy: Energy to exchange during the step (MWh).
                   Positive for charging, negative for discharging.
        """
        self.perform_action(Action({'value': energy / self.dt_hours}))

    def begin_step(self) -> None:
        """
        Starts a step whose actions share the inverter's power limit.

        Without it, every action has the full limit to itself.
        """
        self._step_start_energy = self.terminal_energy
        self._step_start_level = self.energy_level

    def end_step(self) -> None:
        """Ends the step, so that the full inverter limit is available again."""
        self._step_start_energy = None

    def _get_step_energy(self) -> float:
        """Net energy at the terminals since the start of the step, 0 between steps."""
        if self._step_start_energy is None:
            return 0.0
        return self.terminal_energy - self._step_start_energy

    def _get_power_limits(self) -> Tuple[float, float]:
        """
        Calculates the power still available for charging and discharging.

        The inverter limits the net power of the whole step, so charging
        makes room for discharging in the same step, and the other way around.

        Returns:
            Tuple[float, float]: Maximum charge power and maximum discharge power.
        """
        net_power = self._get_step_energy() / self.dt_hours
        return (
            min(self.charge_rate_max, max(self.inverter_power_max - net_power, 0.0)),
            min(self.discharge_rate_max, max(self.inverter_power_max + net_power, 0.0))
        )

    def _get_charge_ceiling(self) -> float:
        """
        Calculates the highest energy level that this step can charge to.

        It is measured from the start of the step, so several charges in one
        step share the same taper. Never below the current energy level.
        """
        in_step = self._step_start_energy is not None
        power_max = min(self.charge_rate_max, self.inverter_power_max)
        ceiling = self.dynamics.get_charge_ceiling(
            self._step_start_level if in_step else self.energy_level,
            self.effective_capacity,
            self.dynamics.to_cell_power(power_max, 0.0, self.inverter_power_max),
            self.dt_hours
        )
        return max(ceiling, self.energy_level)

    def _to_terminal_energy(self, energy_change: float) -> float:
        """
        Converts a change in stored energy to the energy at the terminals.

        Charging draws more than is stored, and discharging delivers less
        than is taken out, because of the cells and of the inverter.
        The sign is kept.
        """
        if energy_change > 0:
            energy_change = energy_change / self.charge_efficiency
        else:
            energy_change = energy_change * self.discharge_efficiency
        return self.dynamics.to_terminal_power(
            energy_change, self._get_step_energy(), self.inverter_power_max * self.dt_hours
        )

    def get_available_charge_capacity(self) -> float:
        """
        Calculates how much energy this battery can accept (charge).

        Returns:
            float: Maximum energy that can be drawn at the terminals,
                   considering the charge rate limit, the inverter limit,
                   the charge taper and remaining effective capacity.
        """
        charge_power_max, _ = self._get_power_limits()
        highest_level = min(self.effective_capacity, self._get_charge_ceiling())
        remaining_capacity = max(highest_level - self.energy_level, 0.0)
        return min(charge_power_max * self.dt_hours, self._to_terminal_energy(remaining_capacity))

    def get_available_discharge_capacity(self) -> float:
        """
        Calculates how much energy this battery can provide (discharge).

        Returns:
            float: Maximum energy that can be delivered at the terminals,
                   considering the discharge rate limit, the inverter limit
                   and available energy above min.
        """
        _, discharge_power_max = self._get_power_limits()
        available_energy = self.energy_level - self.energy_min
        return min(discharge_power_max * self.dt_hours, -self._to_terminal_energy(-available_energy))

    def get_state(self) -> float:
        """
        Retrieves the current energy level of the battery as a float.

        Returns:
            float: Current energy level in MWh.
        """
        return self.energy_level

    def get_energy_change(self) -> float:
        """
        Retrieves the current energy change of the battery.

        Returns:
            float: Current energy change in MWh.
        """
        return self.energy_change

    def get_terminal_energy(self) -> float:
        """
        Retrieves the net energy exchanged at the battery's terminals.

        This is what the house or the grid sees, so it includes the
        efficiency losses. The energy of one step is the difference
        between the values after and before it.

        Returns:
            float: Net energy since the last reset in MWh.
                   Positive for charging, negative for discharging.
        """
        return self.terminal_energy

    def update(self, state: State, action: Optional[Action] = None) -> None:
        """
        Updates the storage's state based on dynamics, state, and action.

        Args:
            state: State object containing time and other state information.
            action: Action object containing actions to perform (optional).
                   Positive for charging, negative for discharging.
        """
        # Extract time from State
        time_value = state.get_attribute('time')
        if time_value is None:
            time_value = 0.0

        # Extract action value from Action object
        action_value = 0.0
        if action is not None:
            action_value = action.get_action('value')
            if action_value is None:
                action_value = 0.0

        self.current_time = time_value

        # Update internal state time
        self._state.set_attribute('time', self.current_time)

        if action_value != 0 and action is not None:
            self.perform_action(action)

    def reset(self, initial_level: Optional[float] = None) -> None:
        """
        Resets the storage to specified or default initial level.

        Args:
            initial_level: Optional override for initial energy level
        """
        if initial_level is not None:
            self.energy_level = initial_level
        else:
            self.energy_level = self.initial_energy

        self.energy_change = 0.0
        self.energy_throughput = 0.0
        self.terminal_energy = 0.0
        self._step_start_energy = None
        self.wear = 0.0
        self.current_time = 0.0

        # Reset internal state
        self._state.set_attribute('energy_level', self.energy_level)
        self._state.set_attribute('energy_change', self.energy_change)
        self._state.set_attribute('time', self.current_time)
