from typing import Any, Dict
from energy_net.foundation.dynamics import EnergyDynamics
import math
import numpy as np
from energy_net.common import defs

# State of health at which manufacturers rate a battery's cycle life
RATED_END_OF_LIFE_SOH = 0.8

# Below this load the inverter is off: charge and discharge offset up to rounding errors
NEGLIGIBLE_LOAD = 1e-9


class DeterministicBattery(EnergyDynamics):
    """
    Deterministic Battery Dynamics.

    This class models the dynamics of a storage within the smart grid, handling charging
    and discharging actions, applying efficiencies, and accounting for natural decay losses.
    """

    def __init__(self, model_parameters: Dict[str, Any]):
        """
        Initializes the DeterministicBattery with specific model parameters.

        Args:
            model_parameters (Dict[str, Any]):
                Optional parameters with defaults:
                - charge_efficiency (float): Efficiency factor for charging (default: 1.0, range: 0 < x <= 1).
                - discharge_efficiency (float): Efficiency factor for discharging (default: 1.0, range: 0 < x <= 1).
                - cycle_life (float): Full-depth cycles until the state of health drops to 80%,
                  as in manufacturer data sheets. Sets lifetime_constant.
                - lifetime_constant (float): Full-depth cycles until the state of health drops to 1/e (~37%)
                  (default: inf, no decay).
                - dod_exponent (float): How strongly depth of discharge increases wear (default: 1.0, range: x >= 1).
                  A cycle from full down to depth d wears like d ** dod_exponent full cycles; 1 ignores depth.
                - replacement_cost (float): Price of a new battery, in the currency of the tariffs (default: 0.0, wear is free).
                  Requires cycle_life or lifetime_constant.
                - taper_start_soc (float): State of charge above which the maximum charge power falls linearly
                  (default: 1.0, no taper, range: 0 <= x <= 1). About 0.8 for lithium batteries (CC-CV charging).
                - taper_end_power (float): Fraction of the maximum charge power left at a full battery
                  (default: 0.1, range: 0 < x <= 1). Used only with taper_start_soc.
                - inverter_idle_loss (float): Power that the inverter loses whenever it works, as a fraction of
                  its maximum power (default: 0.0, range: 0 <= x < 0.5).
                - inverter_load_loss (float): Additional loss at full load, as a fraction of the maximum power
                  (default: 0.0, range: 0 <= x < 0.5). Grows with the square of the load.
                  Both come on top of the constant efficiencies, which then describe the cells.

        Raises:
            AssertionError: If any parameter value is invalid.
            ValueError: If both cycle_life and lifetime_constant are given,
                or if replacement_cost is given without a finite lifetime.
        """
        self.model_parameters = model_parameters

        # Set parameters with least restrictive defaults
        charge_efficiency = model_parameters.get('charge_efficiency', 1.0)
        discharge_efficiency = model_parameters.get('discharge_efficiency', 1.0)
        if 'cycle_life' in model_parameters:
            if 'lifetime_constant' in model_parameters:
                raise ValueError("Set either cycle_life or lifetime_constant, not both.")
            cycle_life = model_parameters['cycle_life']
            assert cycle_life > 0, "cycle_life must be positive."
            lifetime_constant = cycle_life / -math.log(RATED_END_OF_LIFE_SOH)
        else:
            lifetime_constant = model_parameters.get('lifetime_constant', float('inf'))
        dod_exponent = model_parameters.get('dod_exponent', 1.0)
        replacement_cost = model_parameters.get('replacement_cost', 0.0)
        taper_start_soc = model_parameters.get('taper_start_soc', 1.0)
        taper_end_power = model_parameters.get('taper_end_power', 0.1)
        inverter_idle_loss = model_parameters.get('inverter_idle_loss', 0.0)
        inverter_load_loss = model_parameters.get('inverter_load_loss', 0.0)

        # Validate parameter values
        assert 0 < charge_efficiency <= 1, "charge_efficiency must be in the range (0, 1]."
        assert 0 < discharge_efficiency <= 1, "discharge_efficiency must be in the range (0, 1]."
        assert lifetime_constant > 0, "lifetime_constant must be positive."
        assert dod_exponent >= 1, "dod_exponent must be at least 1."
        assert replacement_cost >= 0, "replacement_cost must be non-negative."
        if replacement_cost > 0 and math.isinf(lifetime_constant):
            raise ValueError("replacement_cost requires cycle_life or lifetime_constant.")
        assert 0 <= taper_start_soc <= 1, "taper_start_soc must be in the range [0, 1]."
        assert 0 < taper_end_power <= 1, "taper_end_power must be in the range (0, 1]."
        assert 0 <= inverter_idle_loss < 0.5, "inverter_idle_loss must be in the range [0, 0.5)."
        assert 0 <= inverter_load_loss < 0.5, "inverter_load_loss must be in the range [0, 0.5)."

        self.charge_efficiency = charge_efficiency
        self.discharge_efficiency = discharge_efficiency
        self.lifetime_constant = lifetime_constant
        self.dod_exponent = dod_exponent
        self.replacement_cost = replacement_cost
        self.taper_start_soc = taper_start_soc
        self.taper_end_power = taper_end_power
        self.inverter_idle_loss = inverter_idle_loss
        self.inverter_load_loss = inverter_load_loss

        # Store initial parameters for reset
        self.initial_parameters = {
            'charge_efficiency': charge_efficiency,
            'discharge_efficiency': discharge_efficiency,
            'lifetime_constant': lifetime_constant,
            'dod_exponent': dod_exponent,
            'replacement_cost': replacement_cost,
            'taper_start_soc': taper_start_soc,
            'taper_end_power': taper_end_power,
            'inverter_idle_loss': inverter_idle_loss,
            'inverter_load_loss': inverter_load_loss
        }

    def get_value(self, **kwargs) -> float:
        """
        Calculates the updated energy level of the storage based on the action and current state.

        Args:
            **kwargs:
                - time (float): Current time as a fraction of the day (0 to 1).
                - action (float): Charging (+) or discharging (-) power (MW).
                  Values beyond the rate limits are clipped to them.
                - current_energy (float): Current energy level (MWh).
                - min_energy (float): Minimum energy level (MWh).
                - max_energy (float): Maximum energy level (MWh).
                - charge_rate_max (float): Maximum charge rate (MW).
                - discharge_rate_max (float): Maximum discharge rate (MW).
                - dt_hours (float): Duration of the step in hours (optional, default: 1.0).

        Returns:
            float: Updated energy level in MWh.

        Raises:
            AssertionError: If required arguments are missing, a rate limit is negative,
                or dt_hours is not positive.
            ValueError: If the adjusted action value is invalid.
        """
        # Extract required parameters from kwargs
        required_kwargs = [
            'time', 'action', 'current_energy', 'min_energy',
            'max_energy', 'charge_rate_max', 'discharge_rate_max'
        ]
        for kw in required_kwargs:
            assert kw in kwargs, f"Missing required argument '{kw}' for DeterministicBattery.get_value."

        time = kwargs['time']
        action = kwargs['action']
        current_energy = kwargs['current_energy']
        min_energy = kwargs['min_energy']
        max_energy = kwargs['max_energy']
        charge_rate_max = kwargs['charge_rate_max']
        discharge_rate_max = kwargs['discharge_rate_max']
        dt_hours = kwargs.get('dt_hours', 1.0)

        # Validate state parameters
        assert max_energy > min_energy, "max_energy must be greater than min_energy."
        assert min_energy <= current_energy <= max_energy, "current_energy must be within [min_energy, max_energy]."
        assert charge_rate_max >= 0 and discharge_rate_max >= 0, "Rate limits must be non-negative."
        assert dt_hours > 0, "dt_hours must be positive."

        # Limit the requested action to what the battery can physically do
        action = np.clip(action, -discharge_rate_max, charge_rate_max)

        # Convert power to energy over the step and apply efficiency
        if action > 0:
            # Charging
            energy_change = action * dt_hours * self.charge_efficiency
            new_energy = min(current_energy + energy_change, max_energy)
        elif action < 0:
            # Discharging
            energy_change = abs(action) * dt_hours / self.discharge_efficiency
            new_energy = max(current_energy - energy_change, min_energy)
        else:
            # No action
            new_energy = current_energy

        # Apply natural decay losses to energy capacity
        # Assuming energy_capacity is part of the state, decay can be applied if needed
        # For simplicity, assuming energy_capacity remains constant in this method

        # Advance time (handled externally or within the GridEntity)
        # If decay affects energy_capacity, implement it here or adjust as per project design

        return new_energy

    def _has_inverter_losses(self, inverter_power_max: float) -> bool:
        if self.inverter_idle_loss == 0 and self.inverter_load_loss == 0:
            return False
        if math.isinf(inverter_power_max):
            raise ValueError("Inverter losses require a finite inverter_power_max.")
        return True

    def _net_cell_power(self, power: float, inverter_power_max: float) -> float:
        """Power on the cells' side of the inverter, for the net power at the terminals."""
        load = abs(power) / inverter_power_max
        if load < NEGLIGIBLE_LOAD:
            return 0.0
        loss = inverter_power_max * (self.inverter_idle_loss + self.inverter_load_loss * load ** 2)
        if power > 0:
            # A charge too weak to cover the losses stores nothing
            return max(power - loss, 0.0)
        return power - loss

    def _net_terminal_power(self, cell_power: float, inverter_power_max: float) -> float:
        """Inverse of _net_cell_power: solves its quadratic equation for the terminal power."""
        idle_loss = self.inverter_idle_loss * inverter_power_max
        curvature = self.inverter_load_loss / inverter_power_max
        if math.isinf(cell_power):
            return cell_power
        if cell_power > 0:
            drawn = cell_power + idle_loss
            root = 1 - 4 * curvature * drawn
            # No solution: more than any power can pass, so only the power limit applies
            return 2 * drawn / (1 + math.sqrt(root)) if root >= 0 else float('inf')
        # The idle loss is covered first, and only the rest is delivered
        delivered = max(-cell_power - idle_loss, 0.0)
        return -2 * delivered / (1 + math.sqrt(1 + 4 * curvature * delivered))

    def to_cell_power(self, power: float, net_power: float, inverter_power_max: float) -> float:
        """
        Converts power at the battery's terminals to power on the cells' side of the inverter.

        The loss depends on the inverter's load, which is the net power of
        the whole step. Energy per step may be used instead of power, if all
        arguments and the result are energies.

        Args:
            power (float): Power at the terminals. Positive for charging, negative for discharging.
            net_power (float): Net power at the terminals that is already used in this step.
            inverter_power_max (float): Maximum power of the inverter.

        Returns:
            float: Power on the cells' side. Equal to power without inverter losses.

        Raises:
            ValueError: If there are inverter losses but inverter_power_max is infinite.
        """
        if not self._has_inverter_losses(inverter_power_max):
            return power
        return (self._net_cell_power(net_power + power, inverter_power_max)
                - self._net_cell_power(net_power, inverter_power_max))

    def to_terminal_power(self, cell_power: float, net_power: float, inverter_power_max: float) -> float:
        """
        Converts power on the cells' side of the inverter to power at the terminals.

        Inverse of to_cell_power, with the same arguments and units.
        """
        if not self._has_inverter_losses(inverter_power_max):
            return cell_power
        if cell_power == 0:
            return 0.0
        total_cell_power = self._net_cell_power(net_power, inverter_power_max) + cell_power
        return self._net_terminal_power(total_cell_power, inverter_power_max) - net_power

    def get_charge_ceiling(self, energy: float, capacity: float, power_max: float, dt_hours: float) -> float:
        """
        Calculates the highest energy level that charging can reach in one step.

        Up to taper_start_soc the battery charges at full power. Above it the
        power falls linearly with the energy level, so the level approaches
        the full capacity exponentially, as in the constant-voltage phase of
        CC-CV charging. The step is solved exactly, so the result does not
        depend on how it is split into shorter steps.

        Args:
            energy (float): Energy level at the start of the step (MWh).
            capacity (float): Energy level of a full battery (MWh).
            power_max (float): Maximum charge power before the taper, after inverter losses (MW).
            dt_hours (float): Duration of the step in hours.

        Returns:
            float: Highest reachable energy level in MWh. The full capacity without a taper.

        Raises:
            ValueError: If there is a taper but power_max is infinite.
        """
        if self.taper_start_soc == 1 or self.taper_end_power == 1:
            return capacity
        if math.isinf(power_max):
            raise ValueError("taper_start_soc requires a finite charge_rate_max or inverter_power_max.")
        if power_max == 0 or energy >= capacity:
            return capacity

        # Full power, up to the start of the taper
        full_rate = power_max * self.charge_efficiency
        taper_energy = self.taper_start_soc * capacity
        if energy + full_rate * dt_hours <= taper_energy:
            return energy + full_rate * dt_hours
        if energy < taper_energy:
            dt_hours -= (taper_energy - energy) / full_rate
            energy = taper_energy

        # Taper: the charge rate falls by `slope` per unit of stored energy
        slope = full_rate * (1 - self.taper_end_power) / (capacity - taper_energy)
        rate = full_rate - slope * (energy - taper_energy)
        return min(energy + rate / slope * (1 - math.exp(-slope * dt_hours)), capacity)

    def get_wear(self, previous_energy: float, new_energy: float, capacity: float) -> float:
        """
        Calculates the wear of moving between two energy levels.

        The same energy wears more when the battery is emptier. Charging and
        discharging between the same levels wear equally, and splitting a
        move into smaller steps does not change its total wear.

        Args:
            previous_energy (float): Energy level before the move (MWh).
            new_energy (float): Energy level after the move (MWh).
            capacity (float): Nominal capacity (MWh).

        Returns:
            float: Wear in full-depth cycles. 0 for infinite capacity.
        """
        if math.isinf(capacity):
            return 0.0
        previous_depth = 1 - previous_energy / capacity
        new_depth = 1 - new_energy / capacity
        # A full cycle passes each depth twice, once in each direction
        return abs(new_depth ** self.dod_exponent - previous_depth ** self.dod_exponent) / 2

    def get_state_of_health(self, wear: float) -> float:
        """
        Calculates the remaining fraction of the nominal capacity.

        Args:
            wear (float): Accumulated wear in full-depth cycles.

        Returns:
            float: State of health, from 1 (new) down towards 0.
        """
        return self.exp_mult(1.0, self.lifetime_constant, wear)

    def get_wear_cost(self, wear: float) -> float:
        """
        Translates wear into money.

        The replacement cost is spread evenly over the cycles until 80%
        health, so every full-depth cycle costs the same at any age.

        Args:
            wear (float): Wear in full-depth cycles.

        Returns:
            float: Cost of the wear. 0 if no replacement cost was given.
        """
        cycle_life = self.lifetime_constant * -math.log(RATED_END_OF_LIFE_SOH)
        return self.replacement_cost * wear / cycle_life

    @staticmethod
    def exp_mult(x: float, lifetime_constant: float, current_time_step: int) -> float:
        """
        Apply exponential decay to a value based on the lifetime constant and current time step.

        This function ensures that the exponent is clamped within a safe range to prevent overflow.

        Parameters
        ----------
        x : float
            The original value to be decayed.
        lifetime_constant : float
            The lifetime constant representing the rate of decay.
        current_time_step : int
            The current time step in the simulation.

        Returns
        -------
        float
            The decayed value.

        Raises
        ------
        ValueError
            If `lifetime_constant` is non-positive.
        """
        if lifetime_constant <= 0:
            raise ValueError("Lifetime constant must be positive.")

        # Calculate the exponent and clamp it to prevent overflow
        exponent = current_time_step / float(lifetime_constant)
        exponent = max(-defs.MAX_EXPONENT, min(defs.MAX_EXPONENT, exponent))  # Clamp to prevent overflow
        return x * math.exp(-exponent)

    def reset(self) -> None:
        """
        Resets the internal state of the DeterministicBattery dynamics
        to the initial parameters provided during initialization.
        """
        self.charge_efficiency = self.initial_parameters['charge_efficiency']
        self.discharge_efficiency = self.initial_parameters['discharge_efficiency']
        self.lifetime_constant = self.initial_parameters['lifetime_constant']
        self.dod_exponent = self.initial_parameters['dod_exponent']
        self.replacement_cost = self.initial_parameters['replacement_cost']
        self.taper_start_soc = self.initial_parameters['taper_start_soc']
        self.taper_end_power = self.initial_parameters['taper_end_power']
        self.inverter_idle_loss = self.initial_parameters['inverter_idle_loss']
        self.inverter_load_loss = self.initial_parameters['inverter_load_loss']