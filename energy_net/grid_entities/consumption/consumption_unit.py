import numpy as np

from typing import Any, Dict, Optional
from energy_net.foundation.grid_entity import ElementaryGridEntity
from energy_net.foundation.dynamics import EnergyDynamics
from energy_net.foundation.model import State, Action


class ConsumptionUnit(ElementaryGridEntity):
    """
    Consumption Unit component managing energy consumption.
    """

    def __init__(self, dynamics: EnergyDynamics, config: Dict[str, Any]):
        """
        Initializes the ConsumptionUnit with dynamics and configuration parameters.

        Args:
            dynamics (EnergyDynamics): The dynamics defining the consumption unit's behavior.
            config (Dict[str, Any]): Configuration parameters for the consumption unit.
                Required parameters:
                - consumption_capacity: Maximum consumption capacity in MWh
                Optional parameters:
                - state_attributes: Additional custom state attributes to track (dict)

        Raises:
            AssertionError: If required configuration parameters are missing.
        """
        super().__init__(dynamics)

        # Ensure that 'consumption_capacity' is provided in the configuration
        assert 'consumption_capacity' in config, "Missing 'consumption_capacity' in ConsumptionUnit configuration."

        self.consumption_capacity: float = config['consumption_capacity']
        self.current_consumption: float = 0.0
        self.initial_consumption: float = self.current_consumption

        self.noise_std: float = float(config.get('noise_std', 0.0))
        if self.noise_std < 0.0:
            raise ValueError("noise_std must be non-negative.")
        self.noise_seed = config.get('noise_seed', None)
        self._rng = np.random.default_rng(self.noise_seed)
        self.clipped_consumption = 0.0
        self.total_clipped_consumption = 0.0

        self.constant_consumption: float = float(config.get('constant_consumption', 0.0))
        if self.constant_consumption < 0.0:
            raise ValueError("constant_consumption must be non-negative.")

        self.max_strategic_consumption: float = float(config.get('max_strategic_consumption', 0.0))
        if self.max_strategic_consumption < 0.0:
            raise ValueError("max_strategic_consumption must be non-negative.")

        raw_daily_demand = config.get('strategic_daily_demand', None)
        self.strategic_daily_demand: Optional[float] = (
            None if raw_daily_demand is None else float(raw_daily_demand)
        )
        if self.strategic_daily_demand is not None and self.strategic_daily_demand < 0.0:
            raise ValueError("strategic_daily_demand must be non-negative.")

        self.variable_consumption: float = 0.0
        self.baseline_consumption: float = 0.0
        self.strategic_consumption: float = 0.0
        self.remaining_strategic_demand: Optional[float] = self.strategic_daily_demand

        # Get custom state attributes from config
        state_config = config.get('state_attributes', {})

        # Initialize internal state using State class
        self._state = State({
            'consumption': self.current_consumption,
            'constant_consumption': self.constant_consumption,
            'variable_consumption': self.variable_consumption,
            'baseline_consumption': self.baseline_consumption,
            'strategic_consumption': self.strategic_consumption,
            'remaining_strategic_demand': self.remaining_strategic_demand,
            'time': 0.0,
            **state_config
        })

    def set_noise_seed(self, noise_seed) -> None:
        """Replace the noise seed and rewind the generator."""
        self.noise_seed = noise_seed
        self._rng = np.random.default_rng(self.noise_seed)

    def perform_action(self, action: Action) -> None:
        """
        Records a requested strategic consumption action for the upcoming update.

        Args:
            action: Action object containing 'strategic_consumption' or 'value'.
        """
        action_value = action.get_action('strategic_consumption')
        if action_value is None:
            action_value = action.get_action('value')
        if action_value is not None:
            self._state.set_attribute('pending_action', float(action_value))

    def get_state(self) -> float:
        """
        Retrieves the current consumption as a float.

        Returns:
            float: Current consumption in MWh.
        """
        return self.current_consumption

    def update(self, state: State, action: Optional[Action] = None) -> None:
        """
        Updates baseline and strategic consumption based on dynamics, noise,
        agent action, and physical/quota bounds.

        Args:
            state: State object containing time and other state information.
            action: Action object containing strategic consumption action (optional).
        """
        time_value = state.get_attribute('time')
        if time_value is None:
            time_value = 0.0

        # Process direct action if provided, then consume any pending action
        if action is not None:
            self.perform_action(action)

        pending_action = self._state.get_attribute('pending_action')
        if pending_action is not None:
            action_value = float(pending_action)
            self._state.remove_attribute('pending_action')
        else:
            action_value = 0.0

        # 1. Variable consumption (dynamics + optional Gaussian noise, non-negative)
        raw_variable = float(self.dynamics.get_value(time=time_value, action=action_value))
        if self.noise_std > 0.0:
            raw_variable += float(self._rng.normal(0.0, self.noise_std))
        self.variable_consumption = max(0.0, raw_variable)

        # 2. Baseline consumption (constant + variable, bounded by total capacity)
        capacity = float(self.consumption_capacity)
        raw_baseline = self.constant_consumption + self.variable_consumption
        self.clipped_consumption = max(raw_baseline - capacity, 0.0)
        self.total_clipped_consumption += self.clipped_consumption
        self.baseline_consumption = min(raw_baseline, capacity)

        # 3. Strategic consumption (bounded by step cap, free capacity, and daily quota)
        available_capacity = max(0.0, capacity - self.baseline_consumption)
        max_allowed_strategic = min(self.max_strategic_consumption, available_capacity)
        if self.remaining_strategic_demand is not None:
            max_allowed_strategic = min(max_allowed_strategic, self.remaining_strategic_demand)

        self.strategic_consumption = max(0.0, min(action_value, max_allowed_strategic))
        if self.remaining_strategic_demand is not None:
            self.remaining_strategic_demand = max(
                0.0, self.remaining_strategic_demand - self.strategic_consumption
            )

        # 4. Total consumption
        self.current_consumption = self.baseline_consumption + self.strategic_consumption

        # Update internal state
        self._state.set_attribute('time', time_value)
        self._state.set_attribute('consumption', self.current_consumption)
        self._state.set_attribute('variable_consumption', self.variable_consumption)
        self._state.set_attribute('baseline_consumption', self.baseline_consumption)
        self._state.set_attribute('strategic_consumption', self.strategic_consumption)
        self._state.set_attribute('remaining_strategic_demand', self.remaining_strategic_demand)

    def reset(self) -> None:
        """
        Resets the consumption unit to its initial state for a new episode/day.
        """
        self.current_consumption = 0.0
        self.variable_consumption = 0.0
        self.baseline_consumption = 0.0
        self.strategic_consumption = 0.0
        self.remaining_strategic_demand = self.strategic_daily_demand
        self.clipped_consumption = 0.0
        self.total_clipped_consumption = 0.0
        # Rewind noise so reset(seed) replays the same episode.
        self._rng = np.random.default_rng(self.noise_seed)

        if hasattr(self.dynamics, 'reset'):
            self.dynamics.reset()

        if self._state.get_attribute('pending_action') is not None:
            self._state.remove_attribute('pending_action')

        self._state.set_attribute('consumption', self.current_consumption)
        self._state.set_attribute('variable_consumption', self.variable_consumption)
        self._state.set_attribute('baseline_consumption', self.baseline_consumption)
        self._state.set_attribute('strategic_consumption', self.strategic_consumption)
        self._state.set_attribute('remaining_strategic_demand', self.remaining_strategic_demand)
        self._state.set_attribute('time', 0.0)

