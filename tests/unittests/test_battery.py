import unittest
from unittest.mock import Mock
from unittest.mock import MagicMock

import numpy as np

from energy_net.grid_entities.PCSUnit.pcs_unit import PCSUnit
from energy_net.grid_entities.consumption.consumption_unit import ConsumptionUnit
from energy_net.grid_entities.production.production_unit import ProductionUnit
from energy_net.grid_entities.storage.battery import Battery
from energy_net.grid_entities.storage.battery_dynamics import DeterministicBattery
from energy_net.foundation.model import State, Action


class TestDeterministicBattery(unittest.TestCase):
    def setUp(self):
        # ---------------------------
        # Mock Dynamics for Battery
        # ---------------------------
        self.mock_dynamics = MagicMock()
        # Simulate get_value returning current_energy + 5 for testing
        self.mock_dynamics.get_value.side_effect = lambda **kwargs: kwargs['current_energy'] + 5
        self.mock_dynamics.get_state_of_health.return_value = 1.0
        self.mock_dynamics.get_wear.return_value = 0.0
        self.mock_dynamics.get_charge_ceiling.side_effect = (
            lambda energy, capacity, power_max, dt_hours: capacity
        )
        self.mock_dynamics.to_cell_power.side_effect = lambda power, *args: power
        self.mock_dynamics.to_terminal_power.side_effect = lambda power, *args: power

        # ---------------------------
        # Configuration for Battery
        # ---------------------------
        self.battery_config = {
            'min': 0,
            'max': 100,
            'charge_rate_max': 10,
            'discharge_rate_max': 10,
            'init': 50
        }

        # ---------------------------
        # Battery instance
        # ---------------------------
        self.battery = Battery(
            dynamics=self.mock_dynamics,
            config=self.battery_config
        )

        # ---------------------------
        # DeterministicBattery instance
        # ---------------------------
        self.dynamics = DeterministicBattery({
            'charge_efficiency': 0.9,
            'discharge_efficiency': 0.8,
            'lifetime_constant': 100
        })

    def test_get_value_charge(self):
        energy = self.dynamics.get_value(
            time=0.1,
            action=10,
            current_energy=50,
            min_energy=0,
            max_energy=100,
            charge_rate_max=15,
            discharge_rate_max=20
        )
        expected = 50 + 10 * self.dynamics.charge_efficiency
        self.assertAlmostEqual(energy, expected)

    def test_get_value_discharge(self):
        energy = self.dynamics.get_value(
            time=0.1,
            action=-10,
            current_energy=50,
            min_energy=0,
            max_energy=100,
            charge_rate_max=15,
            discharge_rate_max=20
        )
        expected = 50 - 10 / self.dynamics.discharge_efficiency
        self.assertAlmostEqual(energy, expected)

    def test_get_value_no_action(self):
        energy = self.dynamics.get_value(
            time=0.1,
            action=0,
            current_energy=50,
            min_energy=0,
            max_energy=100,
            charge_rate_max=15,
            discharge_rate_max=20
        )
        self.assertEqual(energy, 50)

    def test_get_value_charge_clipped_to_rate_limit(self):
        energy = self.dynamics.get_value(
            time=0.1,
            action=100,
            current_energy=50,
            min_energy=0,
            max_energy=100,
            charge_rate_max=15,
            discharge_rate_max=20
        )
        expected = 50 + 15 * self.dynamics.charge_efficiency
        self.assertAlmostEqual(energy, expected)

    def test_get_value_discharge_clipped_to_rate_limit(self):
        energy = self.dynamics.get_value(
            time=0.1,
            action=-100,
            current_energy=50,
            min_energy=0,
            max_energy=100,
            charge_rate_max=15,
            discharge_rate_max=20
        )
        expected = 50 - 20 / self.dynamics.discharge_efficiency
        self.assertAlmostEqual(energy, expected)

    def test_get_value_negative_rate_limit_raises(self):
        with self.assertRaises(AssertionError):
            self.dynamics.get_value(
                time=0.1,
                action=10,
                current_energy=50,
                min_energy=0,
                max_energy=100,
                charge_rate_max=-5,
                discharge_rate_max=20
            )
        with self.assertRaises(AssertionError):
            self.dynamics.get_value(
                time=0.1,
                action=-10,
                current_energy=50,
                min_energy=0,
                max_energy=100,
                charge_rate_max=15,
                discharge_rate_max=-5
            )

    def test_exp_mult_clamping(self):
        # Exponent > 100 should clamp
        val = self.dynamics.exp_mult(10, 1, 2000)
        expected = 10 * 3.720075976020836e-44  # updated expected value
        self.assertAlmostEqual(val, expected, delta=1e-44)

    def test_invalid_lifetime_constant(self):
        with self.assertRaises(ValueError):
            self.dynamics.exp_mult(10, 0, 1)


class TestBattery(unittest.TestCase):
    def setUp(self):
        # Mock Dynamics
        self.mock_dynamics = Mock()
        self.mock_dynamics.get_value.side_effect = lambda **kwargs: kwargs['current_energy'] + 5
        self.mock_dynamics.get_state_of_health.return_value = 1.0
        self.mock_dynamics.get_wear.return_value = 0.0
        self.mock_dynamics.get_charge_ceiling.side_effect = (
            lambda energy, capacity, power_max, dt_hours: capacity
        )
        self.mock_dynamics.to_cell_power.side_effect = lambda power, *args: power
        self.mock_dynamics.to_terminal_power.side_effect = lambda power, *args: power
        self.mock_dynamics.charge_efficiency = 1.0
        self.mock_dynamics.discharge_efficiency = 1.0

        # Configuration
        self.config = {
            'min': 0,
            'max': 100,
            'charge_rate_max': 10,
            'discharge_rate_max': 10,
            'init': 50
        }

        self.battery = Battery(dynamics=self.mock_dynamics, config=self.config)

    def test_initial_state(self):
        self.assertEqual(self.battery.energy_level, 50)

    def test_perform_action_updates_energy(self):
        self.battery.current_time = 0.1
        action = Action({'value': 10})
        self.battery.perform_action(action)
        self.assertEqual(self.battery.energy_level, 55)
        self.assertEqual(self.battery.energy_change, 5)

    def test_get_state(self):
        state_value = self.battery.get_state()
        self.assertIsInstance(state_value, (int, float))  # allow int or float
        self.assertEqual(state_value, 50)

    def test_update_with_action(self):
        state = State({'time': 0.2})
        action = Action({'value': 5})
        self.battery.update(state, action)
        self.assertEqual(self.battery.energy_level, 55)

    def test_update_without_action(self):
        state = State({'time': 0.2})
        # No action means no energy change
        self.battery.update(state)
        self.assertEqual(self.battery.energy_level, 50)

    def test_efficiencies_come_from_dynamics(self):
        dynamics = DeterministicBattery({
            'charge_efficiency': 0.9,
            'discharge_efficiency': 0.8
        })
        battery = Battery(dynamics=dynamics, config=self.config)
        self.assertEqual(battery.charge_efficiency, 0.9)
        self.assertEqual(battery.discharge_efficiency, 0.8)

    def test_efficiency_in_config_raises(self):
        for key in ('charge_efficiency', 'discharge_efficiency'):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, key):
                    Battery(
                        dynamics=self.mock_dynamics,
                        config={**self.config, key: 0.9}
                    )

    def test_reset_default(self):
        self.battery.energy_level = 10
        self.battery.reset()
        self.assertEqual(self.battery.energy_level, 50)

    def test_reset_custom(self):
        self.battery.reset(initial_level=20)
        self.assertEqual(self.battery.energy_level, 20)


class TestBatteryTimeStep(unittest.TestCase):
    """Power (kW) to energy (kWh) conversion with a half-hour step."""

    def _make_battery(self, **overrides):
        dynamics = DeterministicBattery({
            'charge_efficiency': 0.9,
            'discharge_efficiency': 0.8
        })
        config = {'min': 0, 'max': 100, 'init': 50, 'dt_hours': 0.5, **overrides}
        return Battery(dynamics=dynamics, config=config)

    def test_charge_converts_power_to_energy(self):
        battery = self._make_battery()
        battery.perform_action(Action({'value': 10}))
        self.assertAlmostEqual(battery.energy_level, 50 + 5 * 0.9)

    def test_discharge_converts_power_to_energy(self):
        battery = self._make_battery()
        battery.perform_action(Action({'value': -10}))
        self.assertAlmostEqual(battery.energy_level, 50 - 5 / 0.8)

    def test_default_step_is_one_hour(self):
        dynamics = DeterministicBattery({})
        battery = Battery(dynamics=dynamics, config={'max': 100, 'init': 50})
        battery.perform_action(Action({'value': 10}))
        self.assertAlmostEqual(battery.energy_level, 60)

    def test_rate_limit_applies_to_power(self):
        battery = self._make_battery(charge_rate_max=10)
        battery.perform_action(Action({'value': 30}))
        self.assertAlmostEqual(battery.energy_level, 50 + 10 * 0.5 * 0.9)

    def test_available_capacity_is_energy_per_step(self):
        battery = self._make_battery(charge_rate_max=10, discharge_rate_max=20)
        self.assertAlmostEqual(battery.get_available_charge_capacity(), 5)
        self.assertAlmostEqual(battery.get_available_discharge_capacity(), 10)

        unlimited = self._make_battery()
        # Measured at the terminals: filling 50 draws more, emptying 50 delivers less
        self.assertAlmostEqual(unlimited.get_available_charge_capacity(), 50 / 0.9)
        self.assertAlmostEqual(unlimited.get_available_discharge_capacity(), 50 * 0.8)

    def test_pcs_distributes_energy_not_power(self):
        # (production, consumption, expected storage) in energy per step
        for production, consumption, expected in ((0, 3, 47), (3, 0, 53)):
            with self.subTest(production=production, consumption=consumption):
                battery = Battery(
                    dynamics=DeterministicBattery({}),
                    config={'max': 100, 'init': 50, 'dt_hours': 0.5}
                )
                producer = MagicMock(spec=ProductionUnit)
                producer.get_state.return_value = production
                consumer = MagicMock(spec=ConsumptionUnit)
                consumer.get_state.return_value = consumption
                pcs = PCSUnit(
                    storage_units=[battery],
                    production_units=[producer],
                    consumption_units=[consumer]
                )
                pcs.update(State({'time': 0.0}))
                self.assertAlmostEqual(battery.energy_level, expected)

    def test_non_positive_step_raises(self):
        for dt_hours in (0, -0.5):
            with self.subTest(dt_hours=dt_hours):
                with self.assertRaisesRegex(ValueError, 'dt_hours'):
                    self._make_battery(dt_hours=dt_hours)


class TestBatteryThroughput(unittest.TestCase):
    """Energy throughput and equivalent full cycles."""

    def _make_battery(self, efficiencies=None, **overrides):
        config = {'min': 0, 'max': 100, 'init': 0, **overrides}
        return Battery(dynamics=DeterministicBattery(efficiencies or {}), config=config)

    def test_full_charge_and_discharge_is_one_cycle(self):
        battery = self._make_battery()
        self.assertEqual(battery.equivalent_cycles, 0)
        battery.perform_action(Action({'value': 100}))
        self.assertAlmostEqual(battery.equivalent_cycles, 0.5)
        battery.perform_action(Action({'value': -100}))
        self.assertAlmostEqual(battery.energy_throughput, 200)
        self.assertAlmostEqual(battery.equivalent_cycles, 1)

    def test_counts_actual_change_not_request(self):
        rate_limited = self._make_battery(charge_rate_max=10)
        rate_limited.perform_action(Action({'value': 30}))
        self.assertAlmostEqual(rate_limited.energy_throughput, 10)

        nearly_full = self._make_battery(init=95)
        nearly_full.perform_action(Action({'value': 30}))
        self.assertAlmostEqual(nearly_full.energy_throughput, 5)

    def test_counts_energy_inside_the_cells(self):
        battery = self._make_battery(
            {'charge_efficiency': 0.9, 'discharge_efficiency': 0.8}, init=50
        )
        battery.perform_action(Action({'value': 10}))
        battery.perform_action(Action({'value': -10}))
        self.assertAlmostEqual(battery.energy_throughput, 10 * 0.9 + 10 / 0.8)

    def test_counts_action_and_automatic_distribution(self):
        battery = self._make_battery(init=50, dt_hours=0.5)
        consumer = MagicMock(spec=ConsumptionUnit)
        consumer.get_state.return_value = 3
        pcs = PCSUnit(storage_units=[battery], consumption_units=[consumer])
        # Charge 5, then discharge 3 to cover the consumption
        pcs.update(State({'time': 0.0}), {'Battery_0': Action({'value': 10})})
        self.assertAlmostEqual(battery.energy_level, 52)
        self.assertAlmostEqual(battery.energy_throughput, 8)

    def test_idle_step_adds_nothing(self):
        battery = self._make_battery()
        battery.perform_action(Action({'value': 10}))
        battery.update(State({'time': 0.1}), Action({'value': 0}))
        self.assertAlmostEqual(battery.energy_throughput, 10)

    def test_reset_clears_and_is_not_counted(self):
        battery = self._make_battery()
        battery.perform_action(Action({'value': 10}))
        battery.reset(initial_level=80)
        self.assertEqual(battery.energy_throughput, 0)
        self.assertEqual(battery.equivalent_cycles, 0)

    def test_infinite_capacity_has_no_cycles(self):
        battery = self._make_battery(max=float('inf'))
        battery.perform_action(Action({'value': 10}))
        self.assertAlmostEqual(battery.energy_throughput, 10)
        self.assertEqual(battery.equivalent_cycles, 0)


class TestStateOfHealth(unittest.TestCase):
    """State of health as a function of equivalent full cycles."""

    def test_cycle_life_is_cycles_to_80_percent(self):
        dynamics = DeterministicBattery({'cycle_life': 6000})
        self.assertEqual(dynamics.get_state_of_health(0), 1)
        self.assertAlmostEqual(dynamics.get_state_of_health(3000), 0.8 ** 0.5)
        self.assertAlmostEqual(dynamics.get_state_of_health(6000), 0.8)

    def test_lifetime_constant_can_be_set_directly(self):
        dynamics = DeterministicBattery({'lifetime_constant': 6000})
        self.assertAlmostEqual(dynamics.get_state_of_health(6000), 0.3679, places=4)

    def test_no_decay_by_default(self):
        dynamics = DeterministicBattery({})
        self.assertEqual(dynamics.get_state_of_health(1e6), 1)

    def test_both_parameters_raise(self):
        with self.assertRaisesRegex(ValueError, 'cycle_life'):
            DeterministicBattery({'cycle_life': 6000, 'lifetime_constant': 100})

    def test_non_positive_cycle_life_raises(self):
        for cycle_life in (0, -10):
            with self.subTest(cycle_life=cycle_life):
                with self.assertRaises(AssertionError):
                    DeterministicBattery({'cycle_life': cycle_life})

    def test_battery_health_follows_usage_and_reset(self):
        battery = Battery(
            dynamics=DeterministicBattery({'cycle_life': 1}),
            config={'min': 0, 'max': 100, 'init': 0}
        )
        self.assertEqual(battery.state_of_health, 1)
        battery.perform_action(Action({'value': 100}))
        battery.perform_action(Action({'value': -100}))
        self.assertAlmostEqual(battery.state_of_health, 0.8)
        battery.reset()
        self.assertEqual(battery.state_of_health, 1)


class TestCapacityFade(unittest.TestCase):
    """Effective capacity shrinks with the state of health."""

    def _make_battery(self, dynamics=None, **overrides):
        config = {'min': 0, 'max': 100, 'init': 0, **overrides}
        return Battery(dynamics=DeterministicBattery(dynamics or {'cycle_life': 1}), config=config)

    def _cycle(self, battery):
        battery.perform_action(Action({'value': 1000}))
        battery.perform_action(Action({'value': -1000}))

    def test_worn_battery_charges_less(self):
        battery = self._make_battery()
        self.assertEqual(battery.effective_capacity, 100)
        self._cycle(battery)
        self.assertAlmostEqual(battery.effective_capacity, 80)
        self.assertAlmostEqual(battery.get_available_charge_capacity(), 80)
        battery.perform_action(Action({'value': 1000}))
        self.assertAlmostEqual(battery.energy_level, 80)

    def test_cycles_use_nominal_capacity(self):
        battery = self._make_battery()
        self._cycle(battery)  # 200 in total
        self._cycle(battery)  # 80 in, 80 out
        self.assertAlmostEqual(battery.equivalent_cycles, 1.8)

    def test_energy_above_faded_capacity_is_kept(self):
        battery = self._make_battery()
        battery.perform_action(Action({'value': 1000}))
        self.assertLess(battery.effective_capacity, 100)
        self.assertEqual(battery.get_available_charge_capacity(), 0)

        battery.perform_action(Action({'value': 10}))
        self.assertAlmostEqual(battery.energy_level, 100)
        self.assertEqual(battery.energy_change, 0)

        battery.perform_action(Action({'value': -5}))
        self.assertAlmostEqual(battery.energy_level, 95)

    def test_energy_above_nominal_capacity_still_raises(self):
        battery = self._make_battery()
        battery.reset(initial_level=150)
        with self.assertRaises(AssertionError):
            battery.perform_action(Action({'value': 10}))

    def test_battery_worn_down_to_minimum_stops_working(self):
        battery = self._make_battery({'cycle_life': 0.05}, min=20, init=20)
        self._cycle(battery)
        self.assertEqual(battery.effective_capacity, 20)
        self.assertAlmostEqual(battery.energy_level, 20)
        throughput = battery.energy_throughput
        self._cycle(battery)
        self.assertEqual(battery.energy_throughput, throughput)

    def test_reset_restores_capacity(self):
        battery = self._make_battery()
        self._cycle(battery)
        battery.reset(initial_level=100)
        self.assertEqual(battery.effective_capacity, 100)

    def test_no_fade_without_lifetime(self):
        battery = self._make_battery(dynamics={'charge_efficiency': 0.9})
        for _ in range(20):
            self._cycle(battery)
        self.assertEqual(battery.effective_capacity, 100)

        unlimited = self._make_battery(max=float('inf'))
        unlimited.perform_action(Action({'value': 1000}))
        self.assertEqual(unlimited.effective_capacity, float('inf'))


class TestDepthOfDischarge(unittest.TestCase):
    """Deep discharge wears more than shallow discharge."""

    def _make_battery(self, **overrides):
        dynamics = DeterministicBattery({'dod_exponent': 2, **overrides})
        return Battery(dynamics=dynamics, config={'min': 0, 'max': 100, 'init': 100})

    def _cycle(self, battery, energy):
        battery.perform_action(Action({'value': -energy}))
        battery.perform_action(Action({'value': energy}))

    def test_two_half_cycles_wear_less_than_one_full(self):
        full = self._make_battery()
        self._cycle(full, 100)
        self.assertAlmostEqual(full.wear, 1)

        halves = self._make_battery()
        self._cycle(halves, 50)
        self.assertAlmostEqual(halves.wear, 0.25)
        self._cycle(halves, 50)
        self.assertAlmostEqual(halves.wear, 0.5)

        self.assertAlmostEqual(halves.energy_throughput, full.energy_throughput)
        self.assertAlmostEqual(halves.equivalent_cycles, full.equivalent_cycles)

    def test_same_energy_wears_more_when_emptier(self):
        dynamics = DeterministicBattery({'dod_exponent': 2})
        self.assertGreater(dynamics.get_wear(20, 10, 100), dynamics.get_wear(90, 80, 100))

    def test_splitting_a_move_keeps_its_wear(self):
        dynamics = DeterministicBattery({'dod_exponent': 1.5})
        split = sum(dynamics.get_wear(e, e - 10, 100) for e in range(100, 0, -10))
        self.assertAlmostEqual(split, dynamics.get_wear(100, 0, 100))

    def test_default_ignores_depth(self):
        battery = Battery(
            dynamics=DeterministicBattery({}),
            config={'min': 0, 'max': 100, 'init': 30}
        )
        self._cycle(battery, 20)
        self.assertAlmostEqual(battery.wear, battery.equivalent_cycles)

    def test_health_follows_wear_and_reset(self):
        battery = self._make_battery(cycle_life=0.25)
        self._cycle(battery, 50)
        self.assertAlmostEqual(battery.wear, 0.25, delta=0.05)
        self.assertEqual(
            battery.state_of_health, battery.dynamics.get_state_of_health(battery.wear)
        )
        battery.reset()
        self.assertEqual(battery.wear, 0)
        self.assertEqual(battery.state_of_health, 1)

    def test_infinite_capacity_has_no_wear(self):
        dynamics = DeterministicBattery({'dod_exponent': 2})
        self.assertEqual(dynamics.get_wear(10, 0, float('inf')), 0)

    def test_exponent_below_one_raises(self):
        with self.assertRaises(AssertionError):
            DeterministicBattery({'dod_exponent': 0.5})


class TestWearCost(unittest.TestCase):
    """Wear translated into money by an optional replacement cost."""

    def _make_battery(self, dynamics, **overrides):
        config = {'min': 0, 'max': 100, 'init': 100, **overrides}
        return Battery(dynamics=DeterministicBattery(dynamics), config=config)

    def test_cost_is_spread_over_cycle_life(self):
        dynamics = DeterministicBattery({'cycle_life': 500, 'replacement_cost': 1000})
        self.assertAlmostEqual(dynamics.get_wear_cost(1), 2)
        self.assertAlmostEqual(dynamics.get_wear_cost(500), 1000)

    def test_lifetime_constant_gives_the_same_cost(self):
        by_cycles = DeterministicBattery({'cycle_life': 500, 'replacement_cost': 1000})
        by_constant = DeterministicBattery({
            'lifetime_constant': by_cycles.lifetime_constant, 'replacement_cost': 1000
        })
        self.assertAlmostEqual(by_constant.get_wear_cost(1), 2)

    def test_battery_cost_follows_wear_and_reset(self):
        battery = self._make_battery(
            {'cycle_life': 500, 'replacement_cost': 1000, 'dod_exponent': 2}
        )
        self.assertEqual(battery.wear_cost, 0)
        battery.perform_action(Action({'value': -50}))
        # Half-depth discharge wears 0.5 ** 2 / 2 cycles, at 2 per cycle
        self.assertAlmostEqual(battery.wear_cost, 0.25)
        battery.reset()
        self.assertEqual(battery.wear_cost, 0)

    def test_no_cost_without_replacement_cost(self):
        for dynamics in ({}, {'cycle_life': 500}):
            with self.subTest(dynamics=dynamics):
                battery = self._make_battery(dynamics)
                battery.perform_action(Action({'value': -50}))
                self.assertEqual(battery.wear_cost, 0)

    def test_replacement_cost_without_lifetime_raises(self):
        with self.assertRaisesRegex(ValueError, 'replacement_cost'):
            DeterministicBattery({'replacement_cost': 1000})

    def test_negative_replacement_cost_raises(self):
        with self.assertRaises(AssertionError):
            DeterministicBattery({'cycle_life': 500, 'replacement_cost': -1})


class TestTerminalEnergy(unittest.TestCase):
    """Energy as seen by the house and the grid, including losses."""

    def _make_battery(self, **overrides):
        dynamics = DeterministicBattery({
            'charge_efficiency': 0.9, 'discharge_efficiency': 0.8
        })
        return Battery(dynamics=dynamics, config={'min': 0, 'max': 100, 'init': 50, **overrides})

    def test_matches_the_request_within_limits(self):
        battery = self._make_battery()
        battery.perform_action(Action({'value': 10}))
        self.assertAlmostEqual(battery.get_terminal_energy(), 10)
        battery.perform_action(Action({'value': -8}))
        self.assertAlmostEqual(battery.get_terminal_energy(), 10 - 8)
        battery.reset()
        self.assertEqual(battery.get_terminal_energy(), 0)

    def test_only_actual_energy_is_counted(self):
        # (initial level, requested power, energy at the terminals)
        for init, power, expected in ((95.5, 50, 5), (5, -50, -4)):
            with self.subTest(init=init):
                battery = self._make_battery(init=init)
                battery.perform_action(Action({'value': power}))
                self.assertAlmostEqual(battery.get_terminal_energy(), expected)

    def test_available_capacity_can_be_fully_used(self):
        battery = self._make_battery()
        battery.apply_energy(battery.get_available_charge_capacity())
        self.assertAlmostEqual(battery.energy_level, 100)
        battery.apply_energy(-battery.get_available_discharge_capacity())
        self.assertAlmostEqual(battery.energy_level, 0)

    def test_pcs_returns_terminal_energy_of_the_action_only(self):
        battery = self._make_battery()
        consumer = MagicMock(spec=ConsumptionUnit)
        consumer.get_state.return_value = 4
        pcs = PCSUnit(storage_units=[battery], consumption_units=[consumer])
        result = pcs.update(State({'time': 0.0}), {'Battery_0': Action({'value': 10})})
        self.assertAlmostEqual(result, 10)
        self.assertAlmostEqual(pcs.storage_after_action, 59)
        self.assertAlmostEqual(pcs.get_total_terminal_energy(), 10 - 4)
        self.assertAlmostEqual(battery.energy_level, 59 - 4 / 0.8)


class TestInverterPowerLimit(unittest.TestCase):
    """One inverter limit for the net power of a whole step."""

    def _make_battery(self, **overrides):
        config = {'min': 0, 'max': 100, 'init': 50, 'dt_hours': 0.5,
                  'inverter_power_max': 5, **overrides}
        return Battery(dynamics=DeterministicBattery({}), config=config)

    def _step(self, battery, power, consumption):
        consumer = MagicMock(spec=ConsumptionUnit)
        consumer.get_state.return_value = consumption
        pcs = PCSUnit(storage_units=[battery], consumption_units=[consumer])
        return pcs.update(State({'time': 0.0}), {'Battery_0': Action({'value': power})})

    def test_limits_both_directions(self):
        for power, expected in ((30, 52.5), (-30, 47.5)):
            with self.subTest(power=power):
                battery = self._make_battery()
                battery.perform_action(Action({'value': power}))
                self.assertAlmostEqual(battery.energy_level, expected)

    def test_lower_battery_rate_still_applies(self):
        battery = self._make_battery(charge_rate_max=2)
        battery.perform_action(Action({'value': 30}))
        self.assertAlmostEqual(battery.energy_level, 51)
        self.assertAlmostEqual(battery.get_available_charge_capacity(), 1)

    def test_step_is_shared_and_action_comes_first(self):
        # Sell 2, then only 0.5 of the 1.5 consumption fits in 5 kW * 0.5 h
        battery = self._make_battery()
        self.assertAlmostEqual(self._step(battery, power=-4, consumption=1.5), -2)
        self.assertAlmostEqual(battery.energy_level, 47.5)

    def test_charging_and_consumption_offset(self):
        # Net power is limited: charge 2.5, then serve 4
        battery = self._make_battery()
        self.assertAlmostEqual(self._step(battery, power=5, consumption=4), 2.5)
        self.assertAlmostEqual(battery.energy_level, 48.5)

    def test_full_limit_returns_after_the_step(self):
        battery = self._make_battery()
        for expected in (47.5, 45):
            self._step(battery, power=-10, consumption=3)
            self.assertAlmostEqual(battery.energy_level, expected)
            self.assertAlmostEqual(battery.get_available_discharge_capacity(), 2.5)

    def test_non_positive_limit_raises(self):
        for limit in (0, -5):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, 'inverter_power_max'):
                    self._make_battery(inverter_power_max=limit)


class TestChargeTaper(unittest.TestCase):
    """Charge power that falls above a given state of charge."""

    def _make_battery(self, dynamics=None, **overrides):
        dynamics = {'taper_start_soc': 0.8, 'taper_end_power': 0.1, **(dynamics or {})}
        config = {'min': 0, 'max': 100, 'init': 0, 'dt_hours': 0.5,
                  'inverter_power_max': 40, **overrides}
        return Battery(dynamics=DeterministicBattery(dynamics), config=config)

    def _charge(self, battery, power=1000):
        battery.perform_action(Action({'value': power}))
        return battery.energy_level

    def _simulate(self, energy, efficiency=1.0, steps=20000):
        # Small explicit steps, as an independent check of the exact solution
        for _ in range(steps):
            power = 40 * (1 - 0.9 * max(energy - 80, 0) / 20)
            energy += power * efficiency * 0.5 / steps
        return energy

    def test_no_effect_below_the_taper(self):
        self.assertAlmostEqual(self._charge(self._make_battery(init=60)), 80)

    def test_matches_a_fine_simulation(self):
        for init in (70, 80, 95):
            for efficiency in (1.0, 0.9):
                with self.subTest(init=init, efficiency=efficiency):
                    battery = self._make_battery({'charge_efficiency': efficiency}, init=init)
                    self.assertAlmostEqual(
                        self._charge(battery), self._simulate(init, efficiency), places=2
                    )

    def test_home_battery_example(self):
        # 13.5 kWh and 5 kW from 79%: about 92%, instead of 97.5% without a taper
        config = {'max': 13.5, 'init': 0.79 * 13.5, 'inverter_power_max': 5}
        self.assertAlmostEqual(self._charge(self._make_battery(**config)) / 13.5, 0.921, places=3)
        no_taper = self._make_battery({'taper_start_soc': 1.0}, **config)
        self.assertAlmostEqual(self._charge(no_taper) / 13.5, 0.975, places=3)

    def test_result_does_not_depend_on_step_length(self):
        long_step = self._make_battery(init=75)
        short_steps = self._make_battery(init=75, dt_hours=0.05)
        for _ in range(10):
            self._charge(short_steps)
        self.assertAlmostEqual(self._charge(long_step), short_steps.energy_level)

    def test_available_capacity_can_be_charged_and_battery_fills(self):
        battery = self._make_battery(init=75)
        previous = battery.energy_level
        for _ in range(20):
            available = battery.get_available_charge_capacity()
            battery.apply_energy(available)
            self.assertAlmostEqual(battery.energy_level - previous, available)
            previous = battery.energy_level
        self.assertAlmostEqual(battery.energy_level, 100)
        self.assertLessEqual(battery.energy_level, 100)

    def test_slow_charge_and_discharge_are_not_reduced(self):
        battery = self._make_battery(init=85)
        self.assertAlmostEqual(self._charge(battery, power=4), 87)
        self.assertAlmostEqual(self._charge(battery, power=-40), 67)

    def test_two_charges_in_a_step_share_the_taper(self):
        once = self._make_battery(init=80)
        self._charge(once)
        battery = self._make_battery(init=80)
        producer = MagicMock(spec=ProductionUnit)
        producer.get_state.return_value = 50
        pcs = PCSUnit(storage_units=[battery], production_units=[producer])
        pcs.update(State({'time': 0.0}), {'Battery_0': Action({'value': 10})})
        self.assertAlmostEqual(battery.energy_level, once.energy_level)

    def test_state_of_charge_follows_the_worn_capacity(self):
        # At 80% health a full battery holds 80, so the taper starts at 64
        battery = self._make_battery({'cycle_life': 500})
        battery.wear = 500
        battery.energy_level = 64
        fresh = self._make_battery(max=80, init=64)
        self.assertAlmostEqual(self._charge(battery), self._charge(fresh))

    def test_infinite_capacity_never_tapers(self):
        battery = self._make_battery(max=float('inf'), init=50)
        self.assertAlmostEqual(self._charge(battery), 70)

    def test_invalid_parameters_raise(self):
        for dynamics in ({'taper_start_soc': 1.1}, {'taper_start_soc': -0.1}, {'taper_end_power': 0}):
            with self.subTest(dynamics=dynamics):
                with self.assertRaises(AssertionError):
                    self._make_battery(dynamics)

    def test_taper_without_power_limit_raises(self):
        with self.assertRaisesRegex(ValueError, 'taper_start_soc'):
            self._make_battery(inverter_power_max=float('inf'))


class TestInverterLosses(unittest.TestCase):
    """Efficiency that depends on the inverter's load."""

    # At 5 kW: 0.04 kW whenever the inverter works, and 0.1 kW more at full load
    LOSSES = {'inverter_idle_loss': 0.008, 'inverter_load_loss': 0.02}

    def _make_battery(self, dynamics=None, **overrides):
        config = {'min': 0, 'max': 13.5, 'init': 6, 'dt_hours': 0.5,
                  'inverter_power_max': 5, **overrides}
        return Battery(dynamics=DeterministicBattery({**self.LOSSES, **(dynamics or {})}), config=config)

    def _step(self, battery, power, consumption):
        consumer = MagicMock(spec=ConsumptionUnit)
        consumer.get_state.return_value = consumption
        pcs = PCSUnit(storage_units=[battery], consumption_units=[consumer])
        pcs.update(State({'time': 0.0}), {'Battery_0': Action({'value': power})})
        return pcs.get_total_terminal_energy()

    def test_loss_by_load(self):
        for power, loss in ((0.5, 0.041), (2.5, 0.065), (5, 0.14)):
            for sign in (1, -1):
                with self.subTest(power=sign * power):
                    battery = self._make_battery()
                    battery.perform_action(Action({'value': sign * power}))
                    self.assertAlmostEqual(battery.energy_change, (sign * power - loss) * 0.5)
                    self.assertAlmostEqual(battery.get_terminal_energy(), sign * power * 0.5)

    def test_low_load_is_less_efficient(self):
        # Charging: 91.8% at a tenth of the power, 97.4% at half of it
        for power, efficiency in ((0.5, 0.918), (2.5, 0.974)):
            with self.subTest(power=power):
                battery = self._make_battery()
                battery.perform_action(Action({'value': power}))
                self.assertAlmostEqual(
                    battery.energy_change / battery.get_terminal_energy(), efficiency, places=3
                )

    def test_combines_with_cell_efficiency(self):
        cells = {'charge_efficiency': 0.9, 'discharge_efficiency': 0.8}
        for power, expected in ((5, (5 - 0.14) * 0.9), (-5, -(5 + 0.14) / 0.8)):
            with self.subTest(power=power):
                battery = self._make_battery(cells)
                battery.perform_action(Action({'value': power}))
                self.assertAlmostEqual(battery.energy_change, expected * 0.5)
                self.assertAlmostEqual(battery.get_terminal_energy(), power * 0.5)

    def test_idle_battery_loses_nothing(self):
        battery = self._make_battery()
        battery.perform_action(Action({'value': 0}))
        self.assertEqual(battery.energy_level, 6)
        self.assertEqual(battery.get_terminal_energy(), 0)

    def test_charge_below_the_idle_loss_does_nothing(self):
        battery = self._make_battery()
        battery.perform_action(Action({'value': 0.03}))
        self.assertEqual(battery.energy_level, 6)
        self.assertEqual(battery.get_terminal_energy(), 0)

    def test_load_is_the_net_of_the_whole_step(self):
        # (action power, consumption, net power): same direction, and offsetting
        for power, consumption, net in ((-2, 1, -4), (4, 1, 2), (2, 1, 0)):
            with self.subTest(power=power):
                shared = self._make_battery()
                self.assertAlmostEqual(self._step(shared, power, consumption), net * 0.5)
                single = self._make_battery()
                single.perform_action(Action({'value': net}))
                self.assertAlmostEqual(shared.energy_level, single.energy_level)

    def test_emptying_mid_step_bills_what_was_delivered(self):
        battery = self._make_battery(init=1)
        available = battery.get_available_discharge_capacity()
        battery.perform_action(Action({'value': -5}))
        self.assertAlmostEqual(battery.energy_level, 0)
        self.assertAlmostEqual(battery.get_terminal_energy(), -available)
        # 1 kWh in half an hour is 2 kW from the cells
        delivered = available / 0.5
        self.assertAlmostEqual(delivered + 5 * (0.008 + 0.02 * (delivered / 5) ** 2), 2)

    def test_remainder_below_the_idle_loss_stays(self):
        battery = self._make_battery(init=0.01)
        self.assertEqual(battery.get_available_discharge_capacity(), 0)
        battery.perform_action(Action({'value': -5}))
        self.assertEqual(battery.energy_level, 0.01)
        self.assertEqual(battery.get_terminal_energy(), 0)

    def test_available_charge_fills_the_battery(self):
        for overrides in ({'init': 12.5}, {'init': 12.5, 'dynamics': {'charge_efficiency': 0.9}}):
            with self.subTest(overrides=overrides):
                battery = self._make_battery(**overrides)
                battery.apply_energy(battery.get_available_charge_capacity())
                self.assertAlmostEqual(battery.energy_level, 13.5)

    def test_works_with_the_charge_taper(self):
        battery = self._make_battery({'taper_start_soc': 0.8}, init=0.79 * 13.5)
        available = battery.get_available_charge_capacity()
        battery.perform_action(Action({'value': 5}))
        self.assertAlmostEqual(battery.get_terminal_energy(), available)
        self.assertLess(battery.energy_level / 13.5, 0.9212)
        self.assertGreater(battery.energy_level / 13.5, 0.91)

    def test_infinite_capacity(self):
        battery = self._make_battery(max=float('inf'))
        self.assertAlmostEqual(battery.get_available_charge_capacity(), 2.5)

    def test_random_steps_conserve_energy(self):
        rng = np.random.default_rng(0)
        battery = self._make_battery({'taper_start_soc': 0.8, 'charge_efficiency': 0.95})
        for _ in range(500):
            before, terminal = battery.energy_level, battery.get_terminal_energy()
            demand = rng.uniform(0, 3)
            self._step(battery, rng.uniform(-8, 8), demand)
            stored = battery.energy_level - before
            drawn = battery.get_terminal_energy() - terminal
            self.assertLessEqual(stored, drawn + 1e-9)
            self.assertLessEqual(abs(drawn), 2.5 + 1e-9)
            self.assertTrue(0 <= battery.energy_level <= 13.5)

    def test_invalid_parameters_raise(self):
        for name in self.LOSSES:
            for value in (-0.1, 0.5):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(AssertionError):
                        DeterministicBattery({name: value})

    def test_losses_without_inverter_limit_raise(self):
        with self.assertRaisesRegex(ValueError, 'inverter_power_max'):
            self._make_battery(inverter_power_max=float('inf'))


if __name__ == "__main__":
    unittest.main()