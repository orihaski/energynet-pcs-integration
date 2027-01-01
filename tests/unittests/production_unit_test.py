# test_production_unit.py

import unittest
from unittest.mock import MagicMock
from energy_net.grid_entities.production.production_unit import ProductionUnit
from energy_net.foundation.dynamics import EnergyDynamics
from energy_net.foundation.model import State, Action


class TestProductionUnit(unittest.TestCase):
    def setUp(self):
        # Mock the EnergyDynamics class
        self.mock_dynamics = MagicMock(spec=EnergyDynamics)
        self.mock_dynamics.get_value.return_value = 50.0

        # Configuration for the ProductionUnit
        self.config = {
            'production_capacity': 100.0
        }

        # Create an instance of ProductionUnit
        self.production_unit = ProductionUnit(dynamics=self.mock_dynamics, config=self.config)

    def test_initialization(self):
        # Test if the ProductionUnit is initialized correctly
        self.assertEqual(self.production_unit.production_capacity, 100.0)
        self.assertEqual(self.production_unit.current_production, 0.0)
        self.assertEqual(self.production_unit.initial_production, 0.0)
        # Check internal state was initialized
        self.assertIsNotNone(self.production_unit._state)
        self.assertEqual(self.production_unit._state.get_attribute('production'), 0.0)
        self.assertEqual(self.production_unit._state.get_attribute('time'), 0.0)

    def test_get_state(self):
        # Test the get_state method returns current production value
        self.production_unit.current_production = 75.0
        self.production_unit._state.set_attribute('production', 75.0)
        state_value = self.production_unit.get_state()
        self.assertIsInstance(state_value, float)
        self.assertEqual(state_value, 75.0)

    def test_update_with_state_object(self):
        # Passing State object
        state = State({'time': 0.5})
        self.production_unit.update(state, action=None)
        self.mock_dynamics.get_value.assert_called_with(time=0.5, action=0.0)
        self.assertEqual(self.production_unit.current_production, 50.0)

    def test_update_with_action_object(self):
        # Passing State and Action objects
        state = State({'time': 0.5})
        action = Action({'value': 10.0})
        self.production_unit.update(state, action)
        self.mock_dynamics.get_value.assert_called_with(time=0.5, action=10.0)
        self.assertEqual(self.production_unit.current_production, 50.0)

    def test_update_without_action(self):
        # Update with State but no action
        state = State({'time': 0.5})
        self.production_unit.update(state)
        self.mock_dynamics.get_value.assert_called_with(time=0.5, action=0.0)
        self.assertEqual(self.production_unit.current_production, 50.0)

    def test_update_without_time_in_state(self):
        # Test handling of State without 'time' attribute
        state = State({'other_attribute': 123})
        self.production_unit.update(state)
        # Should default to 0.0
        self.mock_dynamics.get_value.assert_called_with(time=0.0, action=0.0)

    def test_update_updates_internal_state(self):
        # Verify internal state is updated
        state = State({'time': 0.7})
        self.production_unit.update(state)
        internal_state = self.production_unit._state
        self.assertEqual(internal_state.get_attribute('time'), 0.7)
        self.assertEqual(internal_state.get_attribute('production'), 50.0)

    def test_reset(self):
        # Test the reset method
        state = State({'time': 0.5})
        self.production_unit.update(state)
        self.assertEqual(self.production_unit.current_production, 50.0)

        self.production_unit.reset()
        self.assertEqual(self.production_unit.current_production, 0.0)
        self.assertEqual(self.production_unit._state.get_attribute('production'), 0.0)
        self.assertEqual(self.production_unit._state.get_attribute('time'), 0.0)

    def test_perform_action_is_noop(self):
        # perform_action is pass (no-op) for ProductionUnit
        # Just verify it can be called without errors
        action = Action({'value': 10.0})
        self.production_unit.perform_action(action)
        self.assertEqual(self.production_unit.current_production, 0.0)

    def test_multiple_updates_track_state(self):
        # Test that multiple updates correctly track state
        state1 = State({'time': 0.3})
        self.mock_dynamics.get_value.return_value = 30.0
        self.production_unit.update(state1)

        self.assertEqual(self.production_unit.current_production, 30.0)
        self.assertEqual(self.production_unit._state.get_attribute('production'), 30.0)
        self.assertEqual(self.production_unit._state.get_attribute('time'), 0.3)

        state2 = State({'time': 0.7})
        self.mock_dynamics.get_value.return_value = 70.0
        self.production_unit.update(state2)

        self.assertEqual(self.production_unit.current_production, 70.0)
        self.assertEqual(self.production_unit._state.get_attribute('production'), 70.0)
        self.assertEqual(self.production_unit._state.get_attribute('time'), 0.7)


class TestProductionUnitReset(unittest.TestCase):
    """Bug1: reset() must reset the dynamics as well as the production value."""

    def test_reset_resets_the_dynamics(self):
        dynamics = MagicMock(spec=EnergyDynamics)
        dynamics.get_value.return_value = 5.0
        unit = ProductionUnit(dynamics=dynamics, config={'production_capacity': 10.0})
        unit.update(State({'time': 0.5}))
        unit.reset()
        dynamics.reset.assert_called_once()
        self.assertEqual(unit.current_production, 0.0)
        self.assertEqual(unit._state.get_attribute('time'), 0.0)

    def test_same_episode_after_reset(self):
        """A dynamics with memory gives the same values again after a reset."""
        class CountingDynamics(EnergyDynamics):
            def __init__(self):
                self.calls = 0

            def reset(self):
                self.calls = 0

            def get_value(self, **kwargs):
                self.calls += 1
                return float(self.calls)

        unit = ProductionUnit(dynamics=CountingDynamics(), config={'production_capacity': 10.0})
        first = []
        for t in (0.0, 0.5, 1.0):
            unit.update(State({'time': t}))
            first.append(unit.current_production)
        unit.reset()
        second = []
        for t in (0.0, 0.5, 1.0):
            unit.update(State({'time': t}))
            second.append(unit.current_production)
        self.assertEqual(first, second)

class TestProductionCapacity(unittest.TestCase):
    """Bug2: production_capacity is enforced, and what is cut off is counted."""

    def make(self, value, capacity=10.0):
        dynamics = MagicMock(spec=EnergyDynamics)
        dynamics.get_value.return_value = value
        return ProductionUnit(dynamics=dynamics, config={'production_capacity': capacity})

    def test_output_above_capacity_is_clipped(self):
        unit = self.make(14.0)
        unit.update(State({'time': 0.5}))
        self.assertEqual(unit.current_production, 10.0)
        self.assertEqual(unit._state.get_attribute('production'), 10.0)
        self.assertAlmostEqual(unit.clipped_production, 4.0)

    def test_clipped_energy_accumulates_and_resets(self):
        unit = self.make(12.0)
        for t in (0.1, 0.2, 0.3):
            unit.update(State({'time': t}))
        self.assertAlmostEqual(unit.total_clipped_production, 6.0)
        unit.reset()
        self.assertEqual(unit.total_clipped_production, 0.0)

    def test_negative_output_becomes_zero(self):
        unit = self.make(-3.0)
        unit.update(State({'time': 0.5}))
        self.assertEqual(unit.current_production, 0.0)
        self.assertEqual(unit.clipped_production, 0.0)

    def test_output_within_capacity_is_unchanged(self):
        unit = self.make(7.5)
        unit.update(State({'time': 0.5}))
        self.assertEqual(unit.current_production, 7.5)

    def test_negative_capacity_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make(1.0, capacity=-1.0)

if __name__ == '__main__':
    unittest.main()