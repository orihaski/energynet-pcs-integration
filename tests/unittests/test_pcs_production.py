"""Env1: PCSEnv accepts production units and tells them the date."""
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from energy_net.foundation.dynamics import EnergyDynamics
from energy_net.foundation.model import State
from energy_net.grid_entities.production.production_unit import ProductionUnit
from energy_net.gym_envs.pcs_env import PCSEnv


class RecordingDynamics(EnergyDynamics):
    """Returns a fixed value and remembers what it was called with."""

    def __init__(self, value=1.0):
        self.value = value
        self.calls = []

    def reset(self):
        pass

    def get_value(self, **kwargs):
        self.calls.append(kwargs)
        return self.value


def make_env(production_units=None):
    return PCSEnv(verbosity=0, production_units=production_units)


class TestPCSProduction(unittest.TestCase):

    def test_default_env_has_no_production(self):
        env = make_env()
        env.reset()
        env.step(np.zeros(1, dtype=np.float32))
        self.assertEqual(env.pcs.get_production(), 0.0)

    def test_production_unit_receives_time_and_date(self):
        dyn = RecordingDynamics(2.0)
        env = make_env([ProductionUnit(dyn, {'production_capacity': 10.0})])
        env.reset()
        start = env.current_datetime
        for _ in range(3):
            env.step(np.zeros(1, dtype=np.float32))
        self.assertEqual(len(dyn.calls), 3)
        self.assertEqual(dyn.calls[0]['datetime'], pd.Timestamp(start))
        self.assertEqual(dyn.calls[2]['datetime'], pd.Timestamp(start) + pd.Timedelta(minutes=60))
        self.assertAlmostEqual(dyn.calls[1]['time'] - dyn.calls[0]['time'], 1 / 48)
        self.assertEqual(env.pcs.get_production(), 2.0)

    def test_production_reduces_what_is_bought(self):
        """With the battery idle, production lowers the energy bought from the grid."""
        def bought(units):
            env = make_env(units)
            env.reset()
            total = 0.0
            for _ in range(48):
                info = env.step(np.zeros(1, dtype=np.float32))[4]
                total += info['grid_import_units']
            return total, info
        without, info = bought(None)
        with_prod, _ = bought([ProductionUnit(RecordingDynamics(1.0), {'production_capacity': 10.0})])
        self.assertLess(with_prod, without)

    def test_unit_without_datetime_keeps_the_old_call(self):
        """Other callers that give only 'time' still work (and existing tests keep passing)."""
        dyn = MagicMock(spec=EnergyDynamics)
        dyn.get_value.return_value = 1.0
        unit = ProductionUnit(dyn, {'production_capacity': 10.0})
        unit.update(State({'time': 0.5}))
        dyn.get_value.assert_called_with(time=0.5, action=0.0)


class TestPCSSolar(unittest.TestCase):
    """Solar1 in the env: the solar unit follows the real hours of the episode."""

    def test_solar_day_in_the_env(self):
        from energy_net.grid_entities.production.production_dynamics import SolarProductionDynamics
        unit = ProductionUnit(SolarProductionDynamics(), {'production_capacity': 8.0})
        env = make_env([unit])
        env.reset()
        produced = [env.step(np.zeros(1, dtype=np.float32)) and env.pcs.get_production() for _ in range(48)]
        self.assertEqual(produced[0], 0.0)                 # night
        self.assertGreater(max(produced[20:28]), 3.0)      # July midday
        self.assertGreater(sum(produced), 20.0)

if __name__ == '__main__':
    unittest.main()
