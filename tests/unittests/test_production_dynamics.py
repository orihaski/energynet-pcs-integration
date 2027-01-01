"""Tests for the production dynamics (production_dynamics.py)."""
import unittest

from energy_net.grid_entities.production.production_dynamics import DataDrivenProductionDynamics

PROFILE = """production_data:
  values:
    "00:00": 0.0
    "06:00": 2.0
    "12:00": 8.0
    "18:00": 2.0
"""


class TestDataDrivenProduction(unittest.TestCase):
    """Bug3: one-day profile used by time of day, file read and checked once."""

    def setUp(self):
        import tempfile, os
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "profile.yaml")
        with open(self.path, "w") as f:
            f.write(PROFILE)

    def test_reads_the_profile(self):
        d = DataDrivenProductionDynamics({'data_file': self.path})
        self.assertAlmostEqual(d.get_value(time=0.5), 8.0)
        self.assertAlmostEqual(d.get_value(time=0.375), 5.0)   # 09:00, halfway 06:00 -> 12:00

    def test_later_days_repeat_the_same_day(self):
        """The env passes days since the start: day 3 at noon must read noon, not extrapolate."""
        d = DataDrivenProductionDynamics({'data_file': self.path})
        for day in (1, 3, 40):
            self.assertAlmostEqual(d.get_value(time=day + 0.5), 8.0)
            self.assertAlmostEqual(d.get_value(time=day + 0.25), 2.0)

    def test_scale_factor(self):
        d = DataDrivenProductionDynamics({'data_file': self.path, 'scale_factor': 0.5})
        self.assertAlmostEqual(d.get_value(time=0.5), 4.0)

    def test_missing_file_fails_at_construction(self):
        with self.assertRaises(ValueError):
            DataDrivenProductionDynamics({'data_file': self.path + ".missing"})

    def test_no_file_fails_at_construction(self):
        with self.assertRaises(ValueError):
            DataDrivenProductionDynamics({})


if __name__ == '__main__':
    unittest.main()
