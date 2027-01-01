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


class TestSolarSunAndSeason(unittest.TestCase):
    """Solar1: output follows the sun by hour and season."""

    def setUp(self):
        from energy_net.grid_entities.production.production_dynamics import SolarProductionDynamics
        self.Solar = SolarProductionDynamics
        self.d = SolarProductionDynamics()

    def day(self, date):
        import pandas as pd
        start = pd.Timestamp(date)
        return [self.d.get_value(datetime=start + pd.Timedelta(minutes=30 * i)) for i in range(48)]

    def test_zero_at_night(self):
        values = self.day("2025-06-21")
        self.assertEqual(values[0], 0.0)      # 00:00
        self.assertEqual(values[46], 0.0)     # 23:00

    def test_peak_around_noon(self):
        values = self.day("2025-06-21")
        peak_slot = max(range(48), key=lambda i: values[i])
        self.assertIn(peak_slot, (23, 24))    # 11:30-12:30 UTC in London

    def test_summer_beats_winter(self):
        summer, winter = sum(self.day("2025-06-21")), sum(self.day("2025-12-21"))
        self.assertGreater(summer, 3 * winter)
        self.assertGreater(winter, 0.0)

    def test_never_above_capacity_times_ratio(self):
        values = self.day("2025-06-21")
        self.assertLessEqual(max(values), self.d.capacity * self.d.performance_ratio)

    def test_time_without_datetime_uses_start_date(self):
        import pandas as pd
        d = self.Solar({'start_date': '2025-06-21'})
        self.assertAlmostEqual(d.get_value(time=0.5), d.get_value(datetime=pd.Timestamp('2025-06-21 12:00')))
        self.assertAlmostEqual(d.get_value(time=3.5), d.get_value(datetime=pd.Timestamp('2025-06-24 12:00')))

    def test_default_start_date(self):
        import pandas as pd
        self.assertEqual(self.d.start_date, pd.Timestamp('2025-07-09'))

    def test_capacity_scales_output(self):
        import pandas as pd
        noon = pd.Timestamp('2025-06-21 12:00')
        big = self.Solar({'capacity': 16.0})
        self.assertAlmostEqual(big.get_value(datetime=noon), 2 * self.d.get_value(datetime=noon))

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            self.Solar({'performance_ratio': 1.5})

if __name__ == '__main__':
    unittest.main()
