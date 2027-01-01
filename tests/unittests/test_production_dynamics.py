"""Tests for the production dynamics (production_dynamics.py)."""
import unittest

import numpy as np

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
        self.d = SolarProductionDynamics({'clouds': False})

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
        d = self.Solar({'start_date': '2025-06-21', 'clouds': False})
        self.assertAlmostEqual(d.get_value(time=0.5), d.get_value(datetime=pd.Timestamp('2025-06-21 12:00')))
        self.assertAlmostEqual(d.get_value(time=3.5), d.get_value(datetime=pd.Timestamp('2025-06-24 12:00')))

    def test_default_start_date(self):
        import pandas as pd
        self.assertEqual(self.d.start_date, pd.Timestamp('2025-07-09'))

    def test_capacity_scales_output(self):
        import pandas as pd
        noon = pd.Timestamp('2025-06-21 12:00')
        big = self.Solar({'capacity': 16.0, 'clouds': False})
        self.assertAlmostEqual(big.get_value(datetime=noon), 2 * self.d.get_value(datetime=noon))

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            self.Solar({'performance_ratio': 1.5})

class TestSolarClouds(unittest.TestCase):
    """Solar2: daily clearness with persistence, half-hour jumps, reproducible by seed."""

    def setUp(self):
        import pandas as pd
        from energy_net.grid_entities.production.production_dynamics import SolarProductionDynamics
        self.pd = pd
        self.Solar = SolarProductionDynamics

    def days(self, n, start="2024-01-01"):
        return self.pd.date_range(start, periods=n, freq="D")

    def test_clouds_lower_output(self):
        noon = self.pd.Timestamp("2025-06-21 12:00")
        cloudy, clear = self.Solar(), self.Solar({'clouds': False})
        self.assertLessEqual(cloudy.get_value(datetime=noon), clear.get_value(datetime=noon))

    def test_same_seed_same_weather_in_any_order(self):
        days = list(self.days(30))
        a = [self.Solar({'seed': 4}).daily_clearness(d) for d in days]
        b_dyn = self.Solar({'seed': 4})
        b = {d: b_dyn.daily_clearness(d) for d in reversed(days)}
        self.assertEqual(a, [b[d] for d in days])

    def test_different_seed_different_weather(self):
        days = self.days(30)
        a = [self.Solar({'seed': 1}).daily_clearness(d) for d in days]
        b = [self.Solar({'seed': 2}).daily_clearness(d) for d in days]
        self.assertNotEqual(a, b)

    def test_average_clearness_matches_the_parameter(self):
        d = self.Solar({'clearness_mean': 0.5, 'clearness_std': 0.1})
        values = [d.daily_clearness(x) for x in self.days(2000)]
        self.assertAlmostEqual(float(np.mean(values)), 0.5, delta=0.02)
        self.assertTrue(all(0.05 <= v <= 1.0 for v in values))

    def test_persistence_links_neighbouring_days(self):
        def lag1(rho):
            d = self.Solar({'day_persistence': rho, 'clearness_std': 0.1})
            v = np.array([d.daily_clearness(x) for x in self.days(3000)])
            return np.corrcoef(v[:-1], v[1:])[0, 1]
        self.assertLess(abs(lag1(0.0)), 0.06)
        self.assertAlmostEqual(lag1(0.8), 0.8, delta=0.06)

    def test_monthly_means(self):
        means = {m: (0.3 if m in (12, 1, 2) else 0.7) for m in range(1, 13)}
        d = self.Solar({'clearness_mean': means, 'clearness_std': 0.05})
        jan = np.mean([d.daily_clearness(x) for x in self.days(31, "2024-01-01")])
        jul = np.mean([d.daily_clearness(x) for x in self.days(31, "2024-07-01")])
        self.assertLess(jan, 0.4)
        self.assertGreater(jul, 0.6)

    def test_half_hour_jumps(self):
        day = self.pd.date_range("2025-06-21 08:00", periods=16, freq="30min")
        smooth = self.Solar({'intraday_sigma': 0.0})
        jumpy = self.Solar({'intraday_sigma': 0.3})
        self.assertEqual(len({round(smooth.clearness(t), 9) for t in day}), 1)
        self.assertGreater(len({round(jumpy.clearness(t), 9) for t in day}), 8)

    def test_night_stays_zero(self):
        self.assertEqual(self.Solar().get_value(datetime=self.pd.Timestamp("2025-06-21 00:00")), 0.0)

    def test_bad_persistence(self):
        with self.assertRaises(ValueError):
            self.Solar({'day_persistence': 1.0})

class TestSolarCapacityFade(unittest.TestCase):
    """Solar3: output fades by a fixed share each year after installation."""

    def setUp(self):
        import pandas as pd
        from energy_net.grid_entities.production.production_dynamics import SolarProductionDynamics
        self.pd = pd
        self.Solar = SolarProductionDynamics

    def test_new_panels_are_at_full_health(self):
        d = self.Solar({'install_date': '2025-01-01'})
        self.assertEqual(d.health(self.pd.Timestamp('2025-01-01')), 1.0)
        self.assertEqual(d.health(self.pd.Timestamp('2024-06-01')), 1.0)   # before install: no fade

    def test_default_is_half_a_percent_a_year(self):
        d = self.Solar({'install_date': '2015-01-01'})
        self.assertAlmostEqual(d.health(self.pd.Timestamp('2025-01-01')), 0.995 ** 10, places=4)

    def test_default_install_date_is_start_date(self):
        d = self.Solar({'start_date': '2025-03-01'})
        self.assertEqual(d.install_date, self.pd.Timestamp('2025-03-01'))

    def test_fade_lowers_output_by_the_same_share(self):
        noon = self.pd.Timestamp('2025-06-21 12:00')
        new = self.Solar({'install_date': '2025-06-21', 'clouds': False})
        old = self.Solar({'install_date': '2015-06-21', 'clouds': False, 'degradation_per_year': 0.01})
        self.assertAlmostEqual(old.get_value(datetime=noon) / new.get_value(datetime=noon), 0.99 ** 10, places=3)

    def test_no_fade_when_zero(self):
        d = self.Solar({'install_date': '2000-01-01', 'degradation_per_year': 0.0})
        self.assertEqual(d.health(self.pd.Timestamp('2025-01-01')), 1.0)

    def test_timezone_aware_time_works(self):
        d = self.Solar({'install_date': '2015-01-01'})
        naive = self.pd.Timestamp('2025-01-01 12:00')
        aware = self.pd.Timestamp('2025-01-01 12:00', tz='UTC')
        self.assertAlmostEqual(d.health(aware), d.health(naive))

    def test_bad_fade(self):
        with self.assertRaises(ValueError):
            self.Solar({'degradation_per_year': -0.01})

if __name__ == '__main__':
    unittest.main()
