"""Forecast1: the simple production forecasts."""
import unittest

import numpy as np
import pandas as pd

from energy_net.grid_entities.production.production_dynamics import SolarProductionDynamics
from prediction.production_forecast import (
    clear_sky_series, daily_clearness, forecast_clear_sky_yesterday, forecast_climatology,
    forecast_persistence, score, synthetic_production,
)


def repeating_days(days=10, start="2025-06-01"):
    index = pd.date_range(start, periods=48 * days, freq="30min")
    one_day = np.clip(np.sin((np.arange(48) - 12) / 24 * np.pi), 0, None) * 5
    return pd.Series(np.tile(one_day, days), index=index)


class TestProductionForecasts(unittest.TestCase):

    def test_persistence_is_perfect_when_every_day_is_the_same(self):
        y = repeating_days()
        f = forecast_persistence(y)
        self.assertTrue(f.iloc[:48].isna().all())          # no yesterday for day 1
        self.assertEqual(score(y, f)["mae"], 0.0)

    def test_climatology_is_the_monthly_average(self):
        y = repeating_days(days=20)
        y.iloc[48 * 3 + 24] += 10.0                         # one odd half-hour in the training days
        f = forecast_climatology(y, "2025-06-11")
        self.assertAlmostEqual(f.iloc[24], y.iloc[24] + 10.0 / 10, places=9)

    def test_clear_sky_yesterday(self):
        d = SolarProductionDynamics({'clouds': False, 'degradation_per_year': 0.0})
        y = synthetic_production(d, "2025-06-01", 5)
        cs = clear_sky_series(d, y.index)
        half = y * 0.5                                       # every day exactly half as bright
        k = daily_clearness(half, cs)
        self.assertTrue(np.allclose(k.values, 0.5))
        f = forecast_clear_sky_yesterday(half, cs)
        self.assertAlmostEqual(score(half, f)["mae"], 0.0, places=9)

    def test_score_is_in_percent_of_daytime_output(self):
        y = pd.Series([0.0, 2.0, 4.0, 0.0])
        f = pd.Series([0.0, 3.0, 3.0, 0.0])
        s = score(y, f)
        self.assertAlmostEqual(s["nmae_daytime_pct"], 100 * 1.0 / 3.0)
        self.assertAlmostEqual(s["bias"], 0.0)

    def test_on_synthetic_weather_all_beat_nothing(self):
        """With clouds, no forecast is perfect, but all of them beat forecasting zero."""
        d = SolarProductionDynamics({'seed': 3})
        y = synthetic_production(d, "2024-06-01", 395)      # a year of training, a month of test
        cs = clear_sky_series(d, y.index)
        test = pd.Series(y.index >= pd.Timestamp("2025-06-01"), index=y.index)
        zero = score(y, 0 * y, test)["nmae_daytime_pct"]
        for f in (forecast_persistence(y), forecast_climatology(y, "2025-06-01"),
                  forecast_clear_sky_yesterday(y, cs)):
            err = score(y, f, test)["nmae_daytime_pct"]
            self.assertGreater(err, 0.0)
            self.assertLess(err, zero)


if __name__ == '__main__':
    unittest.main()
