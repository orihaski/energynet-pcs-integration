"""Rooftop solar in the PCS environment: what it saves, and how well it can be forecast.

Usage (from the repo root):  python examples/production_demo.py

1. Runs every test day of the default PCSEnv twice with the battery left idle
   (action 0): without production and with SolarProductionDynamics.
2. Scores the simple day-ahead forecasts (prediction/production_forecast.py)
   on synthetic solar: trained before the test period, scored on it.
Everything is synthetic (default parameters, no real weather).
"""
import numpy as np
import pandas as pd

from energy_net.grid_entities.production.production_dynamics import SolarProductionDynamics
from energy_net.grid_entities.production.production_unit import ProductionUnit
from energy_net.gym_envs.pcs_env import PCSEnv
from prediction.production_forecast import (
    clear_sky_series, forecast_clear_sky_yesterday, forecast_climatology, forecast_persistence,
    score, synthetic_production,
)

TEST_START = pd.Timestamp("2025-07-09")


def run_test_days(production_units=None):
    env = PCSEnv(verbosity=0, production_units=production_units)
    days = pd.date_range(env.test_df.index[0].normalize(), env.test_df.index[-1].normalize(), freq="D")
    totals = {"money": 0.0, "imports": 0.0, "production": 0.0, "consumption": 0.0, "days": 0}
    for day in days:
        try:
            env.reset(start_date=day)
        except (ValueError, KeyError):
            continue                      # a day the env cannot start (missing data or forecast)
        for _ in range(env.max_steps):
            info = env.step(np.zeros(1, dtype=np.float32))[4]
            totals["money"] += info["step_money"]
            totals["imports"] += info["grid_import_units"]
            totals["consumption"] += info["consumption_units"]
            totals["production"] += env.pcs.get_production()
        totals["days"] += 1
    return totals


def main():
    none = run_test_days()
    solar = run_test_days([ProductionUnit(SolarProductionDynamics(), {"production_capacity": 8.0})])
    print(f"test days: {solar['days']}")
    print(f"without production: money {none['money']:.2f}, bought {none['imports']:.1f}")
    print(f"with solar:         money {solar['money']:.2f}, bought {solar['imports']:.1f}, "
          f"produced {solar['production']:.1f} ({100 * solar['production'] / solar['consumption']:.0f}% of consumption)")
    print(f"saved {solar['money'] - none['money']:.2f}; bought {100 * (1 - solar['imports'] / none['imports']):.0f}% less")

    d = SolarProductionDynamics()
    y = synthetic_production(d, "2023-12-01", (pd.Timestamp("2025-12-02") - pd.Timestamp("2023-12-01")).days)
    cs = clear_sky_series(d, y.index)
    test = pd.Series(y.index >= TEST_START, index=y.index)
    for name, f in {"same half-hour yesterday": forecast_persistence(y),
                    "average by month and half-hour": forecast_climatology(y, TEST_START),
                    "clear sky x yesterday's clearness": forecast_clear_sky_yesterday(y, cs)}.items():
        print(f"{name:36s} nMAE {score(y, f, test)['nmae_daytime_pct']:.1f}%")


if __name__ == "__main__":
    main()
