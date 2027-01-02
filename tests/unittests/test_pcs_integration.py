"""Integration checks: default PCSEnv stays put, options compose, surplus exports."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from energy_net.foundation.dynamics import EnergyDynamics
from energy_net.grid_entities.production.production_unit import ProductionUnit
from energy_net.gym_envs.pcs_env import PCSEnv
from energy_net.gym_envs.pcs_optimal import solve_pcs_milp, wear_cost_per_cell_unit
from energy_net.gym_envs.pcs_presets import realistic_home_kwargs


class ConstProduction(EnergyDynamics):
    def __init__(self, value):
        self.value = value

    def reset(self):
        pass

    def get_value(self, **kwargs):
        return self.value


def _roll(env, start, actions):
    obs, _ = env.reset(start_date=start, seed=0)
    rows = []
    for action in actions:
        obs, reward, terminated, _, info = env.step(
            np.array([action], dtype=np.float32)
        )
        rows.append(
            (
                float(info["step_money"]),
                float(info["storage_after_units"]),
                float(info["consumption_units"]),
                float(reward),
            )
        )
        if terminated:
            break
    return obs, rows


def test_default_pcsenv_matches_pre_integration_trajectory():
    env = PCSEnv(verbosity=0)
    rng = np.random.default_rng(0)
    actions = [float(rng.uniform(-10, 10)) for _ in range(48)]
    _, rows = _roll(env, "2025-07-10", actions)
    assert env.observation_space.shape == (109,)
    assert sum(row[0] for row in rows) == pytest.approx(-15.570509307047958)
    blob = json.dumps(rows, separators=(",", ":"))
    assert hashlib.sha256(blob.encode()).hexdigest() == (
        "4187f259e3c909be48b7445113254a86eacf14fa1a077233d09cfc55620ee251"
    )


def test_reset_seed_rewinds_consumption_noise():
    env = PCSEnv(verbosity=0, noise_std=0.3, noise_seed=1)
    env.reset(start_date="2025-07-10", seed=7)
    first = [
        env.step(np.zeros(1, dtype=np.float32))[4]["consumption_units"]
        for _ in range(8)
    ]
    env.reset(start_date="2025-07-10", seed=7)
    second = [
        env.step(np.zeros(1, dtype=np.float32))[4]["consumption_units"]
        for _ in range(8)
    ]
    env.reset(start_date="2025-07-10", seed=8)
    third = [
        env.step(np.zeros(1, dtype=np.float32))[4]["consumption_units"]
        for _ in range(8)
    ]
    assert first == second
    assert first != third


def test_previous_load_is_clipped_with_capacity(tmp_path):
    consumption = tmp_path / "consumption.csv"
    predictions = tmp_path / "predictions.csv"
    index = pd.date_range("2025-01-01", periods=96, freq="30min")
    pd.DataFrame({"Datetime": index, "Consumption": 8.0}).to_csv(
        consumption, index=False
    )
    pd.DataFrame(
        {"timestamp": index, "predicted_consumption": 8.0}
    ).to_csv(predictions, index=False)

    env = PCSEnv(
        test_data_file=str(consumption),
        predictions_file=str(predictions),
        consumption_capacity=6.0,
        verbosity=0,
    )
    obs, _ = env.reset(start_date="2025-01-02 00:00")
    assert obs[1] == pytest.approx(0.6)
    info = env.step(np.zeros(1, dtype=np.float32))[4]
    assert info["consumption_units"] == pytest.approx(6.0)
    assert info["consumption_clipped_units"] == pytest.approx(2.0)


def test_production_obs_only_when_solar_is_on():
    default = PCSEnv(verbosity=0)
    default.reset(start_date="2025-07-10")
    assert default.observation_space.shape == (109,)
    info = default.step(np.zeros(1, dtype=np.float32))[4]
    assert "production_units" not in info

    unit = ProductionUnit(ConstProduction(1.5), {"production_capacity": 8.0})
    solar = PCSEnv(verbosity=0, production_units=[unit])
    obs, _ = solar.reset(start_date="2025-07-10")
    assert solar.observation_space.shape == (111,)
    assert obs[-2] == pytest.approx(0.0)
    info = solar.step(np.zeros(1, dtype=np.float32))[4]
    assert info["production_units"] == pytest.approx(1.5)
    next_obs = solar._get_obs()
    assert next_obs[-2] == pytest.approx(0.15)


def test_full_battery_curtails_surplus_by_default():
    unit = ProductionUnit(ConstProduction(5.0), {"production_capacity": 8.0})
    env = PCSEnv(verbosity=0, production_units=[unit])
    env.reset(start_date="2025-07-10")
    env.pcs.storage_units[0].reset(100.0)
    info = env.step(np.zeros(1, dtype=np.float32))[4]
    leftover = 5.0 - info["consumption_units"]
    assert leftover > 0
    assert info["grid_export_units"] == pytest.approx(0.0)
    assert info["step_money"] == pytest.approx(0.0)


def test_export_surplus_sells_leftover_production():
    unit = ProductionUnit(ConstProduction(5.0), {"production_capacity": 8.0})
    env = PCSEnv(verbosity=0, production_units=[unit], export_surplus=True)
    env.reset(start_date="2025-07-10")
    env.pcs.storage_units[0].reset(100.0)
    info = env.step(np.zeros(1, dtype=np.float32))[4]
    leftover = 5.0 - info["consumption_units"]
    assert leftover > 0
    assert info["grid_export_units"] == pytest.approx(leftover)
    assert info["grid_import_units"] == pytest.approx(0.0)
    assert info["step_money"] == pytest.approx(leftover * info["sell_tariff"])


def test_default_milp_replay_matches_env_bill():
    env = PCSEnv(verbosity=0)
    start = "2025-07-10"
    env.reset(start_date=start)
    times = pd.date_range(start, periods=48, freq="30min")
    demand = env.test_df.loc[times, "Consumption"].to_numpy(dtype=float)
    buy, sell = [], []
    for ts in times:
        env.current_datetime = ts
        env.cached_day_prices = None
        env.last_price_update_date = None
        b, s = env._get_current_prices()
        buy.append(b)
        sell.append(s)
    plan = solve_pcs_milp(demand, buy, sell)
    env.reset(start_date=start)
    money = 0.0
    for action in plan["actions"]:
        money += env.step(np.array([action], dtype=np.float32))[4]["step_money"]
    assert -money == pytest.approx(plan["objective_cost"], abs=1e-4)


def _replay_bill(env, start, actions, seed=0):
    env.reset(start_date=start, seed=seed)
    money = 0.0
    for action in actions:
        money += env.step(np.array([action], dtype=np.float32))[4]["step_money"]
    return -money


def test_fixed_milp_is_not_worse_than_idle_and_can_leave_a_deficit():
    env = PCSEnv(verbosity=0)
    start = "2025-07-10"
    env.reset(start_date=start)
    times = pd.date_range(start, periods=48, freq="30min")
    demand = env.test_df.loc[times, "Consumption"].to_numpy(dtype=float)
    buy, sell = [], []
    for ts in times:
        env.current_datetime = ts
        env.cached_day_prices = None
        env.last_price_update_date = None
        b, s = env._get_current_prices()
        buy.append(b)
        sell.append(s)
    plan = solve_pcs_milp(demand, buy, sell)
    idle = _replay_bill(env, start, np.zeros(48))
    assert plan["objective_cost"] <= idle + 1e-6
    assert _replay_bill(env, start, plan["actions"]) == pytest.approx(plan["objective_cost"], abs=1e-4)

    # The inverted cover switch forced full deficit coverage. On this day the
    # old solver objective was about 0.2573; partial coverage is cheaper.
    partial = solve_pcs_milp(
        consumption=[2.44, 5.46, 0.26, 4.94, 2.49, 4.98],
        buy=[0.475, 0.107, 0.439, 0.077, 0.221, 0.243],
        sell=[0.234, 0.084, 0.292, 0.030, 0.080, 0.175],
        production=[0.06, 2.19, 0.47, 3.92, 1.64, 4.22],
        charge_efficiency=0.95,
        discharge_efficiency=0.95,
        export_surplus=True,
    )
    assert partial["objective_cost"] < 0.20


def test_wear_aware_milp_can_beat_idle_total_cost():
    price = wear_cost_per_cell_unit(20000, 4000, capacity=100)
    assert price == pytest.approx(0.025)
    # One stored unit later avoids a buy of 0.40 and costs 2 * 0.025 of wear
    # if efficiencies are 1. The wear-aware plan should still store.
    plan = solve_pcs_milp(
        consumption=[0.0, 4.0],
        buy=[0.10, 0.40],
        sell=[0.05, 0.05],
        production=[4.0, 0.0],
        export_surplus=True,
        wear_cost_per_unit=price,
    )
    idle_total = 4.0 * 0.40 - 4.0 * 0.05
    assert plan["objective_cost"] < idle_total


def test_persist_battery_wear_is_off_by_default():
    env = PCSEnv(
        verbosity=0,
        battery_parameters={"cycle_life": 4000, "replacement_cost": 20000},
    )
    env.reset(start_date="2025-07-10")
    env.step(np.array([5.0], dtype=np.float32))
    worn = env.pcs.storage_units[0].wear
    assert worn > 0
    env.reset(start_date="2025-07-10")
    assert env.pcs.storage_units[0].wear == 0.0

    kept = PCSEnv(
        verbosity=0,
        battery_parameters={"cycle_life": 4000, "replacement_cost": 20000},
        persist_battery_wear=True,
    )
    kept.reset(start_date="2025-07-10")
    kept.step(np.array([5.0], dtype=np.float32))
    worn = kept.pcs.storage_units[0].wear
    kept.reset(start_date="2025-07-10")
    assert kept.pcs.storage_units[0].wear == pytest.approx(worn)
    kept.close()
    env.close()


def test_realistic_home_preset_runs_one_day():
    env = PCSEnv(**realistic_home_kwargs(seed=0))
    obs, _ = env.reset(start_date="2025-07-10", seed=0)
    assert obs.shape == (111,)
    info = None
    for _ in range(48):
        _, _, terminated, _, info = env.step(np.zeros(1, dtype=np.float32))
    assert terminated
    assert "production_units" in info
    assert env.export_surplus is True
    assert info["total_wear_cost_so_far"] >= 0.0
