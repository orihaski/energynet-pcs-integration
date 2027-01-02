"""Specification tests for electricity settlement and experimental shaping."""

import numpy as np
import pandas as pd
import pytest

from energy_net.gym_envs.pcs_rewards import (
    net_meter_reward,
    net_meter_reward_with_shortage_penalty,
)
from energy_net.gym_envs.pcs_env import PCSEnv
from energy_net.grid_entities.management.price_curve import ActionBasedPriceStrategy


@pytest.mark.parametrize("exchange, buy, sell, expected", [
    (5.0, 0.10, 0.10, -0.50),
    (-7.0, 0.20, 0.05, 0.35),
    (0.0, 0.20, 0.05, 0.0),
])
def test_net_meter_reward(exchange, buy, sell, expected):
    assert net_meter_reward(exchange, buy, sell) == pytest.approx(expected)


def test_optional_penalty_preserves_bill():
    baseline = net_meter_reward(5.0, 0.10, 0.05)
    shaped = net_meter_reward_with_shortage_penalty(5.0, 0.10, 0.05, 2.0, 7.0)
    assert shaped == pytest.approx(baseline - 7.0)
    assert net_meter_reward_with_shortage_penalty(5.0, 0.10, 0.05, 0.0, 7.0) == baseline


def _env(tmp_path, penalized=False, demand=5.0, battery_parameters=None, **kwargs):
    timestamps = pd.date_range("2025-01-01", periods=3 * 48, freq="30min")
    actual = tmp_path / "consumption.csv"
    predictions = tmp_path / "predictions.csv"
    pd.DataFrame({"Datetime": timestamps, "Consumption": demand}).to_csv(actual, index=False)
    pd.DataFrame({
        "timestamp": timestamps,
        "predicted_consumption": demand,
        **{key: np.zeros(len(timestamps)) for key in (
            "sin_time", "cos_time", "sin_week", "cos_week",
            "sin_year", "cos_year", "is_weekend"
        )},
    }).to_csv(predictions, index=False)

    # ISO buys from PCS at 0.05, sells to PCS at 0.20.
    iso_buy_action = np.full(48, 0.25, dtype=np.float32)
    iso_sell_action = np.ones(48, dtype=np.float32)
    price_strategy = ActionBasedPriceStrategy(
        action=np.r_[iso_buy_action, iso_sell_action],
        use_asymmetric_pricing=True,
        price_min=0.0, price_max=0.20,
    )
    return PCSEnv(
        test_data_file=str(actual), predictions_file=str(predictions),
        price_strategy=price_strategy, include_shortage_penalty=penalized,
        shortage_penalty=7.0, verbosity=0,
        battery_parameters=battery_parameters, **kwargs,
    )


@pytest.mark.parametrize("penalized", [False, True])
def test_two_tariffs_and_reward_variants(tmp_path, penalized):
    env = _env(tmp_path, penalized=penalized)
    try:
        observation, _ = env.reset(start_date="2025-01-02 00:00")
        assert observation.dtype == np.float32
        assert observation.shape == (109,)
        assert env.observation_space.shape == (109,)
        assert observation[2] == pytest.approx(0.20)  # PCS buy/import tariff
        assert observation[3] == pytest.approx(0.05)  # PCS sell/export tariff
        assert observation[4] == pytest.approx(5.0 / 10.0)  # forecast starts here

        _, reward, _, _, info = env.step(np.array([3.0], dtype=np.float32))
        assert info["energy_sold_or_bought_units"] == pytest.approx(3.0)
        assert info["uncovered_consumption_units"] == pytest.approx(2.0)
        assert info["grid_exchange_units"] == pytest.approx(5.0)
        assert info["step_money"] == pytest.approx(-1.0)
        assert info["shortage_penalty"] == pytest.approx(7.0 if penalized else 0.0)
        assert reward == pytest.approx(-8.0 if penalized else -1.0)
        assert env.get_money() == pytest.approx(-1.0)
    finally:
        env.close()


def test_observed_tariffs_match_settlement_at_nonmidnight_start(tmp_path):
    env = _env(tmp_path)
    try:
        observation, _ = env.reset(start_date="2025-01-02 18:00")
        assert observation[2] == pytest.approx(.20)
        assert observation[3] == pytest.approx(.05)
        for i in range(13):  # crosses the midnight boundary
            buy, sell = float(observation[2]), float(observation[3])
            observation, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
            assert info["buy_tariff"] == pytest.approx(buy)
            assert info["sell_tariff"] == pytest.approx(sell)
        assert env.current_datetime == pd.Timestamp("2025-01-03 00:30")
    finally:
        env.close()


def test_export_is_valued_at_pcs_sell_tariff(tmp_path):
    env = _env(tmp_path, demand=3.0)
    try:
        env.reset(start_date="2025-01-02 00:00")
        env.pcs.storage_units[0].reset(10.0)
        _, reward, _, _, info = env.step(np.array([-8.0], dtype=np.float32))
        assert info["storage_after_units"] == pytest.approx(0.0)
        assert info["uncovered_consumption_units"] == pytest.approx(1.0)
        assert info["grid_exchange_units"] == pytest.approx(-7.0)
        assert info["step_money"] == pytest.approx(0.35)
        assert reward == pytest.approx(0.35)
    finally:
        env.close()


def test_tariff_slot_uses_calendar_clock_across_midnight(tmp_path):
    env = _env(tmp_path)
    # ISO buy (PCS sell) tariff varies by calendar slot; ISO sell (PCS buy)
    # tariff is fixed at 0.20 to keep non-inverted tariffs.
    iso_buy = np.arange(48, dtype=np.float32) / 100.0
    iso_sell = np.ones(48, dtype=np.float32)
    env.set_price_strategy(ActionBasedPriceStrategy(
        action=np.r_[iso_buy, iso_sell],
        use_asymmetric_pricing=True, price_min=0.0, price_max=0.20,
    ))
    try:
        observation, _ = env.reset(start_date="2025-01-02 18:00")
        assert observation[3] == pytest.approx(0.20 * 0.36)
        for _ in range(11):
            observation, _, _, _, _ = env.step(np.array([0.0], dtype=np.float32))
        assert env.current_datetime == pd.Timestamp("2025-01-02 23:30")
        assert observation[3] == pytest.approx(0.20 * 0.47)
        observation, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        assert info["sell_tariff"] == pytest.approx(0.20 * 0.47)
        assert env.current_datetime == pd.Timestamp("2025-01-03 00:00")
        assert observation[3] == pytest.approx(0.0)
    finally:
        env.close()


def test_strategy_change_invalidates_cached_tariffs(tmp_path):
    env = _env(tmp_path)
    try:
        obs, _ = env.reset(start_date="2025-01-02 00:00")
        assert obs[2] == pytest.approx(0.20)
        env.set_price_strategy(ActionBasedPriceStrategy(
            action=np.full(48, 0.5, dtype=np.float32),
            use_asymmetric_pricing=False, price_min=0.0, price_max=0.20,
        ))
        changed = env._get_obs()
        assert changed[2] == pytest.approx(.10)
        assert changed[3] == pytest.approx(.10)
    finally:
        env.close()


def test_rl_price_strategy_uses_one_prediction_for_both_tariffs(tmp_path):
    from unittest.mock import Mock
    from energy_net.grid_entities.management.price_curve import RLPriceCurveStrategy
    mock_iso = Mock()
    mock_iso.predict.return_value = (
        np.r_[np.full(48, .25), np.ones(48)].astype(np.float32), None
    )
    env = _env(tmp_path)
    env.set_price_strategy(RLPriceCurveStrategy(
        iso_model=mock_iso, use_asymmetric_pricing=True,
        price_min=0.0, price_max=0.20,
    ))
    try:
        observation, _ = env.reset(start_date="2025-01-02 00:00")
        assert observation[2] == pytest.approx(.20)
        assert observation[3] == pytest.approx(.05)
        env.step(np.array([0.0], dtype=np.float32))
        assert mock_iso.predict.call_count == 1
    finally:
        env.close()


def test_action_is_energy_per_half_hour_step(tmp_path):
    env = _env(tmp_path, demand=0.0)
    try:
        env.reset(start_date="2025-01-02 00:00")
        battery = env.pcs.storage_units[0]
        assert battery.dt_hours == pytest.approx(0.5)

        # The action is energy, so the step length does not scale it.
        for action, expected in ((10.0, 10.0), (-4.0, 6.0)):
            _, _, _, _, info = env.step(np.array([action], dtype=np.float32))
            assert info["energy_sold_or_bought_units"] == pytest.approx(action)
            assert info["storage_after_units"] == pytest.approx(expected)

        # A power limit of 5 allows only 2.5 units of energy in half an hour.
        battery.charge_rate_max = 5.0
        _, _, _, _, info = env.step(np.array([10.0], dtype=np.float32))
        assert info["energy_sold_or_bought_units"] == pytest.approx(2.5)
    finally:
        env.close()


@pytest.mark.parametrize("penalized", [False, True])
def test_wear_cost_is_charged_apart_from_bill_and_penalty(tmp_path, penalized):
    # A full cycle of the 100-unit battery costs 1000 / 500 = 2.
    env = _env(tmp_path, penalized=penalized, battery_parameters={
        "cycle_life": 500, "replacement_cost": 1000,
    })
    try:
        env.reset(start_date="2025-01-02 00:00")
        _, reward, _, _, info = env.step(np.array([3.0], dtype=np.float32))
        # Charging 3 and covering 3 of the demand moves 6 units: 0.03 cycles.
        penalty = 7.0 if penalized else 0.0
        assert info["wear_cost"] == pytest.approx(0.06)
        assert info["step_money"] == pytest.approx(-1.0)
        assert info["shortage_penalty"] == pytest.approx(penalty)
        assert reward == pytest.approx(-1.0 - penalty - 0.06)
        assert env.get_money() == pytest.approx(-1.0)

        _, second_reward, _, _, info = env.step(np.array([3.0], dtype=np.float32))
        assert info["wear_cost"] == pytest.approx(0.06)
        assert info["total_wear_cost_so_far"] == pytest.approx(0.12)
        assert info["total_reward_so_far"] == pytest.approx(reward + second_reward)

        env.reset(start_date="2025-01-02 00:00")
        assert env.pcs.storage_units[0].wear_cost == 0.0
    finally:
        env.close()


def test_wear_can_be_left_out_of_the_reward(tmp_path):
    env = _env(tmp_path, battery_parameters={
        "cycle_life": 500, "replacement_cost": 1000,
    }, include_wear_in_reward=False)
    try:
        env.reset(start_date="2025-01-02 00:00")
        _, reward, _, _, info = env.step(np.array([3.0], dtype=np.float32))
        assert info["wear_cost"] == pytest.approx(0.06)
        assert reward == pytest.approx(info["step_money"])
    finally:
        env.close()


def test_wear_is_free_by_default(tmp_path):
    env = _env(tmp_path)
    try:
        env.reset(start_date="2025-01-02 00:00")
        _, reward, _, _, info = env.step(np.array([3.0], dtype=np.float32))
        assert info["wear_cost"] == 0.0
        assert reward == info["step_money"]
    finally:
        env.close()


def test_battery_price_without_lifetime_raises(tmp_path):
    with pytest.raises(ValueError, match="replacement_cost"):
        _env(tmp_path, battery_parameters={"replacement_cost": 1000})


@pytest.mark.parametrize(
    "initial, action, traded, served, uncovered, storage_after",
    [
        pytest.param(50.0, 10.0, 10.0, 4.0, 0.0, 54.0, id="charge-and-serve"),
        pytest.param(50.0, -8.0, -8.0, 4.0, 0.0, 35.0, id="sell-and-serve"),
        pytest.param(2.5, 0.0, 0.0, 2.0, 2.0, 0.0, id="nearly-empty"),
        pytest.param(95.5, 10.0, 5.0, 4.0, 0.0, 95.0, id="nearly-full"),
    ],
)
def test_bill_counts_energy_after_battery_losses(
    tmp_path, initial, action, traded, served, uncovered, storage_after
):
    env = _env(tmp_path, demand=4.0, battery_parameters={
        "charge_efficiency": 0.9, "discharge_efficiency": 0.8,
    })
    try:
        env.reset(start_date="2025-01-02 00:00")
        env.pcs.storage_units[0].reset(initial)
        _, reward, _, _, info = env.step(np.array([action], dtype=np.float32))
        exchange = traded + uncovered
        assert info["energy_sold_or_bought_units"] == pytest.approx(traded)
        assert info["battery_energy_used_for_consumption_units"] == pytest.approx(served)
        assert info["uncovered_consumption_units"] == pytest.approx(uncovered)
        assert info["storage_after_units"] == pytest.approx(storage_after)
        assert info["storage_after_command_units"] == pytest.approx(storage_after + served / 0.8)
        assert info["grid_exchange_units"] == pytest.approx(exchange)
        assert reward == pytest.approx(net_meter_reward(exchange, 0.20, 0.05))
    finally:
        env.close()


def test_inverter_limit_is_shared_by_action_and_demand(tmp_path):
    env = _env(tmp_path, demand=1.5, inverter_power_max=5.0)
    try:
        env.reset(start_date="2025-01-02 00:00")
        env.pcs.storage_units[0].reset(50.0)
        observation, _, _, _, info = env.step(np.array([-2.0], dtype=np.float32))
        # 5 kW for half an hour is 2.5: the action takes 2, the demand gets 0.5.
        assert info["energy_sold_or_bought_units"] == pytest.approx(-2.0)
        assert info["battery_energy_used_for_consumption_units"] == pytest.approx(0.5)
        assert info["uncovered_consumption_units"] == pytest.approx(1.0)
        assert info["grid_exchange_units"] == pytest.approx(-1.0)
        # The next decision sees the full limit again.
        assert info["available_discharge_units"] == pytest.approx(2.5)
        assert observation[4 + 2 * env.prediction_horizon + 1] == pytest.approx(0.25)
    finally:
        env.close()


def test_full_day_with_all_battery_features(tmp_path):
    # A 20 kW inverter passes up to 10 units of energy in half an hour.
    limit, efficiency, demand = 10.0, 0.95, 4.0
    env = _env(tmp_path, demand=demand, inverter_power_max=20.0, battery_parameters={
        "charge_efficiency": efficiency, "discharge_efficiency": efficiency,
        "cycle_life": 500, "replacement_cost": 1000,
        "taper_start_soc": 0.8, "taper_end_power": 0.1,
        "inverter_idle_loss": 0.008, "inverter_load_loss": 0.02,
    })

    def after_inverter(energy):
        if abs(energy) < 1e-6:
            return 0.0
        loss = limit * (0.008 + 0.02 * (energy / limit) ** 2)
        return max(energy - loss, 0.0) if energy > 0 else energy - loss

    def stored(energy):
        return energy * efficiency if energy > 0 else energy / efficiency

    # Sell from an empty battery, charge until the taper, then sell until empty.
    actions = [-10.0] * 2 + [10.0] * 26 + [-10.0] * 20
    total_reward = 0.0
    tapered = limited = emptied = 0
    try:
        env.reset(start_date="2025-01-02 00:00")
        for step, action in enumerate(actions):
            _, reward, terminated, _, info = env.step(np.array([action], dtype=np.float32))
            before, after = info["storage_before_units"], info["storage_after_units"]
            traded = info["energy_sold_or_bought_units"]
            exchange = info["grid_exchange_units"]
            net = exchange - demand  # through the inverter in the whole step

            # Energy: the agent's action first, then the house.
            by_action = stored(after_inverter(traded))
            by_house = stored(after_inverter(net) - after_inverter(traded))
            assert after == pytest.approx(before + by_action + by_house, abs=1e-6)
            assert 0.0 <= after <= 100.0
            assert abs(net) <= limit + 1e-6

            # Taper: no faster than the power allowed at the start of the step.
            if action > 0 and before > 80.0:
                allowed = 1 - 0.9 * (before - 80.0) / 20.0
                assert by_action <= stored(after_inverter(limit)) * allowed + 1e-6
                tapered += 1

            # Money: a full cycle moves 200 units and costs 1000 / 500 = 2.
            wear_cost = 2.0 * (abs(by_action) + abs(by_house)) / 200.0
            assert info["wear_cost"] == pytest.approx(wear_cost, abs=1e-6)
            assert reward == pytest.approx(
                net_meter_reward(exchange, 0.20, 0.05) - wear_cost, abs=1e-6)

            total_reward += reward
            limited += abs(net) > limit - 1e-6
            emptied += after < 0.1
            assert terminated == (step == len(actions) - 1)

        assert info["total_reward_so_far"] == pytest.approx(total_reward)
        # The day really went through every special case.
        assert tapered and limited and emptied
    finally:
        env.close()
