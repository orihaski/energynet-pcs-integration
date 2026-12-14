"""Basic integration checks for the upstream PCS and ISO components.

The tests build the public environments from their default settings, step
them with actions drawn from the declared action spaces, and run one
battery plus one production unit and one consumption unit through a PCS
update. Nothing here trains a policy.
"""

from __future__ import annotations

import os

import numpy as np

from energy_net.common import defs
from energy_net.foundation.model import Action, State
from energy_net.grid_entities.PCSUnit.pcs_unit import PCSUnit
from energy_net.grid_entities.consumption.consumption_dynamics import (
    ConstantConsumptionDynamics,
)
from energy_net.grid_entities.consumption.consumption_unit import ConsumptionUnit
from energy_net.grid_entities.production.production_dynamics import (
    ConstantProductionDynamics,
)
from energy_net.grid_entities.production.production_unit import ProductionUnit
from energy_net.grid_entities.storage.battery import Battery
from energy_net.grid_entities.storage.battery_dynamics import DeterministicBattery
from energy_net.gym_envs.iso_env import ISOEnv
from energy_net.gym_envs.pcs_env import PCSEnv

# PCSEnv() loads these paths when no files are passed. ISOEnv requires the
# paths explicitly; they are the same bundled series.
_DATA_DIR = os.path.join(
    os.path.dirname(__file__), "gym", "data_for_tests"
)
DEFAULT_ACTUAL_CSV = os.path.join(
    _DATA_DIR, "synthetic_household_consumption_test.csv"
)
DEFAULT_PREDICTED_CSV = os.path.join(
    _DATA_DIR, "consumption_predictions.csv"
)

SHORT_STEPS = 8
RNG_SEED = 0


def _is_finite(value) -> bool:
    return bool(np.isfinite(np.asarray(value, dtype=float)).all())


def _assert_matches_space(space, value, name: str) -> None:
    array = np.asarray(value)
    assert array.shape == tuple(space.shape), (
        f"{name} shape {array.shape} does not match declared {space.shape}"
    )
    assert space.contains(array), f"{name} is outside the declared space"
    assert _is_finite(array), f"{name} is not finite"


def _rollout(env, steps: int):
    """Reset, then take `steps` actions sampled from the action space."""
    env.action_space.seed(RNG_SEED)
    observation, _info = env.reset(seed=RNG_SEED)
    _assert_matches_space(env.observation_space, observation, "observation")

    rewards = []
    for _ in range(steps):
        action = env.action_space.sample()
        _assert_matches_space(env.action_space, action, "action")
        observation, reward, terminated, truncated, _info = env.step(action)
        _assert_matches_space(env.observation_space, observation, "observation")
        assert _is_finite(reward), f"reward is not finite: {reward!r}"
        rewards.append(float(reward))
        if terminated or truncated:
            observation, _info = env.reset(seed=RNG_SEED)
            _assert_matches_space(
                env.observation_space, observation, "observation"
            )
    return rewards


def _default_pcs_unit():
    """Battery, production, and consumption using each class's default dynamics.

    The battery limits are the ones PCSEnv configures: storage in [0, 100].
    Production and consumption capacities are the library default loads,
    because those units require a capacity and do not define one of their own.
    """
    battery = Battery(
        dynamics=DeterministicBattery(model_parameters={}),
        config={"min": 0.0, "max": 100.0, "init": 0.0},
    )
    production = ProductionUnit(
        dynamics=ConstantProductionDynamics(params={}),
        config={"production_capacity": defs.DEFAULT_PROD_BASE_LOAD},
    )
    consumption = ConsumptionUnit(
        dynamics=ConstantConsumptionDynamics(params={}),
        config={"consumption_capacity": defs.DEFAULT_CONS_BASE_LOAD},
    )
    pcs = PCSUnit(
        storage_units=[battery],
        production_units=[production],
        consumption_units=[consumption],
    )
    return pcs, battery, production, consumption


def test_pcs_env_reset_and_random_steps():
    """Default PCSEnv resets and accepts a few actions from its action space."""
    env = PCSEnv()
    rewards = _rollout(env, SHORT_STEPS)
    assert len(rewards) == SHORT_STEPS
    assert env.action_space.shape == (1,)
    assert env.observation_space.shape[0] == 109


def test_iso_env_reset_and_random_steps():
    """ISOEnv, on the bundled default series and its constructor defaults, steps."""
    env = ISOEnv(
        actual_csv=DEFAULT_ACTUAL_CSV,
        predicted_csv=DEFAULT_PREDICTED_CSV,
    )
    rewards = _rollout(env, SHORT_STEPS)
    assert len(rewards) == SHORT_STEPS
    assert env.action_space.shape == (env.T * 2,)
    assert env.observation_space.shape == (env.T + env.T * env.num_features,)


def test_battery_production_and_consumption_share_a_pcs_step():
    """One PCS update applies a battery action and both energy units together."""
    pcs, battery, production, consumption = _default_pcs_unit()
    pcs.reset()

    pcs.update(
        State({"time": 0.0}),
        {"Battery_0": Action({"value": 0.0})},
    )

    assert production.get_state() == defs.DEFAULT_PROD_BASE_LOAD
    assert consumption.get_state() == defs.DEFAULT_CONS_BASE_LOAD
    # Default production (150) exceeds default consumption (100), so the
    # surplus charges the empty battery by the difference.
    assert battery.energy_level == defs.DEFAULT_PROD_BASE_LOAD - defs.DEFAULT_CONS_BASE_LOAD
    state = pcs.get_state()
    assert state["production"] == production.get_state()
    assert state["consumption"] == consumption.get_state()
    assert state["total_storage"] == battery.energy_level
    assert _is_finite(list(state.values()))


def test_soc_stays_within_configured_bounds():
    """Battery energy stays inside its configured limits over a short episode."""
    env = PCSEnv()
    env.action_space.seed(RNG_SEED)
    env.reset(seed=RNG_SEED)
    battery = env.pcs.storage_units[0]

    def _within_bounds():
        level = battery.energy_level
        assert _is_finite(level)
        assert battery.energy_min <= level <= battery.energy_max

    _within_bounds()
    for _ in range(SHORT_STEPS):
        _observation, reward, terminated, truncated, _info = env.step(
            env.action_space.sample()
        )
        assert _is_finite(reward)
        _within_bounds()
        if terminated or truncated:
            break

    pcs, unit_battery, _production, _consumption = _default_pcs_unit()
    pcs.reset()
    rng = np.random.default_rng(RNG_SEED)
    for step in range(SHORT_STEPS):
        action = float(rng.uniform(-10.0, 10.0))
        pcs.update(
            State({"time": (step + 1) / 48.0}),
            {
                "Battery_0": Action({"value": action}),
                "ProductionUnit_0": Action({"value": 0.0}),
                "ConsumptionUnit_0": Action({"value": 0.0}),
            },
        )
        level = unit_battery.energy_level
        assert _is_finite(level)
        assert unit_battery.energy_min <= level <= unit_battery.energy_max
        assert _is_finite(pcs.get_production())
        assert _is_finite(pcs.get_consumption())
