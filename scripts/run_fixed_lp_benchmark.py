#!/usr/bin/env python3
"""Re-score default and realistic_home with the fixed LP and a wear-aware LP."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import SAC
from torch import nn

from energy_net.gym_envs.pcs_env import PCSEnv
from energy_net.gym_envs.pcs_optimal import solve_pcs_milp, wear_cost_per_cell_unit
from energy_net.gym_envs.pcs_presets import REALISTIC_HOME_BATTERY, realistic_home_kwargs

SEEDS = [0, 1, 2, 3, 4]
SCENARIOS = ["2025-07-10", "2025-08-15", "2025-09-20", "2025-10-25", "2025-11-15"]
torch.set_num_threads(1)


def make_env(config, seed):
    if config == "default":
        return PCSEnv(verbosity=0)
    return PCSEnv(**realistic_home_kwargs(seed=seed))


def wear_price(config):
    if config == "default":
        return 0.0
    return wear_cost_per_cell_unit(
        REALISTIC_HOME_BATTERY["replacement_cost"],
        REALISTIC_HOME_BATTERY["cycle_life"],
    )


def realized(env, start, seed):
    env.reset(start_date=start, seed=seed)
    consumption, production, buy, sell = [], [], [], []
    for _ in range(env.max_steps):
        b, s = env._get_current_prices()
        info = env.step(np.zeros(1, dtype=np.float32))[4]
        consumption.append(info["consumption_units"])
        production.append(float(env.pcs.get_production()))
        buy.append(b)
        sell.append(s)
    battery = env.pcs.storage_units[0]
    inverter = battery.inverter_power_max
    return {
        "consumption": np.asarray(consumption, dtype=float),
        "production": np.asarray(production, dtype=float),
        "buy": np.asarray(buy, dtype=float),
        "sell": np.asarray(sell, dtype=float),
        "charge_efficiency": float(battery.charge_efficiency),
        "discharge_efficiency": float(battery.discharge_efficiency),
        "inverter_energy_max": None if not np.isfinite(inverter) else float(inverter * env.dt_hours),
        "export_surplus": bool(env.export_surplus),
    }


def plan(data, price):
    return solve_pcs_milp(
        data["consumption"], data["buy"], data["sell"], data["production"],
        charge_efficiency=data["charge_efficiency"],
        discharge_efficiency=data["discharge_efficiency"],
        inverter_energy_max=data["inverter_energy_max"],
        export_surplus=data["export_surplus"],
        wear_cost_per_unit=price,
    )


def rollout(env, start, seed, action_fn):
    obs, _ = env.reset(start_date=start, seed=seed)
    money = wear = 0.0
    oob = 0
    for _ in range(env.max_steps):
        storage = float(env.pcs.get_total_storage())
        action = np.asarray(action_fn(obs), dtype=np.float32).reshape(-1)
        requested = float(action[0])
        if storage + requested < -1e-8 or storage + requested > 100.0 + 1e-8:
            oob += 1
        obs, _, terminated, _, info = env.step(action)
        money += float(info["step_money"])
        wear += float(info.get("wear_cost", 0.0))
        if terminated:
            break
    return {"cost": -money, "wear_cost": wear, "total": -money + wear, "requested_oob": oob}


def eligible_starts(env, seed, limit=142):
    starts = []
    for timestamp in env.test_df.index[::48]:
        try:
            env.reset(start_date=str(timestamp), seed=seed)
        except Exception:
            continue
        starts.append(str(timestamp))
        if len(starts) >= limit:
            break
    return starts


def train_wear_clone(seed, model_path: Path):
    """Fit the SAC actor to wear-aware LP actions. Later SAC updates erased this fit."""
    if model_path.exists():
        return SAC.load(str(model_path), device="cpu")
    env = make_env("realistic_home", seed)
    price = wear_price("realistic_home")
    observations, actions = [], []
    for start in eligible_starts(env, seed):
        data = realized(env, start, seed)
        day_actions = plan(data, price)["actions"]
        obs, _ = env.reset(start_date=start, seed=seed)
        for action in day_actions:
            observations.append(np.asarray(obs, dtype=np.float32))
            actions.append(float(action))
            obs, _, terminated, _, _ = env.step(np.array([action], dtype=np.float32))
            if terminated:
                break
    features = torch.tensor(np.asarray(observations))
    targets = torch.tensor(np.asarray(actions), dtype=torch.float32).unsqueeze(1)
    net = nn.Sequential(nn.Linear(features.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    best_state, best_loss = None, float("inf")
    for _ in range(80):
        order = torch.randperm(len(features))
        losses = []
        for offset in range(0, len(features), 256):
            index = order[offset:offset + 256]
            prediction = 10.0 * torch.tanh(net(features[index]))
            loss = torch.mean((prediction - targets[index]) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        mean_loss = float(np.mean(losses))
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
    net.load_state_dict(best_state)
    model = SAC("MlpPolicy", env, verbose=0, seed=seed, device="cpu")
    with torch.no_grad():
        model.actor.latent_pi[0].weight.copy_(net[0].weight)
        model.actor.latent_pi[0].bias.copy_(net[0].bias)
        model.actor.latent_pi[2].weight.copy_(net[2].weight)
        model.actor.latent_pi[2].bias.copy_(net[2].bias)
        model.actor.mu.weight.copy_(net[4].weight)
        model.actor.mu.bias.copy_(net[4].bias)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    env.close()
    print(f"saved clone seed={seed} train_mse={best_loss:.4f}", flush=True)
    return model


def gap_pct(cost, baseline):
    if abs(baseline) < 1e-12:
        return None
    return 100.0 * (cost - baseline) / abs(baseline)


def main():
    out_dir = Path("results/integration_2027-01-01/fixed_lp")
    model_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path("results/integration_2027-01-01")
    rows = []
    for config in ("default", "realistic_home"):
        for seed in SEEDS:
            env = make_env(config, seed)
            scratch = None
            bill_only = None
            clone = None
            if config == "default":
                scratch = SAC.load(str(root / "models" / f"default_sac_seed{seed}.zip"), device="cpu")
            else:
                scratch = SAC.load(str(root / "models" / f"realistic_home_sac_seed{seed}.zip"), device="cpu")
                bill_only = SAC.load(
                    str(root / "long_training" / "bill_only_reward" / "models" / f"sac_bill_seed{seed}_100000.zip"),
                    device="cpu",
                )
                clone = train_wear_clone(seed, model_dir / f"sac_wear_clone_seed{seed}.zip")
            for start in SCENARIOS:
                data = realized(env, start, seed)
                bill_plan = plan(data, 0.0)
                wear_plan = plan(data, wear_price(config))
                policies = {
                    "lp_bill": lambda obs, actions=iter(bill_plan["actions"]): np.array([next(actions)]),
                    "lp_wear": lambda obs, actions=iter(wear_plan["actions"]): np.array([next(actions)]),
                    "idle": lambda obs: np.array([0.0]),
                    "random": None,
                    "sac_scratch": lambda obs, model=scratch: model.predict(obs, deterministic=True)[0],
                }
                rng = np.random.default_rng(seed)
                policies["random"] = lambda obs, rng=rng: rng.uniform(-10, 10, size=(1,))
                if bill_only is not None:
                    policies["sac_bill_only"] = lambda obs, model=bill_only: model.predict(obs, deterministic=True)[0]
                    policies["sac_wear_clone"] = lambda obs, model=clone: model.predict(obs, deterministic=True)[0]
                scored = {}
                for name, action_fn in policies.items():
                    scored[name] = rollout(env, start, seed, action_fn)
                wear_total = scored["lp_wear"]["total"]
                for name, result in scored.items():
                    rows.append({
                        "config": config,
                        "seed": seed,
                        "scenario": start,
                        "policy": name,
                        "cost": result["cost"],
                        "wear_cost": result["wear_cost"],
                        "total": result["total"],
                        "requested_oob": result["requested_oob"],
                        "gap_total_pct": gap_pct(result["total"], wear_total),
                    })
                print(
                    f"{config} seed={seed} {start}: "
                    f"lp_bill={scored['lp_bill']['cost']:.3f} "
                    f"lp_wear_total={scored['lp_wear']['total']:.3f} "
                    f"idle_total={scored['idle']['total']:.3f}",
                    flush=True,
                )
            env.close()

    summary = {}
    for config in ("default", "realistic_home"):
        summary[config] = {}
        for policy in sorted({row["policy"] for row in rows if row["config"] == config}):
            group = [row for row in rows if row["config"] == config and row["policy"] == policy]
            summary[config][policy] = {
                "mean_bill": float(np.mean([row["cost"] for row in group])),
                "mean_wear": float(np.mean([row["wear_cost"] for row in group])),
                "mean_total": float(np.mean([row["total"] for row in group])),
                "mean_gap_total_pct": float(np.mean([row["gap_total_pct"] for row in group])),
                "mean_requested_oob": float(np.mean([row["requested_oob"] for row in group])),
                "n": len(group),
            }
    (out_dir / "benchmark.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    with (out_dir / "benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for config in ("default", "realistic_home"):
        policies = list(summary[config])
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(policies, [summary[config][policy]["mean_total"] for policy in policies])
        ax.set_ylabel("Mean bill + wear")
        ax.set_title(f"Total cost by policy — {config}")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(out_dir / f"total_by_policy_{config}.png", dpi=140)
        plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
