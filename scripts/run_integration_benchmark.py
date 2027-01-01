#!/usr/bin/env python3
"""Train SAC and compare LP / idle / random / SAC on default and realistic_home."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

from energy_net.gym_envs.pcs_env import PCSEnv
from energy_net.gym_envs.pcs_optimal import solve_pcs_milp
from energy_net.gym_envs.pcs_presets import realistic_home_kwargs

SEEDS = [0, 1, 2, 3, 4]
SCENARIOS = [
    "2025-07-10",
    "2025-08-15",
    "2025-09-20",
    "2025-10-25",
    "2025-11-15",
]
TRAIN_TIMESTEPS = 40_000
SOC_MIN, SOC_MAX = 0.0, 100.0


def make_env(config: str, seed: int) -> PCSEnv:
    if config == "default":
        return PCSEnv(verbosity=0, include_shortage_penalty=False)
    if config == "realistic_home":
        return PCSEnv(**realistic_home_kwargs(seed=seed))
    if config == "realistic_home_curtailed":
        kwargs = realistic_home_kwargs(seed=seed)
        kwargs["export_surplus"] = False
        return PCSEnv(**kwargs)
    raise ValueError(config)


def realized_episode(env: PCSEnv, start: str, seed: int) -> dict:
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
    return {
        "consumption": np.asarray(consumption, dtype=float),
        "production": np.asarray(production, dtype=float),
        "buy": np.asarray(buy, dtype=float),
        "sell": np.asarray(sell, dtype=float),
        "charge_efficiency": float(battery.charge_efficiency),
        "discharge_efficiency": float(battery.discharge_efficiency),
        "inverter_energy_max": (
            None
            if not np.isfinite(battery.inverter_power_max)
            else float(battery.inverter_power_max * env.dt_hours)
        ),
    }


def evaluate(env, start, seed, action_fn, record=False):
    obs, _ = env.reset(start_date=start, seed=seed)
    money = wear = export = production = consumption = 0.0
    requested_oob = 0
    traj = []
    for _ in range(env.max_steps):
        storage_before = float(env.pcs.get_total_storage())
        action = np.asarray(action_fn(obs), dtype=np.float32).reshape(-1)
        requested = float(action[0]) * float(env.action_scale)
        projected = storage_before + requested
        if projected < SOC_MIN - 1e-8 or projected > SOC_MAX + 1e-8:
            requested_oob += 1
        buy, sell = env._get_current_prices()
        obs, reward, terminated, _, info = env.step(action)
        money += float(info["step_money"])
        wear += float(info.get("wear_cost", 0.0))
        export += float(info["grid_export_units"])
        production += float(env.pcs.get_production())
        consumption += float(info["consumption_units"])
        if record:
            traj.append({
                "storage": float(info["storage_after_units"]),
                "price": float(buy),
                "consumption": float(info["consumption_units"]),
                "production": float(env.pcs.get_production()),
                "action": requested,
            })
        if terminated:
            break
    self_consumed = max(production - export, 0.0)
    return {
        "cost": -money,
        "wear_cost": wear,
        "export": export,
        "production": production,
        "consumption": consumption,
        "solar_self_consumption": (
            self_consumed / production if production > 1e-12 else None
        ),
        "requested_oob": requested_oob,
        "trajectory": traj,
    }


def load_or_train(config: str, seed: int, timesteps: int, model_dir: Path, eval_only: bool):
    path = model_dir / f"{config}_sac_seed{seed}.zip"
    if path.exists():
        return SAC.load(str(path), device="cpu")
    if eval_only:
        raise FileNotFoundError(path)
    return train_sac(config, seed, timesteps, model_dir)


def train_sac(config: str, seed: int, timesteps: int, model_dir: Path):
    env = make_env(config, seed)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    model = SAC("MlpPolicy", env, verbose=0, seed=seed, device="cpu")
    model.learn(total_timesteps=timesteps)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"{config}_sac_seed{seed}.zip"
    model.save(str(path))
    env.close()
    return model


def mean_std(values):
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
        "values": [float(v) for v in arr],
    }


def gap_pct(cost, lp):
    if abs(lp) < 1e-12:
        return None
    return 100.0 * (cost - lp) / abs(lp)


def run_config(config, timesteps, out_dir: Path, models: dict | None = None, eval_only=False):
    rows = []
    models = {} if models is None else models
    sample = None
    for seed in SEEDS:
        if (config, seed) not in models:
            print(f"Loading/training SAC {config} seed={seed} steps={timesteps}", flush=True)
            models[(config, seed)] = load_or_train(
                config, seed, timesteps, out_dir / "models", eval_only
            )
        model = models[(config, seed)]
        env = make_env(config, seed)
        for start in SCENARIOS:
            data = realized_episode(env, start, seed)
            plan = solve_pcs_milp(
                data["consumption"],
                data["buy"],
                data["sell"],
                data["production"],
                charge_efficiency=data["charge_efficiency"],
                discharge_efficiency=data["discharge_efficiency"],
                inverter_energy_max=data["inverter_energy_max"],
                export_surplus=env.export_surplus,
            )
            lp = evaluate(
                env, start, seed,
                lambda obs, actions=iter(plan["actions"]): np.array(
                    [next(actions)], dtype=np.float32
                ),
                record=(seed == 0 and start == SCENARIOS[0]),
            )
            idle = evaluate(
                env, start, seed,
                lambda obs: np.array([0.0], dtype=np.float32),
            )
            rng = np.random.default_rng(seed)
            random = evaluate(
                env, start, seed,
                lambda obs, rng=rng: rng.uniform(-10, 10, size=(1,)).astype(np.float32),
            )
            sac = evaluate(
                env, start, seed,
                lambda obs, model=model: model.predict(obs, deterministic=True)[0],
                record=(seed == 0 and start == SCENARIOS[0]),
            )
            if seed == 0 and start == SCENARIOS[0]:
                sample = {"lp": lp["trajectory"], "sac": sac["trajectory"]}
            for policy, result in (
                ("lp", lp), ("idle", idle), ("random", random), ("sac", sac)
            ):
                rows.append({
                    "config": config,
                    "seed": seed,
                    "scenario": start,
                    "policy": policy,
                    "cost": result["cost"],
                    "wear_cost": result["wear_cost"],
                    "solar_self_consumption": result["solar_self_consumption"],
                    "requested_oob": result["requested_oob"],
                    "lp_objective": plan["objective_cost"] if policy == "lp" else None,
                    "gap_pct": gap_pct(result["cost"], lp["cost"]),
                })
            print(
                f"  {config} seed={seed} {start}: "
                f"LP={lp['cost']:.4f} SAC={sac['cost']:.4f} idle={idle['cost']:.4f}",
                flush=True,
            )
        env.close()
    return rows, sample, models


def summarize(rows):
    frame = pd.DataFrame(rows)
    summary = {}
    for config, cfg in frame.groupby("config"):
        summary[config] = {}
        for policy, grp in cfg.groupby("policy"):
            # LP and idle do not depend on the SAC seed; still average all rows.
            per_day = (
                grp.groupby("scenario")[["cost", "wear_cost", "requested_oob", "gap_pct"]]
                .mean()
                .reset_index()
            )
            summary[config][policy] = {
                "mean_cost": float(grp["cost"].mean()),
                "mean_wear_cost": float(grp["wear_cost"].mean()),
                "mean_requested_oob": float(grp["requested_oob"].mean()),
                "mean_gap_pct": float(grp["gap_pct"].mean()),
                "mean_solar_self_consumption": (
                    None
                    if grp["solar_self_consumption"].isna().all()
                    else float(grp["solar_self_consumption"].mean())
                ),
                "per_day": per_day.to_dict(orient="records"),
            }
    return summary


def plot_results(rows, sample, out_dir: Path, config: str):
    frame = pd.DataFrame([r for r in rows if r["config"] == config])
    pivot = (
        frame.groupby(["scenario", "policy"])["cost"].mean().unstack("policy")
    )
    ax = pivot[["lp", "sac", "idle", "random"]].plot(kind="bar", figsize=(9, 4.5))
    ax.set_ylabel("Daily electricity bill")
    ax.set_xlabel("Scenario date")
    ax.set_title(f"Bill by policy — {config}")
    ax.legend(title="Policy")
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(out_dir / f"bill_by_policy_{config}.png", dpi=140)
    plt.close(fig)

    sac = frame[frame.policy == "sac"].groupby("scenario")["gap_pct"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(sac.index.astype(str), sac.values)
    ax.set_ylabel("SAC gap vs LP (%)")
    ax.set_xlabel("Scenario date")
    ax.set_title(f"SAC gap versus perfect-foresight LP — {config}")
    fig.tight_layout()
    fig.savefig(out_dir / f"gap_vs_lp_{config}.png", dpi=140)
    plt.close(fig)

    if sample:
        fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
        steps = np.arange(len(sample["sac"]))
        for key, axis, label in (
            ("storage", axes[0], "Battery energy"),
            ("price", axes[1], "Buy tariff"),
            ("consumption", axes[2], "Consumption"),
            ("production", axes[3], "Production"),
        ):
            axis.plot(steps, [r[key] for r in sample["lp"]], label="LP")
            axis.plot(steps, [r[key] for r in sample["sac"]], label="SAC")
            axis.set_ylabel(label)
            axis.legend()
        axes[-1].set_xlabel("Half-hour step")
        fig.suptitle(f"Sample day {SCENARIOS[0]} seed 0 — {config}")
        fig.tight_layout()
        fig.savefig(out_dir / f"sample_day_{config}.png", dpi=140)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=TRAIN_TIMESTEPS)
    parser.add_argument(
        "--out",
        default="results/integration_2027-01-01",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["default", "realistic_home", "realistic_home_curtailed"],
    )
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    models = {}
    samples = {}
    for config in args.configs:
        rows, sample, models = run_config(
            config, args.timesteps, out_dir, models=models, eval_only=args.eval_only
        )
        all_rows.extend(rows)
        samples[config] = sample
        plot_results(all_rows, sample, out_dir, config)

    # Robustness: default-trained SAC evaluated in realistic_home.
    if "default" in args.configs and "realistic_home" in args.configs:
        for seed in SEEDS:
            model = models[("default", seed)]
            env = make_env("realistic_home", seed)
            for start in SCENARIOS:
                data = realized_episode(env, start, seed)
                plan = solve_pcs_milp(
                    data["consumption"], data["buy"], data["sell"], data["production"],
                    charge_efficiency=data["charge_efficiency"],
                    discharge_efficiency=data["discharge_efficiency"],
                    inverter_energy_max=data["inverter_energy_max"],
                    export_surplus=env.export_surplus,
                )
                lp = evaluate(
                    env, start, seed,
                    lambda obs, actions=iter(plan["actions"]): np.array(
                        [next(actions)], dtype=np.float32
                    ),
                )
                sac = evaluate(
                    env, start, seed,
                    lambda obs, model=model: model.predict(
                        np.asarray(obs[:109], dtype=np.float32),
                        deterministic=True,
                    )[0],
                )
                all_rows.append({
                    "config": "default_on_realistic_home",
                    "seed": seed,
                    "scenario": start,
                    "policy": "sac",
                    "cost": sac["cost"],
                    "wear_cost": sac["wear_cost"],
                    "solar_self_consumption": sac["solar_self_consumption"],
                    "requested_oob": sac["requested_oob"],
                    "lp_objective": None,
                    "gap_pct": gap_pct(sac["cost"], lp["cost"]),
                })
            env.close()

    summary = summarize(all_rows)
    (out_dir / "benchmark.json").write_text(json.dumps({
        "timesteps": args.timesteps,
        "seeds": SEEDS,
        "scenarios": SCENARIOS,
        "summary": summary,
        "rows": all_rows,
    }, indent=2))
    with (out_dir / "benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
