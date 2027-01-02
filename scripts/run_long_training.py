#!/usr/bin/env python3
"""Longer SAC training on realistic_home, with the same eval protocol."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

# One thread per process. Four parallel SAC jobs otherwise stall in OpenMP barriers.
torch.set_num_threads(1)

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


def make_env(seed: int, include_wear_in_reward: bool = True) -> PCSEnv:
    kwargs = realistic_home_kwargs(seed=seed)
    kwargs["include_wear_in_reward"] = include_wear_in_reward
    return PCSEnv(**kwargs)


class ProgressCallback(BaseCallback):
    def __init__(self, every: int = 10000):
        super().__init__()
        self.every = every

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every == 0:
            print(f"timesteps {self.num_timesteps}", flush=True)
        return True


def train_one(seed: int, timesteps: int, model_path: Path, include_wear_in_reward: bool = True) -> None:
    if model_path.exists():
        print(f"skip existing {model_path}", flush=True)
        return
    env = make_env(seed, include_wear_in_reward=include_wear_in_reward)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    model = SAC("MlpPolicy", env, verbose=0, seed=seed, device="cpu")
    model.learn(total_timesteps=timesteps, callback=ProgressCallback())
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    env.close()
    print(f"saved {model_path}", flush=True)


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
        "inverter_energy_max": float(battery.inverter_power_max * env.dt_hours),
    }


def evaluate(env, start, seed, action_fn):
    obs, _ = env.reset(start_date=start, seed=seed)
    money = wear = 0.0
    requested_oob = 0
    for _ in range(env.max_steps):
        storage_before = float(env.pcs.get_total_storage())
        action = np.asarray(action_fn(obs), dtype=np.float32).reshape(-1)
        requested = float(action[0])
        projected = storage_before + requested
        if projected < -1e-8 or projected > 100.0 + 1e-8:
            requested_oob += 1
        obs, _, terminated, _, info = env.step(action)
        money += float(info["step_money"])
        wear += float(info.get("wear_cost", 0.0))
        if terminated:
            break
    return {"cost": -money, "wear_cost": wear, "requested_oob": requested_oob}


def gap_pct(cost, lp):
    if abs(lp) < 1e-12:
        return None
    return 100.0 * (cost - lp) / abs(lp)


def model_name(seed: int, timesteps: int, bill_only: bool) -> str:
    prefix = "sac_bill" if bill_only else "sac"
    return f"{prefix}_seed{seed}_{timesteps}.zip"


def evaluate_run(timesteps: int, seeds: list[int], model_dir: Path, bill_only: bool = False) -> list[dict]:
    rows = []
    for seed in seeds:
        model = SAC.load(str(model_dir / model_name(seed, timesteps, bill_only)), device="cpu")
        env = make_env(seed)
        for start in SCENARIOS:
            data = realized_episode(env, start, seed)
            plan = solve_pcs_milp(
                data["consumption"], data["buy"], data["sell"], data["production"],
                charge_efficiency=data["charge_efficiency"],
                discharge_efficiency=data["discharge_efficiency"],
                inverter_energy_max=data["inverter_energy_max"],
                export_surplus=True,
            )
            lp = evaluate(
                env, start, seed,
                lambda obs, actions=iter(plan["actions"]): np.array([next(actions)], dtype=np.float32),
            )
            idle = evaluate(env, start, seed, lambda obs: np.array([0.0], dtype=np.float32))
            rng = np.random.default_rng(seed)
            random = evaluate(
                env, start, seed,
                lambda obs, rng=rng: rng.uniform(-10, 10, size=(1,)).astype(np.float32),
            )
            sac = evaluate(
                env, start, seed,
                lambda obs, model=model: model.predict(obs, deterministic=True)[0],
            )
            for policy, result in (("lp", lp), ("idle", idle), ("random", random), ("sac", sac)):
                rows.append({
                    "timesteps": timesteps,
                    "seed": seed,
                    "scenario": start,
                    "policy": policy,
                    "bill_only_reward": bill_only,
                    "cost": result["cost"],
                    "wear_cost": result["wear_cost"],
                    "requested_oob": result["requested_oob"],
                    "gap_pct": gap_pct(result["cost"], lp["cost"]),
                    "bill_plus_wear": result["cost"] + result["wear_cost"],
                })
            print(
                f"  {timesteps} seed={seed} {start}: LP={lp['cost']:.4f} "
                f"SAC={sac['cost']:.4f} idle={idle['cost']:.4f}",
                flush=True,
            )
        env.close()
    return rows


def summarize(rows):
    summary = {}
    for timesteps in sorted({r["timesteps"] for r in rows}):
        summary[str(timesteps)] = {}
        subset = [r for r in rows if r["timesteps"] == timesteps]
        for policy in ("lp", "sac", "idle", "random"):
            grp = [r for r in subset if r["policy"] == policy]
            summary[str(timesteps)][policy] = {
                "mean_cost": float(np.mean([r["cost"] for r in grp])),
                "mean_wear_cost": float(np.mean([r["wear_cost"] for r in grp])),
                "mean_bill_plus_wear": float(np.mean([r["bill_plus_wear"] for r in grp])),
                "mean_gap_pct": float(np.mean([r["gap_pct"] for r in grp])),
                "mean_requested_oob": float(np.mean([r["requested_oob"] for r in grp])),
                "n": len(grp),
                "seeds": sorted({r["seed"] for r in grp}),
            }
    return summary


def plot_curve(summary, out_dir: Path):
    steps = sorted(int(k) for k in summary)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for policy, marker in (("lp", "o"), ("sac", "s"), ("idle", "^"), ("random", "x")):
        ax.plot(
            steps,
            [summary[str(s)][policy]["mean_cost"] for s in steps],
            marker=marker,
            label=policy.upper() if policy != "sac" else "SAC",
        )
    ax.set_xlabel("SAC training steps")
    ax.set_ylabel("Mean daily electricity bill")
    ax.set_title("realistic_home learning curve: mean bill vs training steps")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curve_bill.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, [summary[str(s)]["sac"]["mean_gap_pct"] for s in steps], marker="s")
    ax.set_xlabel("SAC training steps")
    ax.set_ylabel("SAC gap vs LP (%)")
    ax.set_title("realistic_home SAC gap versus LP by training steps")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curve_gap.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--eval-timesteps", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--out", default="results/integration_2027-01-01/long_training")
    parser.add_argument("--bill-only-reward", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.timesteps is not None and args.seed is not None:
        train_one(
            args.seed,
            args.timesteps,
            model_dir / model_name(args.seed, args.timesteps, args.bill_only_reward),
            include_wear_in_reward=not args.bill_only_reward,
        )
        return

    rows = []
    for timesteps in args.eval_timesteps:
        rows.extend(evaluate_run(timesteps, args.seeds, model_dir, bill_only=args.bill_only_reward))
    summary = summarize(rows)
    (out_dir / "benchmark.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    with (out_dir / "benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    plot_curve(summary, out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
