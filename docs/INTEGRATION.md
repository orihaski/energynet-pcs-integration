# PCS integration: consumption, storage, and production

This branch merges `storage` (PR #4) and `production` (PR #5, including `be71e9d`) into `main`, then wires the three home components into one `PCSEnv` training and evaluation path.

Default `PCSEnv()` is unchanged: new options stay off, the observation stays 109 channels, and unused solar surplus is still curtailed.

## What changed and why

### `energy_net/gym_envs/pcs_env.py`

- Accepts consumption options (`consumption_capacity`, `noise_std`, `noise_seed`, `constant_consumption`, `max_strategic_consumption`, `strategic_daily_demand`), storage options (`battery_parameters`, `inverter_power_max`), `production_units`, and `export_surplus`.
- `reset(seed)` passes the seed into consumption noise and rewinds that generator, so a seeded episode is reproducible.
- `previous_load` is clipped to `consumption_capacity`, matching realized demand. Clipped energy is counted in `info["consumption_clipped_units"]`.
- Each step still passes the naive interval timestamp to production units. That timestamp matches the consumption and tariff clocks.
- When production is on, the observation adds previous production and previous net load (111 channels). `info` then also reports `production_units` and `net_load_units`.
- Surplus beyond battery capacity was previously curtailed. `export_surplus=False` keeps that settlement. `export_surplus=True` sells the leftover at the existing sell tariff.
- `include_wear_in_reward=True` keeps the previous reward, which subtracts battery wear. Setting it to False leaves wear in `info` and scores the reward on the electricity bill only. Default `PCSEnv()` is unchanged.

### `energy_net/grid_entities/consumption/consumption_unit.py`

- `reset()` rewinds the noise RNG.
- Baseline demand above capacity is counted instead of clipped silently.

### `energy_net/gym_envs/evaluate_alternating.py`

- Evaluation `PCSEnv` now receives the same `pcs_env_kwargs` as training. Previously evaluation silently used the ideal battery.

### `energy_net/gym_envs/pcs_presets.py`

- `realistic_home_kwargs(seed)` turns on illustrative noise (`noise_std=0.2`), the PR #4 battery example, rooftop solar, and surplus export.
- Battery values are the storage PR example, not a data sheet: efficiencies 0.95/0.95, `cycle_life=4000`, `replacement_cost=20000`, taper from 80% SoC, inverter limit 20, idle/load losses 0.008/0.02.

### `energy_net/gym_envs/pcs_optimal.py`

- Perfect-foresight MILP for one 48-step day.
- Linear charge/discharge efficiencies; mandatory automatic service.
- Wear, charge taper, and load-dependent inverter losses are ignored. Replay the actions in `PCSEnv` to score the bill under the full physics.
- On the default env the replay matches the MILP objective to about `1e-8`.

### Tests and benchmark

- `tests/unittests/test_pcs_integration.py` checks default behavior, seeded noise, capacity clipping, production observations, surplus curtailment vs export, the default MILP, and one `realistic_home` day.
- `tests/unittests/test_pcs_pomdp_rewards.py` checks that wear can be recorded without being subtracted from the reward.
- `scripts/run_integration_benchmark.py` trains SAC and compares LP, idle, random, and SAC.
- `scripts/run_long_training.py` repeats that comparison after longer `realistic_home` training.

Merged teammate code was otherwise left as submitted. The production timezone fix in `be71e9d` is included.

## How to run

```bash
pip install -e ".[rl]" pytest
pytest tests -q

python - <<'PY'
from energy_net.gym_envs.pcs_env import PCSEnv
from energy_net.gym_envs.pcs_presets import realistic_home_kwargs
env = PCSEnv(**realistic_home_kwargs(seed=0))
obs, _ = env.reset(start_date="2025-07-10", seed=0)
print(obs.shape)
PY

python scripts/run_integration_benchmark.py --timesteps 40000 --out results/integration_2027-01-01
```

Protocol: 48 half-hour steps; scenarios 2025-07-10, 2025-08-15, 2025-09-20, 2025-10-25, 2025-11-15; seeds 0-4; SAC 40,000 steps per seed. PPO was not used: the PCS trainer in this repo is SAC. Cost is the electricity bill (`-step_money`). Wear is reported separately. Gap % is `(policy - LP) / |LP|` and is large when the LP bill is near zero or negative.

The default-trained agent cannot consume the 111-channel `realistic_home` observation. The robustness check feeds it the first 109 channels only.

## Results

Saved under `results/integration_2027-01-01/`.

### Default env

This reproduces the 29.12 baseline on `9716508`.

| Policy | Mean bill | Gap vs LP | Wear | Solar self-consumption | Requested out-of-bound actions / 48 |
|---|---:|---:|---:|---:|---:|
| LP | 4.7944 | 0.0% | 0 | n/a | 0.00 |
| SAC | 6.2420 | 52.10% | 0 | n/a | 16.24 |
| Idle | 12.1905 | 220.14% | 0 | n/a | 0.00 |
| Random | 13.4673 | 269.77% | 0 | n/a | 13.28 |

| Scenario | LP | SAC | Idle | Random | SAC gap |
|---|---:|---:|---:|---:|---:|
| 2025-07-10 | 8.6222 | 9.3396 | 15.9180 | 16.2943 | 8.32% |
| 2025-08-15 | 17.8308 | 18.7371 | 24.1343 | 24.2988 | 5.08% |
| 2025-09-20 | 3.0508 | 4.2834 | 10.5882 | 11.8135 | 40.40% |
| 2025-10-25 | -1.4542 | 0.7885 | 6.3465 | 8.3685 | 154.22% |
| 2025-11-15 | -4.0776 | -1.9389 | 3.9653 | 6.5612 | 52.45% |

Random is close to the earlier 13.4180 figure; the generator protocol here is `default_rng(seed)` per scenario.

### `realistic_home` with surplus export

| Policy | Mean bill | Gap vs LP | Wear | Solar self-consumption | Requested out-of-bound actions / 48 |
|---|---:|---:|---:|---:|---:|
| LP replay | 3.7688 | 0.0% | 8.9125 | 0.110 | 0.56 |
| SAC | 7.4332 | 333.21% | 0.0674 | 0.974 | 48.00 |
| Idle | 7.5604 | 382.36% | 0.0587 | 0.999 | 0.00 |
| Random | 11.5305 | 712.20% | 5.8752 | 0.264 | 11.64 |

| Scenario | LP | SAC | Idle | Random | SAC gap |
|---|---:|---:|---:|---:|---:|
| 2025-07-10 | 5.1188 | 8.3436 | 8.5773 | 12.2793 | 167.40% |
| 2025-08-15 | 14.3729 | 16.3682 | 16.3682 | 19.4927 | 14.86% |
| 2025-09-20 | 2.8269 | 6.4176 | 6.6534 | 10.8441 | 759.32% |
| 2025-10-25 | -0.6090 | 3.9228 | 3.9458 | 8.2770 | 533.07% |
| 2025-11-15 | -2.8655 | 2.1139 | 2.2572 | 6.7596 | 191.43% |

After 40k steps the `realistic_home` SAC policy mostly requests discharge from an empty battery. The battery clips those requests, so the bill stays close to idle. That is a short-training result, not a converged controller.

### `realistic_home` with surplus curtailed

| Policy | Mean bill | Gap vs LP | Wear | Solar self-consumption | Requested out-of-bound actions / 48 |
|---|---:|---:|---:|---:|---:|
| LP replay | 3.7793 | 0.0% | 8.9128 | 0.110 | 0.56 |
| SAC | 7.4371 | 324.46% | 0.0674 | 0.975 | 48.00 |
| Idle | 7.5622 | 370.82% | 0.0587 | 1.000 | 0.00 |
| Random | 11.5334 | 692.91% | 5.8752 | 0.264 | 11.64 |

Export lowers the LP bill only slightly on these five days (3.7688 vs 3.7793), because idle and short-trained SAC rarely fill the battery.

### Default agent evaluated in `realistic_home`

Mean electricity bill 4.8396, gap vs LP 111.34%, wear 8.2632, solar self-consumption 0.142, requested out-of-bound actions 15.20 / 48. The default agent still uses the battery, but it pays a large wear cost and does not see production.

Solar self-consumption here is `(production - grid export) / production`. Export can include battery discharge, so the LP figure is not pure on-site solar use.

## Longer SAC training on `realistic_home`

Same protocol as above: five days, 48 half-hour steps, LP replay / idle / random / SAC. 40k, 100k, and 200k use seeds 0-4. 500k uses seeds 0-1 only, because each 500k seed took several hours on this machine. The learning-curve plots use seeds 0-1 so every point is comparable.

| Training steps | Seeds | SAC mean bill | Gap vs LP | SAC wear | Out-of-bound actions / 48 | SAC bill + wear |
|---|---:|---:|---:|---:|---:|---:|
| 40k | 0-4 | 7.4332 | 333.21% | 0.0674 | 48.00 | 7.5006 |
| 100k | 0-4 | 7.4332 | 333.21% | 0.0674 | 48.00 | 7.5006 |
| 200k | 0-4 | 7.4332 | 333.21% | 0.0674 | 48.00 | 7.5006 |
| 500k | 0-1 | 7.7079 | 176.32% | 0.0321 | 47.90 | 7.7400 |

On seeds 0-4 the LP bill is 3.7688 and idle is 7.5604. On seeds 0-1 the LP bill is 4.0920 and idle is 7.7415. At every step count the wear-penalized SAC bill matches the 40k result: the policy still requests discharge on every step, the empty battery clips those requests, and the bill stays next to idle.

![Mean bill versus training steps](../results/integration_2027-01-01/long_training/learning_curve_bill.png)

![SAC gap versus LP](../results/integration_2027-01-01/long_training/learning_curve_gap.png)

### Why more steps did not help

The training reward subtracts wear. With the illustrative pack, `replacement_cost / cycle_life = 20000 / 4000 = 5` per full cycle. LP replay lowers the mean bill from 7.56 to 3.77, but it pays 8.91 in wear, so bill + wear is 12.68. Idle pays 7.56 + 0.06 = 7.62. The reward therefore prefers idle over the bill-optimal LP plan. Longer training converges to that preference. Observation size and the action range are not the cause: the same SAC setup learns the default environment, and a bill-only reward on the same `realistic_home` observations does use the battery.

### Follow-up: leave wear out of the reward

`include_wear_in_reward=False` keeps the same physics and still records wear. After 100k steps, seeds 0-4:

| Policy | Mean bill | Gap vs LP | Wear | Out-of-bound actions / 48 | Bill + wear |
|---|---:|---:|---:|---:|---:|
| LP replay | 3.7688 | 0.0% | 8.9125 | 0.56 | 12.6813 |
| SAC, bill-only reward | 4.4863 | 95.76% | 6.6151 | 18.84 | 11.1014 |
| SAC, wear in reward, 200k | 7.4332 | 333.21% | 0.0674 | 48.00 | 7.5006 |
| Idle | 7.5604 | 382.36% | 0.0587 | 0.00 | 7.6191 |

The bill-only agent closes most of the gap to LP. It still pays wear, so its bill + wear (11.10) remains worse than idle (7.62). That is consistent with the reward diagnosis: once wear is charged, idle is the better training objective under these battery prices. Default `PCSEnv()` still subtracts wear.

## Known limitations and next steps

- Battery numbers are illustrative. Replace them with a real pack and inverter.
- Solar is synthetic. Calibrate capacity, clouds, and location on measured production.
- Wear resets every episode, so one-day fade is negligible while the wear cost is not.
- The MILP ignores wear, taper, and inverter losses. Use the replay bill, not the MILP objective, on `realistic_home`.
- 40k to 500k SAC steps with wear in the reward stay near idle on `realistic_home`. The illustrative wear price is larger than the bill savings from cycling.
- Strategic consumption is configurable, but the default PCS action still controls only the battery.
- `PCSEnv` passes naive timestamps. The merged production fix also accepts timezone-aware datetimes.

## סיכום קצר להצגה

- מוזגו ענפי האגירה והייצור, וחוברו צריכה, סוללה וסולארי בתוך `PCSEnv`.
- התנהגות ברירת המחדל לא השתנתה: 109 ערוצי תצפית, בלי רעש, בלי סולארי, ועודף ייצור עדיין נחתך אלא אם מדליקים `export_surplus`.
- נוספה תצורת `realistic_home` עם רעש, סוללה לא אידיאלית, סולארי וייצוא עודף. ערכי הסוללה הם דוגמה להמחשה בלבד.
- בסביבת ברירת המחדל שוחזר הבסיס: LP 4.7944, SAC 6.2420, פער 52.1%.
- ב-`realistic_home` חשבון החשמל של LP הוא 3.77, של idle 7.56, ושל SAC אחרי 40 אלף צעדים 7.43 — כמעט כמו idle.
- אימון ארוך יותר לא סגר את הפער: ב-100 אלף וב-200 אלף צעדים החשבון נשאר 7.43, וב-500 אלף על זרעים 0-1 החשבון 7.71 מול idle 7.74. הסוכן עדיין מבקש פריקה מול סוללה ריקה.
- הסיבה היא מחיר הבלאי בפרס: סוללה לדוגמה עולה 20,000 ו-4,000 מחזורים, כלומר 5 למחזור מלא. תוכנית ה-LP מורידה את החשבון, אבל בלאי של 8.91 הופך את bill+wear ל-12.68, גרוע מ-idle 7.62.
- כשהבלאי לא נכלל בפרס, SAC אחרי 100 אלף צעדים הגיע לחשבון 4.49 ופער 95.8% מול LP. הוא עדיין משלם בלאי 6.62, ולכן bill+wear נשאר גרוע מ-idle. ברירת המחדל של `PCSEnv` לא השתנתה.
- ייצוא עודף מול חיתוך משנה את חשבון ה-LP רק במעט בימים שנבדקו.
- סוכן שאומן על סביבת ברירת המחדל והוערך ב-`realistic_home` קיבל חשבון 4.84, אבל שילם עלות בלאי גבוהה ולא ראה ייצור.
- הצעדים הבאים: ערכי סוללה אמיתיים, כיול סולארי על מדידות, והחלטה האם מדד האימון הוא החשבון או החשבון ועוד בלאי.
