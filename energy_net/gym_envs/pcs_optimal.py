"""Perfect-foresight battery schedule for one PCSEnv day.

The MILP copies the env rule that automatic service is mandatory: leftover
demand is taken from the battery if it can, and leftover solar is stored if
the battery has room. Charge and discharge use linear efficiencies. Charge
taper and load-dependent inverter losses are ignored, so the plan is exact
for the default ideal battery and approximate for `realistic_home`.
`wear_cost_per_unit` optionally charges linear wear on each unit of cell
energy moved. Replay the actions in PCSEnv to score the bill under the full
physics.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

ACTION_MIN = -10.0
ACTION_MAX = 10.0
SOC_MIN = 0.0
SOC_MAX = 100.0
BIG_M = 200.0
BATTERY_CAPACITY = 100.0


def wear_cost_per_cell_unit(replacement_cost, cycle_life, capacity=BATTERY_CAPACITY):
    """Wear price of moving one cell-energy unit, with dod_exponent=1.

    One full cycle moves 2 * capacity. The price of that cycle is
    replacement_cost / cycle_life.
    """
    if cycle_life <= 0 or capacity <= 0:
        raise ValueError("cycle_life and capacity must be positive")
    return float(replacement_cost) / (float(cycle_life) * 2.0 * float(capacity))


def solve_pcs_milp(
    consumption,
    buy,
    sell,
    production=None,
    charge_efficiency=1.0,
    discharge_efficiency=1.0,
    inverter_energy_max=None,
    export_surplus=True,
    wear_cost_per_unit=0.0,
):
    """Return a min-cost action sequence with perfect foresight."""
    consumption = np.asarray(consumption, dtype=float)
    buy = np.asarray(buy, dtype=float)
    sell = np.asarray(sell, dtype=float)
    production = (
        np.zeros_like(consumption)
        if production is None
        else np.asarray(production, dtype=float)
    )
    net_load = consumption - production
    horizon = len(consumption)
    eta_c = float(charge_efficiency)
    eta_d = float(discharge_efficiency)
    wear_price = float(wear_cost_per_unit)
    if wear_price < 0:
        raise ValueError("wear_cost_per_unit must be nonnegative")
    step_cap = ACTION_MAX if inverter_energy_max is None else min(
        ACTION_MAX, float(inverter_energy_max)
    )

    # ac, ad, served, stored, import, export, z_cover, z_absorb, soc[0..T]
    names = ("ac", "ad", "served", "stored", "imp", "exp", "z_cover", "z_absorb")
    n_block = len(names)
    n = n_block * horizon + (horizon + 1)
    index = {name: i * horizon for i, name in enumerate(names)}
    i_s = n_block * horizon

    c = np.zeros(n)
    for t in range(horizon):
        c[index["imp"] + t] = buy[t]
        c[index["exp"] + t] = -sell[t]
        # Cell energy moved: eta_c * charge and discharge / eta_d.
        c[index["ac"] + t] = wear_price * eta_c
        c[index["ad"] + t] = wear_price / eta_d
        c[index["served"] + t] = wear_price / eta_d
        c[index["stored"] + t] = wear_price * eta_c

    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    ub[index["ac"]:index["ac"] + horizon] = step_cap
    ub[index["ad"]:index["ad"] + horizon] = step_cap
    ub[index["z_cover"]:index["z_cover"] + horizon] = 1.0
    ub[index["z_absorb"]:index["z_absorb"] + horizon] = 1.0
    lb[i_s:i_s + horizon + 1] = SOC_MIN
    ub[i_s:i_s + horizon + 1] = SOC_MAX
    lb[i_s] = 0.0
    ub[i_s] = 0.0

    integrality = np.zeros(n)
    integrality[index["z_cover"]:index["z_cover"] + horizon] = 1
    integrality[index["z_absorb"]:index["z_absorb"] + horizon] = 1

    rows, lows, highs = [], [], []

    def add(row, lo, hi):
        rows.append(row)
        lows.append(lo)
        highs.append(hi)

    for t in range(horizon):
        load = float(net_load[t])
        deficit = max(load, 0.0)
        surplus = max(-load, 0.0)
        ac, ad = index["ac"] + t, index["ad"] + t
        served, stored = index["served"] + t, index["stored"] + t
        imp, exp = index["imp"] + t, index["exp"] + t
        zc, za = index["z_cover"] + t, index["z_absorb"] + t
        s, s_next = i_s + t, i_s + t + 1

        # s_mid = s + eta_c*ac - ad/eta_d, then s_next = s_mid - served/eta_d + eta_c*stored
        row = np.zeros(n)
        row[s_next] = 1.0
        row[s] = -1.0
        row[ac] = -eta_c
        row[ad] = 1.0 / eta_d
        row[served] = 1.0 / eta_d
        row[stored] = -eta_c
        add(row, 0.0, 0.0)

        row = np.zeros(n)
        row[s] = 1.0
        row[ac] = eta_c
        row[ad] = -1.0 / eta_d
        add(row, SOC_MIN, SOC_MAX)

        # Mandatory discharge of a deficit, up to what the battery can deliver.
        add_bound = np.zeros(n)
        add_bound[served] = 1.0
        add(add_bound, -np.inf, deficit)
        row = np.zeros(n)
        row[served] = 1.0
        row[zc] = -BIG_M
        add(row, deficit - BIG_M, np.inf)  # z=1 => served >= deficit
        row = np.zeros(n)
        row[served] = 1.0
        row[s] = -eta_d
        row[ac] = -eta_d * eta_c
        row[ad] = 1.0
        row[zc] = BIG_M
        add(row, 0.0, np.inf)  # z=0 => served >= eta_d * s_mid
        row = np.zeros(n)
        row[s] = eta_d
        row[ac] = eta_d * eta_c
        row[ad] = -1.0
        row[zc] = -BIG_M
        add(row, deficit - BIG_M, np.inf)  # z=1 => deliverable >= deficit
        row = np.zeros(n)
        row[s] = eta_d
        row[ac] = eta_d * eta_c
        row[ad] = -1.0
        row[zc] = -BIG_M
        add(row, -np.inf, deficit)  # z=0 => deliverable <= deficit
        row = np.zeros(n)
        row[served] = 1.0
        row[s] = -eta_d
        row[ac] = -eta_d * eta_c
        row[ad] = 1.0
        add(row, -np.inf, 0.0)

        # Mandatory storage of surplus, up to remaining capacity.
        row = np.zeros(n)
        row[stored] = 1.0
        add(row, -np.inf, surplus)
        row = np.zeros(n)
        row[stored] = 1.0
        row[za] = -BIG_M
        add(row, surplus - BIG_M, np.inf)
        row = np.zeros(n)
        row[stored] = 1.0
        row[s] = 1.0 / eta_c
        row[ac] = 1.0
        row[ad] = -1.0 / (eta_c * eta_d)
        row[za] = BIG_M
        add(row, SOC_MAX / eta_c, np.inf)  # z=0 => stored >= room
        row = np.zeros(n)
        row[s] = 1.0
        row[ac] = eta_c
        row[ad] = -1.0 / eta_d
        row[za] = -BIG_M
        add(row, -np.inf, SOC_MAX - surplus * eta_c)  # z=1 => room >= surplus
        row = np.zeros(n)
        row[s] = 1.0
        row[ac] = eta_c
        row[ad] = -1.0 / eta_d
        row[za] = BIG_M
        add(row, SOC_MAX - surplus * eta_c, np.inf)
        row = np.zeros(n)
        row[stored] = eta_c
        row[s] = 1.0
        row[ac] = eta_c
        row[ad] = -1.0 / eta_d
        add(row, -np.inf, SOC_MAX)

        # Grid settlement. With export, leftover surplus is sold.
        # Without export, unused surplus is curtailed and does not earn.
        row = np.zeros(n)
        row[imp] = 1.0
        row[exp] = -1.0
        row[ac] = -1.0
        row[ad] = 1.0
        row[served] = 1.0
        if export_surplus:
            row[stored] = -1.0
            add(row, load, load)
        else:
            add(row, deficit, deficit)

        if deficit == 0.0:
            row = np.zeros(n)
            row[served] = 1.0
            add(row, 0.0, 0.0)
            row = np.zeros(n)
            row[zc] = 1.0
            add(row, 1.0, 1.0)
        if surplus == 0.0:
            row = np.zeros(n)
            row[stored] = 1.0
            add(row, 0.0, 0.0)
            row = np.zeros(n)
            row[za] = 1.0
            add(row, 1.0, 1.0)

    result = milp(
        c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.vstack(rows), lows, highs),
        options={"time_limit": 30},
    )
    if not result.success:
        raise RuntimeError(f"MILP failed: {result.message}")

    actions = result.x[index["ac"]:index["ac"] + horizon] - result.x[
        index["ad"]:index["ad"] + horizon
    ]
    return {
        "actions": np.asarray(actions, dtype=float),
        "objective_cost": float(result.fun),
        "net_load": net_load,
    }
