"""Regret of each feasible design over the joint draws of the economic study.

    PYTHONPATH=src python scripts/regret_study.py

Every design that meets the 99% target (results/design_enumeration.csv) is priced in each of the 10,000 triangular
joint draws of scripts/economic_study.py, with the same random numbers. In each draw, the regret of a design is its
cost minus that of the cheapest feasible design in that draw, on capital and on lifecycle cost (USD million, 2023 US$).
The least mean regret is the least expected cost. Three choices are reported for each level of critical demand:

1. the design with the least expected lifecycle cost,
2. the design with the least largest lifecycle regret (minimax regret), and
3. the design with the least expected lifecycle cost among those that cost no more to build, at base costs, than the
   cheapest design without thermal units (a capital-constrained choice).

Writes results/regret_designs.csv (the best designs of each family and each rule) and results/regret_summary.csv.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cost_sensitivity import BASE, LABEL, design_costs, feasible  # noqa: E402
from design_study import family  # noqa: E402
from economic_study import MC_SEED, N_DRAWS, SHARES, draw_inputs, write  # noqa: E402

BASES = ("capital", "lifecycle")
CHUNK = 100


def regret_stats(costs: np.ndarray) -> dict:
    """Sums and largest regret over a block of draws. ``costs`` has one row per draw and one column per design."""
    low = costs.min(axis=1, keepdims=True)
    regret = costs - low
    return {"n": costs.shape[0], "sum_cost": costs.sum(axis=0), "sum_regret": regret.sum(axis=0),
            "max_regret": regret.max(axis=0), "n_best": np.bincount(costs.argmin(axis=1), minlength=costs.shape[1])}


def merge(a: dict, b: dict) -> dict:
    """Statistics of two blocks of draws taken together."""
    return {"n": a["n"] + b["n"], "sum_cost": a["sum_cost"] + b["sum_cost"],
            "sum_regret": a["sum_regret"] + b["sum_regret"], "max_regret": np.maximum(a["max_regret"], b["max_regret"]),
            "n_best": a["n_best"] + b["n_best"]}


_ROWS: list[dict] = []


def _init(rows: list[dict]) -> None:
    global _ROWS
    _ROWS = rows


def _chunk(draws: list[dict]) -> dict[str, dict]:
    cost = np.array([[design_costs(r, p) for r in _ROWS] for p in draws])   # draws x designs x (capital, lifecycle)
    return {basis: regret_stats(cost[:, :, i]) for i, basis in enumerate(BASES)}


def _describe(r: dict) -> dict:
    cap, life = design_costs(r, BASE)
    return {"family": LABEL[family(int(r["med_units"]), int(r["msf_units"]))],
            "design": f"{r['daf_uf_trains']}/{r['subsurface_trains']}/{r['med_units']}/{r['msf_units']}/"
                      f"{float(r['storage_days']):g}", "steam": r["steam"], "base_capital_musd": cap,
            "base_lifecycle_musd": life}


def study(rows: list[dict], draws: list[dict]) -> dict[str, dict]:
    chunks = [draws[i:i + CHUNK] for i in range(0, len(draws), CHUNK)]
    with ProcessPoolExecutor(initializer=_init, initargs=(rows,)) as pool:
        parts = list(pool.map(_chunk, chunks))
    out = parts[0]
    for part in parts[1:]:
        out = {b: merge(out[b], part[b]) for b in BASES}
    return out


def main(n: int = N_DRAWS) -> None:
    draws = draw_inputs(n, MC_SEED)
    designs, summary = [], []
    for dc in SHARES:
        rows = [r for r in feasible() if r["dc_share"] == dc]
        stats = study(rows, draws)
        desc = [_describe(r) for r in rows]
        table = []
        for j, d in enumerate(desc):
            row = {"dc_share": dc, **d}
            for b in BASES:
                s = stats[b]
                row[f"mean_{b}_musd"] = s["sum_cost"][j] / s["n"]
                row[f"mean_{b}_regret_musd"] = s["sum_regret"][j] / s["n"]
                row[f"max_{b}_regret_musd"] = s["max_regret"][j]
                row[f"share_cheapest_{b}"] = s["n_best"][j] / s["n"]
            table.append(row)
        budget = min(t["base_capital_musd"] for t in table if t["family"] == "No thermal")
        rules = {
            "Least expected lifecycle cost": min(table, key=lambda t: t["mean_lifecycle_musd"]),
            "Least largest lifecycle regret": min(table, key=lambda t: t["max_lifecycle_regret_musd"]),
            "Least expected lifecycle cost, capital at most that of the cheapest design without thermal units":
                min((t for t in table if t["base_capital_musd"] <= budget + 1e-9),
                    key=lambda t: t["mean_lifecycle_musd"]),
        }
        for fam in LABEL.values():
            fam_rows = [t for t in table if t["family"] == fam]
            if fam_rows:
                rules[f"Least expected lifecycle cost, {fam}"] = min(fam_rows, key=lambda t: t["mean_lifecycle_musd"])
                rules[f"Least base capital, {fam}"] = min(fam_rows, key=lambda t: t["base_capital_musd"])
                rules[f"Least base lifecycle cost, {fam}"] = min(fam_rows, key=lambda t: t["base_lifecycle_musd"])
        for rule, t in rules.items():
            summary.append({"rule": rule, **t})
        keep = {id(t) for t in rules.values()} | {id(t) for t in sorted(table, key=lambda t: t["mean_lifecycle_musd"])[:25]}
        designs += [t for t in table if id(t) in keep]
        print(f"{dc}: " + "; ".join(f"{k[:40]}: {v['family']} {v['design']} {v['steam']} "
                                    f"cap {v['base_capital_musd']:.0f} E[life] {v['mean_lifecycle_musd']:.0f} "
                                    f"max regret {v['max_lifecycle_regret_musd']:.0f}" for k, v in list(rules.items())[:3]))
    write("regret_designs.csv", designs)
    write("regret_summary.csv", summary)


if __name__ == "__main__":
    main()
