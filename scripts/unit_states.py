"""Unit outage states for the selected 99% designs.

    PYTHONPATH=src python scripts/unit_states.py

The model applies normal availability (0.95 for RO trains, 0.90 for thermal units) as a fixed derate on every
asset. The question is whether random unit outages change the result at the 99% tail, where a design with a few
large thermal units could lose more than its average. Each selected 99% design of results/design_best.csv is
re-evaluated on the holdout draws of scripts/holdout_check.py (200,000 per hazard, seed SEED + 1) in three modes:

- derate: the model (equals results/holdout_check.csv);
- repair: each unit is down at onset with probability 1 - availability and returns after a repair time drawn
  log-uniformly over REPAIR (U1, A);
- whole_event: a unit down at onset stays down until the event ends, an upper bound on the effect.

Writes results/unit_states.csv: coverage per design, hazard and mode.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design_study import TARGET_HAZARDS, option_for  # noqa: E402
from run_studies import OUT, SEED  # noqa: E402

from resdesal.architectures import HAZARDS, Spread  # noqa: E402
from resdesal.montecarlo import evaluate, evaluate_states, sample_inputs, split_units  # noqa: E402

N = 200_000
HOLDOUT_SEED = SEED + 1
STATE_SEED = SEED + 17
REPAIR = Spread(2.0, 7.0, 30.0, "loguniform")  # U1, A. Days to return a unit that is down at onset
MODES = ("derate", "repair", "whole_event")


def designs() -> list[dict]:
    with open(OUT / "design_best.csv", encoding="utf-8") as f:
        best = [r for r in csv.DictReader(f) if r.get("capital_musd") and float(r["target"]) == 0.99]
    out, seen = [], set()
    for r in best:
        k = tuple(int(r[c]) for c in ("daf_uf_trains", "subsurface_trains", "med_units", "msf_units"))
        dc, b = float(r["dc_share"]), float(r["storage_days"])
        if (dc, k, b) not in seen:
            seen.add((dc, k, b))
            out.append({"dc_share": dc, "family": r["family"], "k": k, "storage_days": b})
    return out


def coverage(design: dict, draws: dict) -> list[dict]:
    k1, k2, m, n = design["k"]
    opt = option_for(k1, k2, m, n=n)
    units = split_units(opt)
    rows = []
    for h in TARGET_HAZARDS:
        x = draws[design["dc_share"], h]
        cap = design["storage_days"] * x["fill"]
        row = {"dc_share": design["dc_share"], "family": design["family"],
               "design": f"{k1}/{k2}/{m}/{n}/{design['storage_days']:g}", "hazard": h}
        for mode in MODES:
            if mode == "derate":
                peak = evaluate(opt, HAZARDS[h], x).shortfall
            else:  # the same unit states for every design and mode: common random numbers
                peak = evaluate_states(units, HAZARDS[h], x, np.random.default_rng(STATE_SEED), mode, REPAIR).shortfall
            row[f"cov_{mode}"] = float(np.mean(peak <= cap))
        rows.append(row)
    return rows


# --- Reselection with unit states (run because some selected designs fall below 99% in "repair" mode) -------------

def state_needs(draws: dict, design_keys, mode: str) -> dict[tuple, float]:
    """Storage (days of D_c) each design needs to meet the target in every target hazard, with unit states."""
    from assumption_study import need_days, option

    out = {}
    for d in design_keys:
        units = split_units(option(*d))
        out[d] = max(need_days(evaluate_states(units, HAZARDS[h], draws[h], np.random.default_rng(STATE_SEED), mode,
                                               REPAIR).shortfall, draws[h]["fill"]) for h in TARGET_HAZARDS)
    return out


def _select_chunk(args):
    from assumption_study import draws_for

    dc, chunk, mode = args
    return state_needs(draws_for(dc), chunk, mode)


def reselect(mode: str = "repair") -> list[dict]:
    """Cheapest design per family and basis at 40% and 50% when designs are selected with unit states."""
    from concurrent.futures import ProcessPoolExecutor

    from assumption_study import LABEL, cheapest, design_list
    from run_studies import P

    keys = list(design_list())
    out = []
    for dc in (0.4, 0.5):
        chunks = [keys[i::24] for i in range(24)]
        with ProcessPoolExecutor() as pool:
            need = {k: v for part in pool.map(_select_chunk, [(dc, c, mode) for c in chunks]) for k, v in part.items()}
        for (fam, basis), b in cheapest(need, dc * P.capacity).items():
            out.append({"mode": mode, "dc_share": dc, "family": LABEL[fam], "basis": basis, **b})
    return out


def main() -> None:
    if "select" in sys.argv[1:]:
        rows = reselect()
        with open(OUT / "unit_states_selection.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(f"{r['dc_share']} {r['family']:18s} {r['basis']:15s} {r['capital_musd']:7.1f} {r['lifecycle_musd']:7.1f} "
                  f"{r['daf_uf_trains']}/{r['subsurface_trains']}/{r['med_units']}/{r['msf_units']}/{r['storage_days']:g}")
        return
    ds = designs()
    draws = {(dc, h): sample_inputs(HAZARDS[h], N, HOLDOUT_SEED, dc_share=(dc, dc))
             for dc in sorted({d["dc_share"] for d in ds}) for h in TARGET_HAZARDS}
    rows = [r for d in ds for r in coverage(d, draws)]
    with open(OUT / "unit_states.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['dc_share']} {r['family'][:28]:28s} {r['design']:14s} {r['hazard']:13s} "
              + " ".join(f"{m} {100 * r[f'cov_{m}']:6.2f}" for m in MODES))


if __name__ == "__main__":
    main()
