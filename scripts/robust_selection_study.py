"""Selection with whole-unit outages and on the lower confidence bound of coverage.

    PYTHONPATH=src python scripts/robust_selection_study.py needs    # coverage of every design, the slow part
    PYTHONPATH=src python scripts/robust_selection_study.py select   # cheapest designs, then the fresh-draw check

The first version of the comparison applies availability as a long-run share of each unit's output and selects designs that
meet critical demand in at least 99% of 50,000 sampled events of each hazard. Two things are changed here, alone and
together, on the revised cost basis and design space (scripts/uf_sites_study.py):

- Unit outages (montecarlo.evaluate_states). Each RO train and thermal unit is down at onset with probability 1 -
  availability, independently of the others. It returns after 2-30 days ("repair") or not before the event ends
  ("whole_event", an upper bound).
- The rule. "bound" asks that the lower end of the exact (Clopper-Pearson) two-sided 95% interval of the coverage,
  and not the coverage itself, is at least 99% in each hazard. This is the base rule, and whole-event outages
  are the second case.

Every selected design is then evaluated under all three availability models on 200,000 fresh draws per hazard, with
fresh unit states, and its coverage is given with an exact 95% interval. Designs with both MED and MSF units are left
out: they were never the cheapest. Writes results/robust_needs.csv, robust_best.csv and robust_check.csv.
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_pricing as dp  # noqa: E402
from assumption_study import TARGET, draws_for, need_days, option  # noqa: E402
from design_pricing import bound_target, interval  # noqa: E402
from holdout_check import HOLDOUT_SEED  # noqa: E402
from holdout_check import N as N_FRESH  # noqa: E402
from run_studies import N_DRAWS, OUT  # noqa: E402
from uf_area_study import feasible_designs  # noqa: E402
from unit_states import MODES, REPAIR, STATE_SEED  # noqa: E402

from resdesal.architectures import HAZARDS  # noqa: E402
from resdesal.montecarlo import evaluate, evaluate_states, split_units  # noqa: E402

NEEDS_CSV = "robust_needs.csv"
RULES = ("point", "bound")
SHORT = {"none": 0.0, "half": 0.5, "all": 1.0}  # effectiveness of extra UF area in short blooms; 1 in severe blooms
AREAS = tuple(o for o in dp.AREAS if o <= dp.MAX_AREA)
HAZARD_KEYS = ("severe_bloom", "short_bloom", "oil")
FRESH_STATE_SEED = STATE_SEED + 1


def shortfall(design: tuple, hazard: str, x: dict, mode: str, seed: int) -> np.ndarray:
    """Largest cumulative shortfall per draw. The seed gives every design the same stream of unit states."""
    opt = option(*design)
    if mode == "derate":
        return evaluate(opt, HAZARDS[hazard], x).shortfall
    return evaluate_states(split_units(opt), HAZARDS[hazard], x, np.random.default_rng(seed), mode, REPAIR).shortfall


def designs() -> list[tuple]:
    return [d for d in feasible_designs() if not (d[2] and d[3])]


def jobs() -> list[tuple]:
    e = {"severe_bloom": sorted({round(o, 5) for o in AREAS}), "oil": [1.0],
         "short_bloom": sorted({round(1.0 + eta * (o - 1.0), 5) for eta in SHORT.values() for o in AREAS})}
    return [(mode, dc, h, v) for mode in reversed(MODES) for dc in dp.DCS for h in HAZARD_KEYS for v in e[h]]


def _needs(job) -> list[dict]:
    mode, dc, h, e = job
    x = draws_for(dc, N_DRAWS, uf_oversize=e)[h]
    strict = bound_target(N_DRAWS)
    out = []
    for d in designs():
        if e > 1.0 and d[0] == 0:
            continue
        peak = shortfall(d, h, x, mode, STATE_SEED)
        out.append({"mode": mode, "dc_share": dc, "hazard": h, "effective_area": e, "daf_uf_trains": d[0],
                    "subsurface_trains": d[1], "med_units": d[2], "msf_units": d[3],
                    "need_point": repr(need_days(peak, x["fill"])), "need_bound": repr(need_days(peak, x["fill"], strict))})
    return out


def load_needs() -> dict:
    """{(mode, rule): {(dc, hazard, e): {design: days}}}, the inner part as design_pricing.table reads it."""
    out: dict = {(m, r): {} for m in MODES for r in RULES}
    with open(OUT / NEEDS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = tuple(int(r[k]) for k in ("daf_uf_trains", "subsurface_trains", "med_units", "msf_units"))
            for rule in RULES:
                out[r["mode"], rule].setdefault((float(r["dc_share"]), r["hazard"], float(r["effective_area"])), {})[d] = \
                    float(r[f"need_{rule}"])
    return out


def select(need: dict) -> list[dict]:
    out = []
    for (mode, rule), found in need.items():
        for dc in dp.DCS:
            for short, eta in SHORT.items():
                t = dp.table(found, dc, 1.0, eta, AREAS)
                for sub in (0, 1, 2):
                    for (fam, basis), r in dp.cheapest(t, dp.BASE, sub).items():
                        out.append({"mode": mode, "rule": rule, "dc_share": dc, "short_recovery": short,
                                    "subsurface_cap_trains": sub, "family": fam, "basis": basis, **r})
    return out


# --- Fresh draws -----------------------------------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _fresh(dc: float, e: float) -> dict:
    return draws_for(dc, N_FRESH, uf_oversize=e, seed=HOLDOUT_SEED)


def _check(key) -> dict:
    dc, short, o, d, days = key
    row = {"dc_share": dc, "short_recovery": short, "uf_area": o, "daf_uf_trains": d[0], "subsurface_trains": d[1],
           "med_units": d[2], "msf_units": d[3], "storage_days": days}
    area = {"severe_bloom": o, "short_bloom": 1.0 + SHORT[short] * (o - 1.0), "oil": 1.0}
    for mode in MODES:
        lows, highs = [], []
        for h in HAZARD_KEYS:
            x = _fresh(dc, round(area[h], 5))[h]
            met = int(np.sum(shortfall(d, h, x, mode, FRESH_STATE_SEED) <= days * x["fill"]))
            lo, hi = interval(met, N_FRESH)
            row |= {f"{mode}_{h}": met / N_FRESH, f"{mode}_{h}_low": lo, f"{mode}_{h}_high": hi}
            lows.append(lo)
            highs.append(hi)
        row[f"{mode}_verdict"] = "meets 99%" if min(lows) >= TARGET else "below 99%" if min(highs) < TARGET else "within error"
    return row


def design_key(r: dict) -> tuple:
    return (float(r["dc_share"]), r["short_recovery"], float(r["uf_area"]),
            tuple(int(r[k]) for k in ("daf_uf_trains", "subsurface_trains", "med_units", "msf_units")), float(r["storage_days"]))


def main(parts: list[str]) -> None:
    with ProcessPoolExecutor(max_workers=10) as pool:
        if "needs" in parts:
            dp.write(NEEDS_CSV, [r for part in pool.map(_needs, jobs(), chunksize=1) for r in part])
        if "select" in parts:
            rows = select(load_needs())
            dp.write("robust_best.csv", rows)
            keys = sorted({design_key(r) for r in rows})
            dp.write("robust_check.csv", list(pool.map(_check, keys, chunksize=2)))
            print(f"{len(rows)} selections, {len(keys)} different designs checked")


if __name__ == "__main__":
    main(sys.argv[1:] or ["needs", "select"])
