"""Event variability and lack of knowledge apart (Section 3.4 and Section S29).

    PYTHONPATH=src python scripts/knowledge_study.py

Outer level, not known and the same in every event: output of DAF + UF in short and in severe blooms, output of the thermal
units in blooms, and the share of the short-bloom loss that extra UF area recovers. Inner level, different in every event:
outage length, recovery, restart fraction, derated period and tank fill (50,000 events per hazard). N_SETS Latin
hypercube sets span the ranges of Table 3. They are a scan of assumed ranges, so counts of sets are not probabilities.

- results/knowledge_sets.csv: cheapest designs in each set.
- results/knowledge_fixed.csv: candidate designs held fixed over all sets: sets in which they meet the target, their coverage and
  their extra cost over the cheapest design of the set.
- results/knowledge_bands.csv: the same counts per band of DAF + UF output in short blooms.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_pricing as dp  # noqa: E402
import round2_model as rm  # noqa: E402

N_SETS = 400
RANGES = {"daf_uf_short": (0.10, 0.80), "daf_uf_severe": (0.50, 1.00), "thermal": (0.80, 1.00), "uf_effect": (0.0, 1.0)}
BANDS = ((0.10, 0.20), (0.20, 0.30), (0.30, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.80))
FAMILIES = dp.FAMILIES[:2]


def sets(n: int = N_SETS, seed: int = 20261224) -> np.ndarray:
    u = qmc.LatinHypercube(len(RANGES), rng=np.random.default_rng(seed)).random(n)
    low, high = np.array(list(RANGES.values())).T
    return low + u * (high - low)


def fixed_response(x: dict, ro: float, thermal: float) -> dict:
    n = x["duration"].size
    return {**x, "daf_uf": np.full(n, min(1.0, ro)), "med_process": np.full(n, thermal), "msf_process": np.full(n, thermal)}


def needs(D: np.ndarray, dc: float, tables: dict, s: np.ndarray, oil: np.ndarray) -> dict:
    """Storage needs of all designs and UF areas under one set of responses."""
    short, severe, thermal, eta = s
    cols = []
    for o in rm.AREAS:
        keep = np.ones(len(D), bool) if o == 1.0 else D[:, 0] > 0
        want = np.maximum.reduce([oil, tables["severe_bloom"](severe * o, thermal), tables["short_bloom"](short * (1 + eta * (o - 1)), thermal)])
        cols.append(np.column_stack([np.full(keep.sum(), o), D[keep], want[keep]]))
    t = dict(zip(("o", "k1", "k2", "m", "n", "k3", "need"), np.concatenate(cols).T))
    t["dc"], t["med_unit"] = dc, rm.P.med_unit_capacity
    return t


def coverage(d: dict, x: dict, s: np.ndarray) -> float:
    """Lowest coverage of a fixed design over the two blooms and the oil closure under one set of responses."""
    short, severe, thermal, eta = s
    o = d["uf_area"]
    runs = {"severe_bloom": fixed_response(x["severe_bloom"], severe * o, thermal),
            "short_bloom": fixed_response(x["short_bloom"], short * (1 + eta * (o - 1)), thermal), "oil": x["oil"]}
    return min(float(np.mean(rm.draw_ratios(d["design"], d["dc"], y, h) <= d["days"] + 1e-9)) for h, y in runs.items())


def study(dc: float) -> tuple[list, list, list]:
    D, x, S = rm.design_array(sub_max=0, msf_max=0), rm.cached_draws(dc), sets()
    oil = rm.need_ratio(D, dc, x["oil"], "oil")[:, 0]
    tables = {h: rm.FixedNeeds(D, dc, x[h]) for h in ("severe_bloom", "short_bloom")}
    per_set, worst, best = [], None, []
    for i, s in enumerate(S):
        t = needs(D, dc, tables, s, oil)
        worst = t["need"] if worst is None else np.maximum(worst, t["need"])
        b = rm.cheapest(rm.size(t), dp.BASE, 0)
        best.append(b)
        row = {"dc_share": dc, "set": i, **dict(zip(RANGES, s))}
        for fam, tag in zip(FAMILIES, ("ro", "med")):
            for basis in dp.BASES:
                r = b.get((fam, basis))
                row[f"{tag}_{basis}"] = r["cost_musd"] if r else None
                row[f"{tag}_{basis}_design"] = f"{r['daf_uf_trains']}x{r['uf_area']:g}/{r['med_units']}/{r['storage_days']:g}" if r else None
        per_set.append(row)
    # Designs that meet the target in every sampled set, then the base designs.
    safe = rm.cheapest(rm.size({**t, "need": worst}, top=60.0), dp.BASE, 0, top=60.0)
    candidates = [{"dc": dc, "short": "any", "family": fam, "chosen_on": f"meets every set, {basis}", "days": r["storage_days"],
                   "design": (r["daf_uf_trains"], 0, r["med_units"], 0, 0), "uf_area": r["uf_area"],
                   "capital_musd": r["capital_musd"], "lifecycle_musd": r["lifecycle_musd"]} for (fam, basis), r in safe.items()]
    candidates += [d for d in rm.base_designs() if d["dc"] == dc]
    fixed, bands = [], []
    for d in candidates:
        cov = np.array([coverage(d, x, s) for s in S])
        meets = cov >= rm.STRICT
        row = {**rm.label(d), "capital_musd": d["capital_musd"], "lifecycle_musd": d["lifecycle_musd"], "sets": len(S),
               "sets_met": int(meets.sum()), "coverage_min": cov.min(), "coverage_p5": np.percentile(cov, 5), "coverage_median": np.median(cov),
               "coverage_mean": cov.mean()}
        for basis in dp.BASES:
            low = np.array([min(b[k]["cost_musd"] for k in b if k[1] == basis) for b in best])
            over = d[f"{basis}_musd"] - low
            row[f"extra_{basis}_mean_where_met"] = over[meets].mean() if meets.any() else None
            row[f"extra_{basis}_max_where_met"] = over[meets].max() if meets.any() else None
        fixed.append(row)
        for lo, hi in BANDS:
            k = (S[:, 0] >= lo) & (S[:, 0] < hi)
            bands.append({**rm.label(d), "daf_uf_short_from": lo, "daf_uf_short_to": hi, "sets": int(k.sum()), "sets_met": int(meets[k].sum()),
                          "coverage_min": cov[k].min(), "coverage_mean": cov[k].mean()})
    return per_set, fixed, bands


if __name__ == "__main__":
    t0 = time.time()
    parts = [study(dc) for dc in dp.DCS]
    for i, name in enumerate(("knowledge_sets.csv", "knowledge_fixed.csv", "knowledge_bands.csv")):
        dp.write(name, [r for p in parts for r in p[i]])
    print(f"{N_SETS} sets, {time.time() - t0:.0f} s")
