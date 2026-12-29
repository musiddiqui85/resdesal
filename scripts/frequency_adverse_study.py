"""Bloom frequencies (Section S21) and one combined adverse case (Section S12, Table S7).

    PYTHONPATH=src python scripts/frequency_adverse_study.py [frequency] [adverse]

Frequencies are scenarios, not estimates (scripts/expected_shortage.py). Unserved water per event comes from 200,000 fresh
draws. The adverse case is one event without a probability: it is reported as unserved water and is not used to select the
designs of the main comparison. Writes results/frequency_events.csv, frequency_annual.csv, frequency_designs.csv and
adverse_steps.csv, adverse_best.csv.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_pricing as dp  # noqa: E402
import round2_model as rm  # noqa: E402
from expected_shortage import FREQUENCY, HOLDOUT_SEED, N, OVERLAP_SEED, overlap_probability, overlap_probability_clustered  # noqa: E402
from run_studies import P  # noqa: E402

from resdesal import economics as ec  # noqa: E402
from resdesal.architectures import A_MED, A_RO  # noqa: E402
from resdesal.screening import refill_time  # noqa: E402

SEVERE = {"1 in 100 years": 0.01, "1 in 50 years": 0.02, "1 in 30 years": 1 / 30, "1 in 10 years": 0.1, "1 in 5 years": 0.2}


def designs() -> list[dict]:
    out = []
    for dc in dp.DCS:
        out.append({"dc": dc, "short": "any", "family": "Baseline plant", "design": (0, 0, 0, 0, 0), "uf_area": 1.0, "target": "",
                    "days": P.storage / (dc * P.capacity), "capital_musd": 0.0, "lifecycle_musd": 0.0, "chosen_on": ""})
        for target in ("0.95", "0.99"):
            out += [{**d, "target": target} for d in rm.base_designs(target, shorts=("none", "all")) if d["dc"] == dc]
    return out


def frequency() -> tuple[list, list, list]:
    af = ec.annuity_factor()
    events, annual, base = [], [], {}
    part_refilled = np.random.default_rng(OVERLAP_SEED).random(N)  # as in expected_shortage.py
    for d in designs():
        x = rm.cached_draws(d["dc"], N, HOLDOUT_SEED)
        ev = {}
        for h in rm.HAZARD_KEYS:
            y = x[h] if d["short"] == "any" else rm.with_area(x[h], rm.area_factor(d, h))
            ratio = rm.draw_ratios(d["design"], d["dc"], y, h)
            unserved = np.maximum(ratio - d["days"], 0.0) * y["fill"]
            low = np.maximum(ratio - d["days"] * part_refilled, 0.0) * y["fill"]  # the last event left the tanks part empty
            ev[h] = (float(np.mean(unserved > 1e-9)), float(unserved.mean()), float(low.mean()))
            events.append({**rm.label(d), "target": d["target"], "hazard": h, "coverage": 1 - ev[h][0], "unserved_days_per_event": ev[h][1]})
        spare = rm.shares(np.array([d["design"]], dtype=float), d["dc"])[1][0] * d["dc"] * P.capacity
        refill = refill_time(d["days"] * d["dc"] * P.capacity, spare, P.normal_demand)
        # Severe-bloom rates with the central rates of the other hazards, then with all rates low and high.
        cases = {("central", k): (v, FREQUENCY["short_bloom"][1], FREQUENCY["oil"][1]) for k, v in SEVERE.items()}
        cases |= {("low", k): (SEVERE[k], FREQUENCY["short_bloom"][0], FREQUENCY["oil"][0]) for k in ("1 in 100 years", "1 in 30 years")}
        cases["high", "1 in 5 years"] = tuple(FREQUENCY[h][2] for h in ("severe_bloom", "short_bloom", "oil"))
        for (others, name), rates in cases.items():
            days = sum(r * ev[h][1] for r, h in zip(rates, rm.HAZARD_KEYS))
            fail = sum(r * ev[h][0] for r, h in zip(rates, rm.HAZARD_KEYS))
            q = [f(sum(rates), refill) for f in (overlap_probability, overlap_probability_clustered)]
            over = [sum(r * ((1 - v) * ev[h][1] + v * ev[h][2]) for r, h in zip(rates, rm.HAZARD_KEYS)) for v in q]
            key = (d["dc"], others, name)
            base.setdefault(key, days)
            avoided = (base[key] - days) * d["dc"] * P.capacity
            annual.append({**rm.label(d), "target": d["target"], "other_hazards": others, "severe_bloom": name,
                           "unserved_days_per_year": days, "unserved_m3_per_year": days * d["dc"] * P.capacity,
                           "chance_of_a_year_with_unserved_water": 1 - math.exp(-fail),
                           "refill_days": refill, "chance_next_event_before_refill": q[0], "chance_next_event_before_refill_clustered": q[1],
                           "unserved_m3_per_year_refill": over[0] * d["dc"] * P.capacity,
                           "unserved_m3_per_year_refill_clustered": over[1] * d["dc"] * P.capacity, "extra_lifecycle_musd": d["lifecycle_musd"],
                           "usd_per_m3_avoided": d["lifecycle_musd"] * 1e6 / af / avoided if avoided > 0 else None})
    # Selection with and without the severe-bloom hazard, and with blooms alone left out one at a time.
    chosen = []
    D = rm.design_array(sub_max=0, msf_max=0)
    for dc in dp.DCS:
        for short, eta in rm.SHORT.items():
            for name, hazards in (("all three", rm.HAZARD_KEYS), ("without severe blooms", ("short_bloom", "oil")),
                                  ("without short blooms", ("severe_bloom", "oil")), ("oil closures alone", ("oil",))):
                best = rm.cheapest(rm.size(rm.table(dc, D, rm.cached_draws(dc), eta, hazards=hazards)), dp.BASE, 0)
                chosen += [{"hazards": name, "dc_share": dc, "short_recovery": short, "family": f, "basis": b, **r} for (f, b), r in best.items()]
    return events, annual, chosen


# --- Combined adverse case -----------------------------------------------------------------------------------------------
# One short bloom, conditions added one after another. Values are the adverse ends of the ranges of Table 3 for the event,
# and assumed values for the rest. The whole sequence is run with DAF + UF at 40% (base value), 20% and 10% (bottom of its
# range), because a case that lowers thermal output alone would be tilted against designs with MED.
RO_OUTPUTS = (0.4, 0.2, 0.1)
START = dict(duration=12.0, recovery=3.0, restart=0.5, derate=30.0, fill=0.75, ro=0.4, thermal=1.0, eta=1.0, intake=1.0, units=0, hold=0.0)
STEPS = [("Longest bloom, base responses, tanks 75% full, extra UF fully effective", {}),
         ("+ extra UF area half effective", dict(eta=0.5)),
         ("+ seawater intake limited to 80%", dict(intake=0.8)),
         ("+ thermal output 60%", dict(thermal=0.6)),
         ("+ one DAF + UF train and one MED unit out", dict(units=1)),
         ("+ slow restart (7 days, 40%, derated to day 40)", dict(recovery=7.0, restart=0.4, derate=40.0)),
         ("+ release hold of 2 days", dict(hold=2.0)),
         ("+ tanks half full", dict(fill=0.5))]


def adverse_need(D: np.ndarray, area: np.ndarray, dc: float, c: dict) -> np.ndarray:
    """Storage (days of critical demand, whole tank volume) that each design needs to ride through the event ``c``."""
    D = np.asarray(D, dtype=float)
    dq = dc * P.capacity
    lost = c["units"] * ((D[:, 0] > 0) * P.train_capacity * A_RO + (D[:, 2] > 0) * P.med_unit_capacity * A_MED) / dq
    normal = rm.shares(D, dc)[1] - lost  # the units stay out during the restart too
    k1, m = np.maximum(D[:, 0] - c["units"], 0), np.maximum(D[:, 2] - c["units"], 0)
    # The intake and the process limit the same path, so the tighter of the two sets its output (bottleneck form). In every
    # other study a hazard limits one node per path, and the product of the factors in equation (1) is then the same.
    ro = k1 * P.train_capacity * A_RO / dq * np.minimum(c["intake"], c["ro"] * (1 + c["eta"] * (area - 1)))
    low = ro + m * P.med_unit_capacity * A_MED / dq * min(c["intake"], c["thermal"])
    p = rm.params(hold=c["hold"])
    return np.array([rm._event(c["duration"], s, 0.0, 0.0, q, c["recovery"], c["restart"], c["derate"], c["fill"], p, 0.0, 0.0)
                     for s, q in zip(low, normal)])


def adverse() -> tuple[list, list]:
    steps, best = [], []
    fixed = rm.base_designs()
    D = rm.design_array(sub_max=0, msf_max=0)
    for ro, i in ((ro, i) for ro in RO_OUTPUTS for i in range(len(STEPS))):
        name, c = STEPS[i][0], {**START, "ro": ro}
        for _, change in STEPS[:i + 1]:
            c |= change
        for d in fixed:
            need = float(adverse_need([d["design"]], np.array([d["uf_area"]]), d["dc"], c)[0])
            steps.append({"daf_uf_output": ro, "case": name, **rm.label(d), "storage_needed_days": need, "extra_storage_days": max(need - d["days"], 0.0),
                          "unserved_days": max(need - d["days"], 0.0) * c["fill"],
                          "share_of_critical_demand_served": 1 - max(need - d["days"], 0.0) * c["fill"] / (c["duration"] + c["hold"] + c["derate"])})
        for dc in dp.DCS:
            cols = [np.column_stack([np.full(len(E), o), E, adverse_need(E, np.full(len(E), o), dc, c)])
                    for o in rm.AREAS for E in ((D if o == 1.0 else D[D[:, 0] > 0]),)]
            t = dict(zip(("o", "k1", "k2", "m", "n", "k3", "need"), np.concatenate(cols).T))
            t["dc"], t["med_unit"] = dc, P.med_unit_capacity
            best += [{"daf_uf_output": ro, "case": name, "dc_share": dc, "family": f, "basis": b, **r}
                     for (f, b), r in rm.cheapest(rm.size(t, top=60.0), dp.BASE, 0, top=60.0).items()]
    return steps, best


if __name__ == "__main__":
    t0 = time.time()
    parts = sys.argv[1:] or ["frequency", "adverse"]
    jobs = []
    if "frequency" in parts:
        jobs += zip(("frequency_events.csv", "frequency_annual.csv", "frequency_designs.csv"), frequency())
    if "adverse" in parts:
        jobs += zip(("adverse_steps.csv", "adverse_best.csv"), adverse())
    for name, rows in jobs:
        dp.write(name, rows)
        print(f"{name}: {len(rows)} rows")
    print(f"{time.time() - t0:.0f} s")
