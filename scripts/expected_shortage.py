"""Expected annual unserved critical water of the selected designs.

    PYTHONPATH=src python scripts/expected_shortage.py

Coverage is the share of sampled events in which critical demand is met. It says nothing about how often an
event happens. This script adds that step for the baseline plant and the cheapest 95% and 99% designs of
results/design_best.csv. For hazard h with lambda_h events a year,

    E[U] = sum_h lambda_h * mean unserved water per event of h
    P(at least one event in a year leaves water unserved) = 1 - exp(-sum_h lambda_h * (1 - coverage_h))

assuming events arrive independently (Poisson) and the tanks have refilled between them. The mean unserved
water and the coverage come from 200,000 fresh draws per hazard (the seed of scripts/holdout_check.py), not
from the draws on which the designs were selected.

The frequencies are scenario brackets, not estimates of a rate:
- Severe bloom: a season as anomalous as 2008-09 occurred once in 28 seasons of the merged satellite record of
  six Gulf of Oman sites and about four times in 21 seasons of MODIS-Aqua alone (results/exposure_ranking.csv).
- Short, picoplankton-rich bloom: one event in about 20 years of large-scale desalination in Israel. The
  bracket around it is assumed.
- Precautionary oil closure: the Israeli State Comptroller lists 4 plant stops for fuel or oil at five plants
  in 2007-2023, about 68 plant-years (data/p2/israel_comptroller_2024_events.csv).

The cost of avoiding a cubic metre of unserved critical water is the extra lifecycle cost of the design, as an
annual payment over the plant's life, divided by the unserved water it avoids each year against the baseline
plant. It is a way to compare designs, not a value of water.

Writes results/expected_shortage_events.csv (per design and hazard) and results/expected_shortage.csv (per
design and frequency case).
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design_study import TARGET_HAZARDS, option_for  # noqa: E402
from run_studies import OUT, P, SEED  # noqa: E402

from resdesal import economics as ec  # noqa: E402
from resdesal.architectures import HAZARDS  # noqa: E402
from resdesal.montecarlo import evaluate, sample_inputs  # noqa: E402

N = 200_000
HOLDOUT_SEED = SEED + 1
TARGETS = (0.95, 0.99)
# Events per year: low, central, high (see the module docstring).
FREQUENCY = {
    "severe_bloom": (1 / 30, 1 / 10, 1 / 5),
    "short_bloom": (1 / 50, 1 / 20, 1 / 10),
    "oil": (0.03, 0.06, 0.15),
}
CASES = ("low", "central", "high")
FAMILIES = {"Strengthened RO and storage (no thermal)": "No thermal units", "With MED": "With MED"}
BASIS = {"capital_musd": "lowest capital", "lifecycle_musd": "lowest lifecycle"}


def designs() -> list[dict]:
    """The baseline plant and the cheapest 95% and 99% designs without thermal units and with MED."""
    out = []
    with open(OUT / "design_best.csv", encoding="utf-8") as f:
        best = [r for r in csv.DictReader(f) if float(r["target"]) in TARGETS and r["family"] in FAMILIES]
    for dc in sorted({float(r["dc_share"]) for r in best}):
        out.append({"dc_share": dc, "target": "", "design": "Baseline plant", "k": (0, 0, 0, 0),
                    "storage_days": P.storage / (dc * P.capacity), "lifecycle_musd": 0.0, "capital_musd": 0.0})
        seen = set()
        for r in best:
            if float(r["dc_share"]) != dc:
                continue
            k = tuple(int(r[c]) for c in ("daf_uf_trains", "subsurface_trains", "med_units", "msf_units"))
            b = float(r["storage_days"])
            if (r["target"], k, b) in seen:
                continue
            seen.add((r["target"], k, b))
            name = FAMILIES[r["family"]] + ("" if r["family"].startswith("Strengthened") else f", {BASIS[r['basis']]}")
            out.append({"dc_share": dc, "target": float(r["target"]), "design": name, "k": k, "storage_days": b,
                        "lifecycle_musd": float(r["lifecycle_musd"]), "capital_musd": float(r["capital_musd"])})
    return out


def per_event(design: dict, draws: dict, fill_scale: np.ndarray | None = None) -> dict[str, dict]:
    """Coverage and unserved water per event, in days of critical demand, for each target hazard. ``fill_scale``
    multiplies the tank fill at onset (part-refilled tanks, see mix)."""
    k1, k2, m, n = design["k"]
    opt = option_for(k1, k2, m, n=n)
    out = {}
    for h in TARGET_HAZARDS:
        x = draws[design["dc_share"], h]
        fill = x["fill"] if fill_scale is None else x["fill"] * fill_scale
        unserved = np.maximum(evaluate(opt, HAZARDS[h], x).shortfall - design["storage_days"] * fill, 0.0)
        failed = unserved > 0
        out[h] = {"coverage": float(1.0 - failed.mean()), "mean_unserved_days": float(unserved.mean()),
                  "mean_unserved_days_if_short": float(unserved[failed].mean()) if failed.any() else 0.0}
    return out


def annual(events: dict[str, dict], case: int) -> tuple[float, float]:
    """Expected unserved water in days of critical demand a year, and the chance of a year with any."""
    days = sum(FREQUENCY[h][case] * events[h]["mean_unserved_days"] for h in TARGET_HAZARDS)
    rate = sum(FREQUENCY[h][case] * (1.0 - events[h]["coverage"]) for h in TARGET_HAZARDS)
    return days, 1.0 - math.exp(-rate)


# --- Refill overlap and clustered arrivals ----------------------------------------------------------------------------
# The base assumes the tanks have refilled before the next event. Storage-heavy designs need up to about 100 days to
# refill at full production. A second event that arrives within the refill time (Poisson) starts with the tanks at
# fill × U(0, 1), drawn from its own stream. Clustering is bounded with a negative-binomial count of dispersion
# CLUSTER_K (A), which has the same mean as the Poisson count but more years with none.
OVERLAP_SEED = HOLDOUT_SEED + 3
CLUSTER_K = 1.0


def overlap_probability(rate: float, refill_days: float) -> float:
    """Chance that another event arrives within ``refill_days``, at ``rate`` events a year."""
    return 1.0 - math.exp(-rate * refill_days / 365.0)


def overlap_probability_clustered(rate: float, refill_days: float, k: float = CLUSTER_K) -> float:
    """As overlap_probability, with clustered arrivals: under a gamma-Poisson count of dispersion k, the rate of
    another event given that one has occurred is (1 + 1/k) times the mean rate."""
    return overlap_probability(rate * (1.0 + 1.0 / k), refill_days)


def mix(events: dict[str, dict], low_tanks: dict[str, dict], q: float) -> dict[str, dict]:
    """Per-event coverage and mean unserved water when a share ``q`` of events starts with part-refilled tanks."""
    return {h: {k: (1.0 - q) * events[h][k] + q * low_tanks[h][k] for k in ("coverage", "mean_unserved_days")}
            for h in TARGET_HAZARDS}


def annual_clustered(events: dict[str, dict], case: int, k: float = CLUSTER_K) -> float:
    """Chance of a year with unserved water when failing events arrive in a negative-binomial count of mean
    sum_h lambda_h (1 - coverage_h) and dispersion k."""
    rate = sum(FREQUENCY[h][case] * (1.0 - events[h]["coverage"]) for h in TARGET_HAZARDS)
    return 1.0 - (1.0 + rate / k) ** -k


def refill_days(design: dict) -> float:
    """Days to refill the design's full storage at full production (screening.refill_time)."""
    from resdesal.screening import refill_time

    k1, k2, m, n = design["k"]
    normal = sum(a.capacity * a.availability for a in option_for(k1, k2, m, n=n).assets)
    return refill_time(design["storage_days"] * design["dc_share"] * P.capacity, normal, P.normal_demand)


def write(name: str, rows: list[dict]) -> None:
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ds = designs()
    draws = {(dc, h): sample_inputs(HAZARDS[h], N, HOLDOUT_SEED, dc_share=(dc, dc))
             for dc in sorted({d["dc_share"] for d in ds}) for h in TARGET_HAZARDS}
    af = ec.annuity_factor()
    event_rows, rows = [], []
    base: dict[tuple[float, int], float] = {}
    fill_scale = np.random.default_rng(OVERLAP_SEED).random(N)
    for d in ds:
        ev = per_event(d, draws)
        ev_low = per_event(d, draws, fill_scale)
        t_refill = refill_days(d)
        k1, k2, m, n = d["k"]
        label = {"dc_share": d["dc_share"], "coverage_target": d["target"], "design": d["design"],
                 "configuration": f"{k1}/{k2}/{m}/{n}/{d['storage_days']:g}"}
        for h in TARGET_HAZARDS:
            event_rows.append({**label, "hazard": h, **{k: round(v, 5) for k, v in ev[h].items()}})
        d_c = d["dc_share"] * P.capacity
        for i, case in enumerate(CASES):
            days, p_year = annual(ev, i)
            if d["design"] == "Baseline plant":
                base[d["dc_share"], i] = days
            avoided = (base[d["dc_share"], i] - days) * d_c
            row = {**label, "frequency_case": case,
                   **{f"per_year_{h}": round(FREQUENCY[h][i], 4) for h in TARGET_HAZARDS},
                   "unserved_days_per_year": round(days, 5), "unserved_m3_per_year": round(days * d_c),
                   "share_of_critical_demand_served": round(1.0 - days / 365.0, 6),
                   "chance_of_a_year_with_unserved_water": round(p_year, 5),
                   "extra_lifecycle_musd": round(d["lifecycle_musd"], 1),
                   "usd_per_m3_avoided": round(d["lifecycle_musd"] * 1e6 / af / avoided, 2) if avoided > 0 else ""}
            rate = sum(FREQUENCY[h][i] for h in TARGET_HAZARDS)
            q = overlap_probability(rate, t_refill)
            days_o, p_year_o = annual(mix(ev, ev_low, q), i)
            q_c = overlap_probability_clustered(rate, t_refill)
            ev_c = mix(ev, ev_low, q_c)
            days_c, _ = annual(ev_c, i)
            row.update({"refill_days": round(t_refill, 1), "overlap_probability": round(q, 4),
                        "unserved_days_per_year_overlap": round(days_o, 5),
                        "chance_of_a_year_with_unserved_water_overlap": round(p_year_o, 5),
                        "chance_of_a_year_with_unserved_water_clustered": round(annual_clustered(ev, i), 5),
                        # Clustered arrivals with refill overlap: more overlap, fewer years with any event.
                        "overlap_probability_clustered": round(q_c, 4),
                        "unserved_days_per_year_overlap_clustered": round(days_c, 5),
                        "chance_of_a_year_with_unserved_water_overlap_clustered": round(annual_clustered(ev_c, i), 5)})
            rows.append(row)
    write("expected_shortage_events.csv", event_rows)
    write("expected_shortage.csv", rows)
    for r in rows:
        if r["frequency_case"] == "central":
            print(f"{r['dc_share']:.1f} {str(r['coverage_target']):5s} {r['design']:32s} {r['configuration']:16s} {r['unserved_days_per_year']:8.4f} d/yr  "
                  f"year with unserved water {100 * r['chance_of_a_year_with_unserved_water']:6.2f}%  "
                  f"USD per m3 avoided {r['usd_per_m3_avoided']}")
    print(f"Wrote expected_shortage.csv and expected_shortage_events.csv to {OUT}")


if __name__ == "__main__":
    main()
