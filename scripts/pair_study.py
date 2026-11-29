"""Pairs of cases: one coverage case and one cost case together.

    PYTHONPATH=src python scripts/pair_study.py

The one-at-a-time tests of assumption_study.py (coverage) and cost_sensitivity.py (cost) change one input each.
Here every coverage case of PAIR_COVERAGE is combined with the base costs and with every value of every cost case:
the storage each design needs is found once per coverage case and critical-demand share, and the designs are then
repriced (coverage does not depend on cost). Writes results/pair_cases.csv with the cheapest design without
thermal units and with MED on each basis, their margin and the cheapest family.
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assumption_study import BASES, CASES as COVERAGE_CASES, case_needs, option, storage_levels  # noqa: E402
from cost_sensitivity import BASE, CASES as COST_CASES, case_inputs, design_costs  # noqa: E402
from design_study import family  # noqa: E402
from run_studies import OUT, P  # noqa: E402

PAIR_COVERAGE = (
    "Base case",
    "Precautionary oil closures up to 5 days",
    "DAF + UF and thermal responses fully correlated",
    "Thermal units keep 30-100%, fully correlated with DAF + UF",
    "Short-bloom DAF + UF output at least 20%",
    "Tanks at least 70% full at onset",
    "Thermal units stop for a whole severe bloom, probability 0.2",
    "Joint severity, one-factor copula 0.6",
)
LABEL = {"ro": "No thermal", "med": "With MED", "msf": "With MSF", "med_msf": "With MED and MSF"}


def reprice(need: dict[tuple, float], dc: float, p: dict) -> dict[tuple[str, str], dict]:
    """Cheapest design per (family, basis) at cost inputs ``p``, from the storage each design needs. Applies the
    storage levels, the normal-demand check and the tie-break of assumption_study.cheapest. Designs with a second
    site are not repriced (no pair case uses one)."""
    d_c = dc * P.capacity
    levels = storage_levels(d_c)
    best: dict[tuple[str, str], dict] = {}
    for (k1, k2, m, n, k3), b_need in need.items():
        if k3:
            raise ValueError("second-site designs are not repriced")
        if sum(a.capacity * a.availability for a in option(k1, k2, m, n).assets) < P.normal_demand:
            continue
        b = next((lv for lv in levels if lv >= b_need - 1e-12), None)
        if b is None:
            continue
        fam = family(m, n)
        for steam in (("CCGT", "boiler") if m or n else ("-",)):
            r = {"daf_uf_trains": k1, "subsurface_trains": k2, "med_units": m, "msf_units": n, "site_b_trains": 0,
                 "steam": steam, "dc_share": dc, "storage_days": b}
            capital, lifecycle = design_costs(r, p)
            row = {**r, "capital_musd": capital, "lifecycle_musd": lifecycle}
            for basis in BASES:
                key = (fam, basis)
                if key not in best or (row[basis], row["capital_musd"]) < (best[key][basis], best[key]["capital_musd"]):
                    best[key] = row
    return best


def cost_values() -> list[tuple[str, str, object]]:
    """(label, key, value) for the base costs and every value of every cost case."""
    return [("Base costs", "med_capex", BASE["med_capex"])] + [(label, key, v) for label, key, vs in COST_CASES for v in vs]


def code(r: dict) -> str:
    return f"{r['daf_uf_trains']}/{r['subsurface_trains']}/{r['med_units']}/{r['msf_units']}/{r['storage_days']:g}"


def _pair(args) -> list[dict]:
    name, dc = args
    kw = dict(COVERAGE_CASES)[name]
    need, _ = case_needs(kw, dc)
    out = []
    for label, key, v in cost_values():
        best = reprice(need, dc, case_inputs(key, v))
        for basis in BASES:
            fams = {f: best[f, basis] for f in LABEL if (f, basis) in best}
            nt, md = fams.get("ro"), fams.get("med")
            out.append({"coverage_case": name, "cost_parameter": label,
                        "cost_value": v[key] if isinstance(v, dict) else v, "dc_share": dc, "basis": basis,
                        "no_thermal_musd": nt[basis] if nt else "", "with_med_musd": md[basis] if md else "",
                        "margin_musd": md[basis] - nt[basis] if nt and md else "",
                        "cheapest_family": LABEL[min(fams, key=lambda f: fams[f][basis])] if fams else "",
                        "no_thermal_design": code(nt) if nt else "", "with_med_design": code(md) if md else ""})
    return out


def main() -> None:
    jobs = [(name, dc) for name in PAIR_COVERAGE for dc in (0.4, 0.5)]
    with ProcessPoolExecutor() as pool:
        rows = [r for part in pool.map(_pair, jobs) for r in part]
    with open(OUT / "pair_cases.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT / 'pair_cases.csv'}")


if __name__ == "__main__":
    main()
