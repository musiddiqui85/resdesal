"""UF area and subsurface intake on the revised cost basis.

    PYTHONPATH=src python scripts/uf_sites_study.py [best] [map] [draws]

Every design may install up to 1.75 times the normal UF area, at a site with 0 (base), 6.25 or 12.5% of capacity
on a subsurface intake, with up to 20 days of storage. Extra area recovers flux losses in severe blooms in full.
In short, picoplankton-rich blooms nothing has been measured, so the share recovered runs from none to all and has no
base value. Designs are selected on the lower end of the 95% interval of
coverage. Writes:

- results/uf_sites_best.csv: cheapest designs per family for each case.
- results/uf_sites_map.csv: cost with and without MED over the UF effectiveness and the cost of extra UF area.
- results/uf_sites_draws.csv: all cost inputs drawn together (cost_basis_study.draw), on the new design space.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_basis_study as cb  # noqa: E402
import design_pricing as dp  # noqa: E402

SITES = (0, 1, 2)  # trains on a subsurface intake, 6.25% of capacity each
AREAS = tuple(o for o in dp.AREAS if o <= dp.MAX_AREA)
RESPONSES = {  # effectiveness of extra UF area in severe and short blooms
    "Severe full, short none": (1.0, 0.0), "Severe full, short half": (1.0, 0.5), "Severe full, short full": (1.0, 1.0),
    "Half in both": (0.5, 0.5), "None in both": (0.0, 0.0)}
UF_COSTS = tuple(round(0.02 * i, 2) for i in range(2, 11))  # 4-20% of SWRO capital per normal area
COST_CASES = {
    "Base costs": {},
    "MED-TVC, high GOR, 15.5 kWh/m³": dict(steam_penalty=15.5),
    "Conventional MED": cb.CONVENTIONAL,
    "No tie-in cost": dict(integration=0.0),
    "Tie-in, new plant, 4%": dict(integration=0.04),
    "Tie-in, new plant, 15%": dict(integration=0.15),
    "Tie-in, existing plant, 25% (assumed)": dict(integration=0.25),
    "Tie-in, existing plant, 50% (assumed)": dict(integration=0.50),
    "Subsurface premium 35%": dict(sub_premium=0.35),
    "UF low cost: 4%, 0.43% a year": dict(uf_area_cost=0.04, uf_replacement=0.0043, uf_replacement_normal=0.0043),
    "UF high cost: 16%, 1.06% a year": dict(uf_area_cost=0.16, uf_replacement=0.0106, uf_replacement_normal=0.0106),
    "UF at 20%, 1.06% a year": dict(uf_area_cost=0.20, uf_replacement=0.0106, uf_replacement_normal=0.0106),
    "No UF replacement on the normal area": dict(uf_replacement_normal=0.0),
    "No tie-in cost and no UF replacement on the normal area": dict(integration=0.0, uf_replacement_normal=0.0),
}


@lru_cache(maxsize=None)
def _table(dc, eta_severe, eta_short):
    return dp.table(cb.NEEDS["bound"], dc, eta_severe, eta_short)


def best() -> list[dict]:
    out = []
    for dc in dp.DCS:
        for response, etas in RESPONSES.items():
            t = _table(dc, *etas)
            runs = [(name, ch, dp.MAX_AREA, None, dp.STORAGE_TOP) for name, ch in COST_CASES.items()]
            runs += [(cb.OWN_BOILER, {}, dp.MAX_AREA, "boiler", dp.STORAGE_TOP)]
            runs += [(f"UF area up to {o:g}x", {}, o, None, dp.STORAGE_TOP) for o in (1.0, 1.25, 1.5, 2.0, 3.0)]
            runs += [("Storage up to 12 days", {}, dp.MAX_AREA, None, 12.0)]
            for sub in SITES:
                for name, ch, top, steam, days in runs:
                    found = dp.cheapest(t, cb.inputs(ch), sub, top, steam, days)
                    for fam in dp.FAMILIES[:3]:
                        for basis in dp.BASES:
                            out.append({"case": name, "dc_share": dc, "response": response, "subsurface_cap_trains": sub,
                                        "family": fam, "basis": basis, **found.get((fam, basis), {"cost_musd": None})})
    return out


def cost_map() -> list[dict]:
    out = []
    for dc in dp.DCS:
        for rule in ("severe blooms in full", "the same in both"):
            for eta in dp.ETAS:
                t = _table(dc, 1.0 if rule == "severe blooms in full" else eta, eta)
                for g in UF_COSTS:
                    for sub in SITES:
                        for basis, (ro, med) in dp.pair(t, cb.inputs({"uf_area_cost": g}), sub=sub).items():
                            out.append({"dc_share": dc, "severe_rule": rule, "effectiveness_short": eta, "uf_area_cost": g,
                                        "subsurface_cap_trains": sub, "basis": basis, "no_thermal_musd": ro,
                                        "with_med_musd": med, "margin_musd": None if ro is None else med - ro})
    return out


def draws() -> list[dict]:
    specs = {(r, dc, sub): ("bound", dc, sub, *RESPONSES[r], dp.MAX_AREA, AREAS, dp.STORAGE_TOP)
             for r in list(RESPONSES)[:3] for dc in dp.DCS for sub in SITES}
    with ProcessPoolExecutor(max_workers=10) as pool:
        return cb.draw_summary(specs, pool)


def main(parts: list[str]) -> None:
    for name, run in (("best", best), ("map", cost_map), ("draws", draws)):
        if not parts or name in parts:
            rows = run()
            dp.write(f"uf_sites_{name}.csv", rows)
            print(name, len(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
