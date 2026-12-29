"""UF membrane area as a design variable in the equal-service comparison.

    PYTHONPATH=src python scripts/uf_area_study.py [needs] [price]

The base comparison (scripts/design_study.py) gives every DAF + UF train the normal UF area. Here each design may
also install o times that area, o = 1 to 3. The DAF + UF output factor is multiplied by o, up to 1, in blooms
(assumption_study.draws_for, ``uf_oversize``), which holds where the loss is a loss of UF flux.

The 8% DAF + UF premium is net of the media filters that DAF and UF replace. Extra area replaces nothing, so it is
charged at a gross cost: a DAF + UF train pays 0.08 + g (o - 1) of SWRO capital, where g is the installed cost of
one normal UF area as a share of SWRO capital. g = 0.04 is the earlier case (UF_AREA_SHARE = 0.5 of the premium).

Storage needs do not depend on cost or on the intake cap, so each (o, D_c) is evaluated once and then priced for
every g, largest o and cap (part ``price`` alone reprices the saved needs). Membrane replacement of the extra area is a separate yearly cost, r. Writes:

- results/uf_area_needs.csv: storage each design needs at each o, days of critical demand.
- results/uf_area_best.csv: cheapest design per family for each g, largest o and subsurface intake cap.
- results/uf_area_threshold.csv: the g above which the cheapest design with MED costs less than without thermal units.
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assumption_study import BASES, LABEL, design_cost, design_list, draws_for, needs, option, storage_levels, write  # noqa: E402
from design_study import FAMILY, family  # noqa: E402
from run_studies import N_DRAWS, OUT, P  # noqa: E402

from resdesal import economics as ec  # noqa: E402
from resdesal.params import COSTS  # noqa: E402

DCS = (0.4, 0.5)
OVERSIZE = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0)
GROSS = tuple(round(0.02 * i, 2) for i in range(1, 16))  # g, share of SWRO capital per normal UF area: 2-30%
MAX_OVERSIZE = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
REPLACEMENT = (0.0, 0.005, 0.01)  # r, share of SWRO capital per normal UF area and year
NEEDS_CSV = "uf_area_needs.csv"
SUB_CAPS = (0, 1, 2)  # trains on subsurface intake (6.25% of capacity each)


def feasible_designs() -> list[tuple]:
    """Designs that deliver normal demand at long-run availability (the others are never priced)."""
    return [d for d in design_list() if sum(a.capacity * a.availability for a in option(*d).assets) >= P.normal_demand]


def _needs(args):
    dc, o, hazard = args
    designs = [d for d in feasible_designs() if o == 1.0 or d[0] > 0]  # no DAF + UF train, no UF area to add
    return args, needs(dc, draws_for(dc, N_DRAWS, uf_oversize=o), designs, hazards=(hazard,))


def all_needs() -> dict:
    """Storage needed by every design over the target hazards, keyed by (D_c, o). UF area has no effect on an oil
    closure, so that hazard is evaluated once."""
    jobs = [(dc, o, h) for dc in DCS for o in OVERSIZE for h in ("severe_bloom", "short_bloom")]
    jobs += [(dc, 1.0, "oil") for dc in DCS]
    with ProcessPoolExecutor() as pool:
        part = dict(pool.map(_needs, jobs, chunksize=1))
    return {(dc, o): {d: max(v, part[dc, o, "short_bloom"][d], part[dc, 1.0, "oil"][d])
                      for d, v in part[dc, o, "severe_bloom"].items()} for dc in DCS for o in OVERSIZE}


def save_needs(need: dict) -> None:
    write(NEEDS_CSV, [{"dc_share": dc, "uf_area": o, "daf_uf_trains": d[0], "subsurface_trains": d[1],
                       "med_units": d[2], "msf_units": d[3], "storage_need_days": repr(v)}
                      for (dc, o), found in need.items() for d, v in found.items()])


def load_needs() -> dict:
    need = {}
    with open(OUT / NEEDS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = tuple(int(r[k]) for k in ("daf_uf_trains", "subsurface_trains", "med_units", "msf_units")) + (0,)
            need.setdefault((float(r["dc_share"]), float(r["uf_area"])), {})[d] = float(r["storage_need_days"])
    return need


def price_table(need: dict, dc: float) -> dict:
    """Every (feasible design, steam supply, o) once, with its cost at the normal UF area.

    The extra UF area adds cost in proportion to (o - 1) and the DAF + UF capacity, so one table serves every UF cost.
    """
    d_c = dc * P.capacity
    levels = storage_levels(d_c)
    cols = {k: [] for k in ("o", "k1", "k2", "m", "n", "boiler", "days", "cap", "life", "extra", "fam")}
    for o in OVERSIZE:
        for (k1, k2, m, n, k3), b_need in need[dc, o].items():
            days = next((lv for lv in levels if lv >= b_need - 1e-12), None)
            if days is None:
                continue
            for variant in (("A4", "A5") if m or n else ("A4",)):
                cap, life = design_cost(k1, k2, m, n, k3, days, d_c, variant)
                row = (o, k1, k2, m, n, variant == "A5", days, cap / 1e6, life / 1e6,
                       (o - 1.0) * COSTS.swro_capex * k1 * P.train_capacity / 1e6, family(m, n))
                for c, v in zip(cols.values(), row):
                    c.append(v)
    return {k: np.array(v) for k, v in cols.items()}


def best_rows(table: dict, dc: float, g: float, r: float, top: float, sub: int) -> list[dict]:
    """Cheapest design per family and cost basis. ``r`` is the yearly membrane replacement of one normal UF area,
    as a share of SWRO capital, paid on the extra area only (the base area is treated as in the main comparison)."""
    af = ec.annuity_factor()
    cap = table["cap"] + g * table["extra"]
    life = table["life"] + table["extra"] * (g * (1.0 + ec.FIXED_OM * af) + r * af)
    allowed = (table["o"] <= top) & (table["k2"] <= sub)
    out = []
    for fam in FAMILY:
        idx = np.flatnonzero(allowed & (table["fam"] == fam))
        if not idx.size:
            continue
        for basis, cost in zip(BASES, (cap, life)):
            i = idx[np.lexsort((cap[idx], cost[idx]))[0]]
            out.append({"dc_share": dc, "uf_cost_share": g, "uf_replacement_share": r, "max_uf_area": top,
                        "subsurface_cap_trains": sub, "family": LABEL[fam], "basis": basis,
                        "daf_uf_trains": int(table["k1"][i]), "uf_area": float(table["o"][i]),
                        "subsurface_trains": int(table["k2"][i]), "med_units": int(table["m"][i]),
                        "msf_units": int(table["n"][i]),
                        "steam": "-" if fam == "ro" else "boiler" if table["boiler"][i] else "CCGT",
                        "storage_days": float(table["days"][i]), "capital_musd": float(cap[i]),
                        "lifecycle_musd": float(life[i])})
    return out


def thresholds(rows: list[dict]) -> list[dict]:
    """g at which the cheapest designs with MED and without thermal units cost the same (linear between steps)."""
    cost = {(r["dc_share"], r["max_uf_area"], r["subsurface_cap_trains"], r["basis"], r["family"],
             r["uf_cost_share"], r["uf_replacement_share"]): r[r["basis"]] for r in rows}
    out = []
    for dc, top, sub, basis, r in product(DCS, MAX_OVERSIZE, SUB_CAPS, BASES, REPLACEMENT):
        if basis == "capital_musd" and r:
            continue  # replacement does not enter the capital cost
        m = [(g, cost.get((dc, top, sub, basis, LABEL["ro"], g, r), float("inf"))
              - cost[dc, top, sub, basis, LABEL["med"], g, r]) for g in GROSS]
        if all(v > 0 for _, v in m):
            value, note = "", "MED cheaper at every cost tested"
        elif all(v <= 0 for _, v in m):
            value, note = "", "No thermal cheaper at every cost tested"
        else:
            i = next(i for i in range(1, len(m)) if (m[i][1] > 0) != (m[i - 1][1] > 0))
            (g0, v0), (g1, v1) = m[i - 1], m[i]
            value, note = g0 + (g1 - g0) * -v0 / (v1 - v0), "MED cheaper above"
        out.append({"dc_share": dc, "max_uf_area": top, "subsurface_cap_trains": sub, "basis": basis,
                    "uf_replacement_share": r, "threshold_uf_cost_share": value, "note": note})
    return out


def main(parts: list[str]) -> None:
    """Both parts, or only those named: needs (coverage, slow), price (from the saved needs)."""
    parts = parts or ["needs", "price"]
    if "needs" in parts:
        save_needs(all_needs())
    if "price" not in parts:
        return
    need = load_needs()
    tables = {dc: price_table(need, dc) for dc in DCS}
    rows = [row for dc, g, r, top, sub in product(DCS, GROSS, REPLACEMENT, MAX_OVERSIZE, SUB_CAPS)
            for row in best_rows(tables[dc], dc, g, r, top, sub)]
    write("uf_area_best.csv", rows)
    write("uf_area_threshold.csv", thresholds(rows))
    print(f"{len(rows)} rows")


if __name__ == "__main__":
    main(sys.argv[1:])
