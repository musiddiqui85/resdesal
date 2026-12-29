"""Storage needs and prices of complete designs with UF area as a design variable.

    PYTHONPATH=src python scripts/design_pricing.py        # writes results/design_needs.csv (coverage, the slow part)

A design is (DAF + UF trains, subsurface trains, MED units, MSF units) with o times the normal UF area on its DAF + UF
trains. Extra area recovers only part of what its size suggests: with effectiveness eta, output in a bloom is multiplied
by e = 1 + eta (o - 1), up to 1. eta is set apart for severe and short blooms, because the only measured case of a UF
flux loss is a red tide. Storage needs depend on e, not on o or on cost, so they are computed once on a grid of e for
each hazard and every cost basis is priced from them.

``price`` repeats cost_sensitivity.design_costs on arrays (tests/test_round2_runs.py compares the two) and adds the
extra UF area: capital g (o - 1) and membrane replacement r (o - 1) a year, both as shares of base SWRO capital.
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assumption_study import TARGET, draws_for, need_days, option, write  # noqa: E402
from cost_sensitivity import BASE as SUBMITTED  # noqa: E402
from design_study import STORAGE_DAYS  # noqa: E402
from run_studies import N_DRAWS, OUT, P  # noqa: E402
from uf_area_study import feasible_designs  # noqa: E402

from resdesal import economics as ec  # noqa: E402
from resdesal.architectures import HAZARDS  # noqa: E402
from resdesal.montecarlo import evaluate  # noqa: E402
from resdesal.params import COSTS  # noqa: E402

NEEDS_CSV = "design_needs.csv"
DCS = (0.4, 0.5)
BLOOMS = ("severe_bloom", "short_bloom")
ETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
AREAS = (1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 2.0, 2.5, 3.0)  # o; above 1.75 only as search bounds
MAX_AREA = 1.75  # largest UF area tested
EFFECTIVE = tuple(sorted({round(1.0 + eta * (o - 1.0), 5) for eta in ETAS for o in AREAS}))
STORAGE_TOP = 20.0  # days; 4.8 million m³ at 40% demand, the size of the largest reservoir on record (Riyadh)
FAMILIES = ("No thermal", "With MED", "With MSF", "With MED and MSF")
BASES = ("capital", "lifecycle")

# --- Price basis -----------------------------------------------------------------------------------
# US GDP deflator (World Bank, 2020 = 100). Costs are in constant 2023 US$, with a real discount rate.
DEFLATOR = {2023: 116.144, 2024: 119.027, 2025: 122.362}
TARIFF_2027 = 23.0 / 100.0 / 3.75  # USD/kWh, industrial, announced for 1 January 2027
INFLATION_AFTER_2025 = 0.02  # A. per year, tested 0 and 2.5%


def in_2023(value: float, year: int, inflation: float = INFLATION_AFTER_2025) -> float:
    """``value`` in US$ of ``year`` in US$ of 2023. After 2025 the index is extended at ``inflation``, an assumption."""
    last = max(DEFLATOR)
    index = DEFLATOR[year] if year <= last else DEFLATOR[last] * (1.0 + inflation) ** (year - last)
    return value * DEFLATOR[2023] / index


PRICES_2023 = dict(power_price=in_2023(TARIFF_2027, 2027), steam_power_price=in_2023(ec.STEAM_POWER_PRICE, 2024),
                   gas_price=in_2023(ec.GAS_PRICE, 2025))
UF_BASE = dict(uf_area_cost=0.09, uf_replacement=0.008, uf_replacement_normal=0.008)  # the last one is for the normal area
# ``integration`` is the capital of the tie-in to the power plant, a share of MED (and MSF) capital (new plant).
BASE = {**SUBMITTED, **PRICES_2023, **UF_BASE, "integration": 0.10}


# --- Selection rule ------------------------------------------------------------------------------------------
# "bound", the base: the lower end of the exact 95% interval of the coverage is at least 99% in each hazard.
# "point", the rule of the first version: the coverage itself is at least 99%.

def interval(met: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided interval of a share."""
    a = (1.0 - level) / 2.0
    return (0.0 if met == 0 else float(beta.ppf(a, met, n - met + 1)),
            1.0 if met == n else float(beta.ppf(1.0 - a, met + 1, n - met)))


def bound_target(n: int, target: float = TARGET) -> float:
    """Smallest share of ``n`` draws whose interval lies at or above ``target``."""
    lo, hi = int(np.ceil(target * n)), n
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if interval(mid, n)[0] >= target else (mid + 1, hi)
    return lo / n


# --- Storage needs ---------------------------------------------------------------------------------------------------

def _needs(args):
    dc, e, hazard = args
    designs = [d for d in feasible_designs() if e == 1.0 or d[0] > 0]  # no DAF + UF train, no UF area to add
    x = draws_for(dc, N_DRAWS, uf_oversize=e)[hazard]
    strict, out = bound_target(N_DRAWS), {}
    for d in designs:
        peak = evaluate(option(*d), HAZARDS[hazard], x).shortfall
        out[d] = need_days(peak, x["fill"]), need_days(peak, x["fill"], strict)
    return args, out


def compute_needs() -> list[dict]:
    jobs = [(dc, e, h) for dc in DCS for e in EFFECTIVE for h in BLOOMS] + [(dc, 1.0, "oil") for dc in DCS]
    with ProcessPoolExecutor(max_workers=10) as pool:
        return [{"dc_share": dc, "hazard": h, "effective_area": e, "daf_uf_trains": d[0], "subsurface_trains": d[1],
                 "med_units": d[2], "msf_units": d[3], "storage_need_days": repr(v[0]), "storage_need_days_bound": repr(v[1])}
                for (dc, e, h), found in pool.map(_needs, jobs, chunksize=1) for d, v in found.items()]


def load_needs(rule: str = "bound") -> dict:
    """{(dc, hazard, e): {design: days}} under the selection ``rule``"""
    out: dict = {}
    column = {"point": "storage_need_days", "bound": "storage_need_days_bound"}[rule]
    with open(OUT / NEEDS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = tuple(int(r[k]) for k in ("daf_uf_trains", "subsurface_trains", "med_units", "msf_units"))
            out.setdefault((float(r["dc_share"]), r["hazard"], float(r["effective_area"])), {})[d] = float(r[column])
    return out


# --- Designs as arrays -------------------------------------------------------------------------------------------------

def table(need: dict, dc: float, eta_severe: float = 1.0, eta_short: float = 1.0, areas=AREAS,
          storage_top: float = STORAGE_TOP) -> dict:
    """Every design that meets the 99% target with up to ``storage_top`` days of storage, one row per UF area and
    steam supply. Storage comes in the half-day steps of the main comparison, continued above 12 days."""
    d_c = dc * P.capacity
    held = P.storage / d_c
    steps = np.arange(min(STORAGE_DAYS), storage_top + 1e-9, 0.5)
    levels = np.array(sorted({b for b in steps if b >= held - 1e-12} | {held}))
    oil = need[dc, "oil", 1.0]
    rows = []
    for o in areas:
        severe = need[dc, "severe_bloom", round(1.0 + eta_severe * (o - 1.0), 5)]
        short = need[dc, "short_bloom", round(1.0 + eta_short * (o - 1.0), 5)]
        for d, days in oil.items():
            if o > 1.0 and d[0] == 0:
                continue
            want = max(days, severe[d] if d in severe else np.inf, short[d] if d in short else np.inf)
            i = int(np.searchsorted(levels, want - 1e-12))
            if i < len(levels):
                rows += [(o, *d, levels[i], b) for b in ((False, True) if d[2] or d[3] else (False,))]
    a = np.array(rows, dtype=float)
    t = dict(zip(("o", "k1", "k2", "m", "n", "days", "boiler"), a.T))
    t["dc"] = dc
    t["family"] = (t["m"] > 0) + 2 * (t["n"] > 0)
    return t


def price(t: dict, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extra capital and lifecycle cost of every row, USD million (as cost_sensitivity.design_costs)."""
    k_daf, k_sub = t["k1"] * P.train_capacity, t["k2"] * P.train_capacity
    k_med, k_msf = t["m"] * P.med_unit_capacity, t["n"] * P.msf_unit_capacity
    boiler, c_ro = t["boiler"], p["swro_capex"]
    capex_uf = p["uf_area_cost"] * COSTS.swro_capex * (t["o"] - 1.0) * k_daf
    capital = p["daf_premium"] * c_ro * k_daf + p["sub_premium"] * c_ro * k_sub + capex_uf
    annual = p["daf_opex"] * 365 * p["a_ro"] * k_daf + p["uf_membranes"] * 365 * p["a_ro"] * k_daf
    annual = annual + COSTS.swro_capex * k_daf * (p["uf_replacement"] * (t["o"] - 1.0) + p["uf_replacement_normal"])
    # Change in the running cost of a subsurface train, a share of SWRO energy and fixed O&M (0 in the base)
    annual = annual + p.get("sub_opex", 0.0) * k_sub * (p["ro_energy"] * p["power_price"] * 365 * p["a_ro"]
                                                        + p["fixed_om"] * c_ro)
    extra = p["thermal_intake_share"] + p["integration"]
    for tech, k, capex, electricity, penalty, avail, chemicals in (
            ("med", k_med, p["med_capex"], p["med_electricity"], p["steam_penalty"], p["a_med"], p["med_chemicals"]),
            ("msf", k_msf, p["msf_capex"], p["msf_electricity"], p["msf_steam_penalty"], p["a_msf"], p["msf_chemicals"])):
        own = boiler * ec.boiler_capex(tech, p["boiler_eff"], p["boiler_usd_per_kw"])
        capital = capital + (capex * (1.0 + extra) - c_ro + own) * k
        steam = np.where(boiler > 0, ec.boiler_fuel_cost(p["gas_price"], tech, p["boiler_eff"]),
                         penalty * p["steam_power_price"])
        energy = (electricity - p["ro_energy"]) * p["power_price"] + steam + chemicals - p["ro_consumables"]
        if p["carbon_price"]:
            energy = energy + p["carbon_price"] * np.where(boiler > 0, ec.extra_co2("boiler", tech, penalty),
                                                           ec.extra_co2("ccgt", tech, penalty))
        annual = annual + energy * 365 * avail * k
    annual = annual + p["fixed_om"] * capital
    capex_sto = p["storage_capex"] * np.maximum(t["days"] * t["dc"] * P.capacity - P.storage, 0.0)
    capital = capital + capex_sto
    annual = annual + p["storage_om"] * capex_sto
    return capital / 1e6, (capital + ec.annuity_factor(p["rate"], p["life_years"]) * annual) / 1e6


def cheapest(t: dict, p: dict, sub: int = 2, max_area: float = MAX_AREA, steam: str | None = None,
             max_days: float = STORAGE_TOP) -> dict:
    """{(family, basis): design} of the cheapest design per family. ``steam`` "CCGT" or "boiler" limits the supply."""
    cap, life = price(t, p)
    ok = (t["k2"] <= sub) & (t["o"] <= max_area) & (t["days"] <= max_days + 1e-9)
    if steam:
        ok &= (t["family"] == 0) | (t["boiler"] == (steam == "boiler"))
    out = {}
    for code, fam in enumerate(FAMILIES):
        idx = np.flatnonzero(ok & (t["family"] == code))
        if idx.size:
            for basis, cost in (("capital", cap), ("lifecycle", life)):
                i = idx[np.lexsort((cap[idx], cost[idx]))[0]]
                out[fam, basis] = {
                    "cost_musd": float(cost[i]), "capital_musd": float(cap[i]), "lifecycle_musd": float(life[i]),
                    "daf_uf_trains": int(t["k1"][i]), "uf_area": float(t["o"][i]), "subsurface_trains": int(t["k2"][i]),
                    "med_units": int(t["m"][i]), "msf_units": int(t["n"][i]), "storage_days": float(t["days"][i]),
                    "steam": "-" if code == 0 else "boiler" if t["boiler"][i] else "CCGT"}
    return out


def pair(t: dict, p: dict, **kw) -> dict:
    """{basis: (cost without thermal units or None, cost with MED or None)}"""
    b = cheapest(t, p, **kw)
    return {k: tuple(b[f, k]["cost_musd"] if (f, k) in b else None for f in FAMILIES[:2]) for k in BASES}


if __name__ == "__main__":
    rows = compute_needs()
    write(NEEDS_CSV, rows)
    print(f"{len(rows)} rows, effective areas {EFFECTIVE}")
