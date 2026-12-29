"""Cost basis of the comparison (Section 2.5 and Section S11).

    PYTHONPATH=src python scripts/cost_basis_study.py

Reprices the designs of the first version of the comparison (normal UF area, at most 12 days of storage) so that every change
below comes from cost alone. scripts/uf_sites_study.py carries the basis to the new design space. Writes:

- results/cost_basis_cases.csv: cheapest designs per family for each cost case and subsurface intake cap.
- results/cost_basis_switch.csv: value of one input at which designs with MED and without thermal units cost the same.
- results/cost_basis_draws.csv: all cost inputs drawn together, independent or correlated.

MED cases. The World Bank average capital belongs to MED-TVC plants, and 12 kWh/m³ to steam at 2.5-3 bar.
Conventional MED (steam at 0.35-0.5 bar) has one engineering estimate (Fichtner/DLR in World Bank 2012), so it is a
scenario (Section S26).
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_pricing as dp  # noqa: E402
from economic_study import INPUTS  # noqa: E402
from run_studies import SEED  # noqa: E402

from resdesal import economics as ec  # noqa: E402

BASE = dp.BASE
CONVENTIONAL = dict(med_capex=2_460.0, steam_penalty=6.0, med_electricity=1.5)
# Seasonal example: price relative to the yearly mean in an Omani bulk tariff (Nama PWP 2026), with months.
OMAN = {"winter": (7, 0.72), "May-July": (3, 1.57), "August-September": (2, 1.07)}


def seasonal_factor(maintenance: str) -> float:
    """Mean value of lost turbine output over the MED running time, relative to the yearly mean, when the 10% of the
    year without MED output falls in one season. Cost is linear in the price, so only this mean matters."""
    mean = sum(m * f for m, f in OMAN.values()) / 12
    run = {s: m - (12 * (1 - ec.THERMAL_AVAILABILITY) if s == maintenance else 0) for s, (m, _) in OMAN.items()}
    return sum(run[s] * OMAN[s][1] for s in OMAN) / sum(run.values()) / mean


MED_CASES = {
    "MED-TVC, base": {},
    "MED-TVC, high GOR, 15.5 kWh/m³": dict(steam_penalty=15.5),
    "MED-TVC, high GOR, 15.1 kWh/m³ (pumping not counted twice)": dict(steam_penalty=15.1),
    "MED-TVC, low penalty, 9.5 kWh/m³": dict(steam_penalty=9.5),
    "MED-TVC, low capital, 1,740": dict(med_capex=1_740.0),
    "MED-TVC, high capital, 2,480": dict(med_capex=2_480.0),
    "MED-TVC, highest contract, 3,388": dict(med_capex=3_388.0),
    "Conventional MED": CONVENTIONAL,
    "Conventional MED, low cost": dict(med_capex=2_060.0, steam_penalty=3.0, med_electricity=1.0),
    "Conventional MED, high cost": dict(med_capex=2_920.0, steam_penalty=8.5, med_electricity=2.5),
}
CASES = {
    "Submitted cost basis": {**dp.SUBMITTED, "integration": 0.0, "uf_replacement_normal": 0.0},
    **MED_CASES,
    "Industrial tariff not deflated (0.0613)": dict(power_price=dp.TARIFF_2027),
    "Industrial tariff, no inflation after 2025": dict(power_price=dp.in_2023(dp.TARIFF_2027, 2027, 0.0)),
    "Industrial tariff, 2.5% inflation after 2025": dict(power_price=dp.in_2023(dp.TARIFF_2027, 2027, 0.025)),
    "No tie-in cost": dict(integration=0.0),
    "Tie-in, new plant, 4% of MED capital": dict(integration=0.04),
    "Tie-in, new plant, 15%": dict(integration=0.15),
    "Tie-in, existing plant, 25% (assumed)": dict(integration=0.25),
    "Tie-in, existing plant, 50% (assumed)": dict(integration=0.50),
    "Conventional MED, no tie-in cost": {**CONVENTIONAL, "integration": 0.0},
    "15.5 kWh/m³, no tie-in cost": dict(steam_penalty=15.5, integration=0.0),
    "Subsurface premium 4.5%": dict(sub_premium=0.045),
    "Subsurface premium 20%": dict(sub_premium=0.20),
    "Subsurface premium 35%": dict(sub_premium=0.35),
    "Subsurface premium 120% (stress)": dict(sub_premium=1.20),
    "Subsurface running cost 19% lower": dict(sub_opex=-0.19),
    "Subsurface running cost 15% higher": dict(sub_opex=0.15),
    "Subsurface running cost 56% higher (stress)": dict(sub_opex=0.56),
    "Subsurface high: 35% premium, running cost 15% higher": dict(sub_premium=0.35, sub_opex=0.15),
    "Lost turbine output at fuel cost (0.015)": dict(steam_power_price=dp.in_2023(ec.marginal_ccgt_fuel_cost(), 2025)),
    "Lost turbine output at the industrial tariff": dict(steam_power_price=BASE["power_price"]),
    "Omani seasonal price, MED maintenance in winter": dict(
        steam_power_price=BASE["steam_power_price"] * seasonal_factor("winter")),
    "Omani seasonal price, MED maintenance in May-July": dict(
        steam_power_price=BASE["steam_power_price"] * seasonal_factor("May-July")),
    "No UF replacement on the normal area": dict(uf_replacement_normal=0.0),
    "No tie-in cost and no UF replacement on the normal area": dict(integration=0.0, uf_replacement_normal=0.0),
}
OWN_BOILER = "MED with its own boiler"
SWITCH = {"steam_penalty": (0.0, 40.0), "steam_power_price": (0.0, 0.2), "med_capex": (1_449.0, 6_000.0),
          "integration": (0.0, 2.0), "sub_premium": (0.0, 3.0)}


def inputs(changes: dict) -> dict:
    return {**BASE, **changes}


def cases() -> list[dict]:
    out = []
    for dc in dp.DCS:
        t = dp.table(NEED, dc, areas=(1.0,), storage_top=12.0)
        for sub in (0, 1, 2):
            for name, ch in {**CASES, OWN_BOILER: {}}.items():
                for (fam, basis), r in dp.cheapest(t, inputs(ch), sub, steam="boiler" if name == OWN_BOILER else None).items():
                    out.append({"case": name, "dc_share": dc, "subsurface_cap_trains": sub, "family": fam, "basis": basis, **r})
    return out


def switches() -> list[dict]:
    """Value at which the cheapest designs with MED and without thermal units cost the same, by bisection."""
    out = []
    for dc in dp.DCS:
        t = dp.table(NEED, dc, areas=(1.0,), storage_top=12.0)
        for name in ("MED-TVC, base", "Conventional MED"):
            for key, (lo0, hi0) in SWITCH.items():
                for basis in dp.BASES:
                    def gap(v):
                        ro, med = dp.pair(t, {**inputs(MED_CASES[name]), key: v})[basis]
                        return med - ro
                    a, b = gap(lo0), gap(hi0)
                    value = None
                    if (a < 0) != (b < 0):
                        lo, hi = lo0, hi0
                        for _ in range(40):
                            mid = 0.5 * (lo + hi)
                            lo, hi = (mid, hi) if (gap(mid) < 0) == (a < 0) else (lo, mid)
                        value = 0.5 * (lo + hi)
                    out.append({"dc_share": dc, "med_type": name, "input": key, "basis": basis, "switching_value": value,
                                "base_value": inputs(MED_CASES[name])[key],
                                "note": ("MED cheaper below" if a < 0 else "MED cheaper above") if value is not None
                                else f"MED {'cheaper' if a < 0 else 'dearer'} from {lo0} to {hi0}"})
    return out


# --- All inputs together -----------------------------------------------------------------------------------

N_COST_DRAWS = 10_000
RHOS = (0.0, 0.5, 0.9)  # normal-score correlation inside each group; no source gives one, so two levels are tested
# (key, low, mode, high, group). Ranges of the first version, with energy prices in 2023 US$ and the ranges added since.
_NEW = {"sub_premium": (0.045, 0.13, 0.35)}
_CONSTRUCTION = ("swro_capex", "med_capex", "msf_capex", "storage_capex", "boiler_usd_per_kw")
_ENERGY = {"power_price": 2027, "steam_power_price": 2024, "gas_price": 2025}


def draw_ranges() -> list[tuple]:
    out = []
    for i in INPUTS:
        for k in i["keys"][:1]:
            lo, mode, hi = _NEW.get(k, (i["low"], BASE[k], i["high"]))
            if k in _ENERGY:
                lo = min(dp.in_2023(lo, _ENERGY[k]), mode)
                hi = hi if k == "gas_price" else max(dp.in_2023(hi, _ENERGY[k]), mode)  # the top gas price is real
            group = "construction" if k in _CONSTRUCTION else "energy" if k in _ENERGY else ""
            out.append((i["keys"], lo, mode, hi, group))
    out += [(("integration",), 0.04, 0.10, 0.15, ""), (("uf_area_cost",), 0.04, 0.09, 0.20, "construction"),
            (("uf_replacement", "uf_replacement_normal"), 0.0043, 0.008, 0.0106, "")]
    return out


def draw(rho: float, n: int = N_COST_DRAWS, seed: int = SEED + 41) -> list[dict]:
    """Triangular draws. Inputs of one group share a normal factor, so any two of them correlate at ``rho``."""
    rng = np.random.default_rng(seed)
    ranges = draw_ranges()
    z = rng.standard_normal((n, len(ranges)))
    common = {g: rng.standard_normal(n) for g in ("construction", "energy")}
    cols = {}
    for j, (keys, lo, mode, hi, group) in enumerate(ranges):
        x = z[:, j] if not group else np.sqrt(rho) * common[group] + np.sqrt(1.0 - rho) * z[:, j]
        u, fc = norm.cdf(x), (mode - lo) / (hi - lo)
        v = np.where(u < fc, lo + np.sqrt(u * (hi - lo) * (mode - lo)), hi - np.sqrt((1 - u) * (hi - lo) * (hi - mode)))
        for k in keys:
            cols[k] = v
    return [{**BASE, **{k: float(v[i]) for k, v in cols.items()}} for i in range(n)]


def _margins(args):
    spec, draws = args
    rule, dc, sub, eta_severe, eta_short, max_area, areas, top = spec
    t = dp.table(NEEDS[rule], dc, eta_severe, eta_short, areas, top)
    keep = (t["n"] == 0) & (t["k2"] <= sub) & (t["o"] <= max_area)  # only the two families compared
    t = {k: v[keep] if isinstance(v, np.ndarray) else v for k, v in t.items()}
    out = []
    for p in draws:
        pair = dp.pair(t, p, sub=sub, max_area=max_area)
        out.append([np.nan if None in pair[b] else pair[b][1] - pair[b][0] for b in dp.BASES])
    return out


def draw_summary(specs: dict, pool) -> list[dict]:
    """Share of cost draws in which designs with MED are cheaper than designs without thermal units."""
    out = []
    for rho in RHOS:
        draws = draw(rho)
        chunks = [draws[i:i + 1000] for i in range(0, len(draws), 1000)]
        for label, spec in specs.items():
            m = np.array([x for part in pool.map(_margins, [(spec, c) for c in chunks]) for x in part])
            for j, basis in enumerate(dp.BASES):
                v = m[:, j]
                ok = v[~np.isnan(v)]
                out.append({**label_fields(label), "rho": rho, "basis": basis, "draws": len(v),
                            "share_no_design_without_thermal": float(np.mean(np.isnan(v))),
                            "share_med_cheaper": float(np.mean(ok < 0)) if ok.size else None,
                            **{f"margin_p{q}": float(np.percentile(ok, q)) if ok.size else None for q in (5, 50, 95)}})
    return out


def label_fields(label) -> dict:
    return dict(zip(("design_space", "dc_share", "subsurface_cap_trains"), label))


NEEDS = {rule: dp.load_needs(rule) for rule in ("point", "bound")}
NEED = NEEDS["point"]  # the designs and the selection rule of the first version


def main() -> None:
    dp.write("cost_basis_cases.csv", cases())
    dp.write("cost_basis_switch.csv", switches())
    specs = {("Normal UF area, up to 12 days", dc, 2): ("point", dc, 2, 1.0, 1.0, 1.0, (1.0,), 12.0) for dc in dp.DCS}
    with ProcessPoolExecutor(max_workers=10) as pool:
        dp.write("cost_basis_draws.csv", draw_summary(specs, pool))


if __name__ == "__main__":
    main()
