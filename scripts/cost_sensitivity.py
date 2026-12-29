"""Cost sensitivity of the complete-design comparison (first version, its cases are reused in Table S14 of the paper).

    PYTHONPATH=src python scripts/cost_sensitivity.py

Coverage does not depend on cost, so every feasible design in results/design_enumeration.csv is
repriced and the cheapest design in each family (no thermal, MED, MSF, MED and MSF) is reselected
for each cost assumption, changed one at a time over its data-sheet range. Writes
results/cost_sensitivity.csv and results/cost_switching.csv (the MED capital cost at which designs
with MED and without thermal cost the same, and the MSF capital cost at which the cheapest design
with MSF matches the cheapest without it).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design_study import family  # noqa: E402
from run_studies import OUT, P  # noqa: E402

from resdesal import economics as ec  # noqa: E402
from resdesal.architectures import A_MED, A_MSF, A_RO  # noqa: E402
from resdesal.params import COSTS  # noqa: E402

TARGET = 0.99
BASE = dict(swro_capex=COSTS.swro_capex, med_capex=COSTS.med_capex, daf_premium=0.08, sub_premium=0.13,
            storage_capex=COSTS.storage_capex, steam_penalty=ec.CCGT_STEAM_PENALTY,
            power_price=ec.ELECTRICITY_PRICE, steam_power_price=ec.STEAM_POWER_PRICE,
            rate=ec.DISCOUNT_RATE, msf_capex=COSTS.msf_capex,
            msf_steam_penalty=ec.CCGT_STEAM_PENALTY_MSF,
            # Revision cases (items 6, 8, 11). At these values they add nothing, so the base is unchanged.
            gas_price=ec.GAS_PRICE, carbon_price=0.0,  # USD/MMBtu, USD/t CO2
            ro_consumables=0.0,  # USD/m³ of RO output that a thermal unit replaces (membranes and chemicals saved)
            med_chemicals=0.0, msf_chemicals=0.0, uf_membranes=0.0,  # USD/m³ of product
            thermal_intake_share=0.0,  # share of thermal capital added for an intake and outfall not in it
            # Inputs that design_study takes from economics and architectures, made parameters for the
            # economic study (scripts/economic_study.py). At these values the costs are unchanged.
            fixed_om=ec.FIXED_OM, storage_om=ec.STORAGE_OM, daf_opex=ec.DAF_UF_OPEX, life_years=ec.LIFE_YEARS,
            a_ro=A_RO, a_med=A_MED, a_msf=A_MSF, ro_energy=ec.RO_ENERGY, med_electricity=ec.MED_ELECTRICITY,
            msf_electricity=ec.MSF_ELECTRICITY, boiler_eff=ec.BOILER_EFFICIENCY,
            boiler_usd_per_kw=ec.BOILER_USD_PER_KW)
LABEL = {"ro": "No thermal", "med": "With MED", "msf": "With MSF", "med_msf": "With MED and MSF"}
# One at a time over the sourced ranges (research/ECONOMIC_INPUTS_SOURCES.md); scripts/economic_study.py sweeps
# the same ranges on a grid and all together.
CASES = [
    ("MED capital, USD per m³/d", "med_capex", (1_768.0, 3_388.0)),  # E4: World Bank 2019 MED-TVC range
    # Nine GCC water-only IWPs closed 2019-2024 (Jubail 3A, 3B, Shuaibah 3, Taweelah, Mirfa 2, Rabigh 4, Hassyan,
    # Shuqaiq 3), whole-project cost at financial close in 2023 US$.
    ("SWRO capital, USD per m³/d", "swro_capex", (1_120.0, 1_750.0)),
    ("DAF + UF premium, % of SWRO capital", "daf_premium", (0.05, 0.18)),      # E12; 18%: Missimer et al. 2018
    ("Subsurface intake premium, % of SWRO capital", "sub_premium", (0.045, 0.20)),  # E13: Missimer et al. 2018
    # The capital of heat integration (steam extraction, piping, controls) is not in the MED cost.
    # No itemised public figure was found, so it is tested as a share of MED capital: 10, 25 and 50%.
    ("MED capital with heat integration, USD per m³/d", "med_capex",
     tuple(round(COSTS.med_capex * f) for f in (1.10, 1.25, 1.50))),
    ("Storage capital, USD per m³", "storage_capex", (160.0, 200.0)),          # E15
    # Plant-side tanks with pumping, land and connections may cost more or less than a strategic
    # reservoir. A wider screening range, not sourced values.
    ("Storage capital, wider range, USD per m³", "storage_capex", (100.0, 300.0, 400.0)),
    # Sourced tank-only costs in 2023 US$: Kuwait West Funaitees 131, DEWA Hatta 168, Lusaily 171, Nakhali 190,
    # Juranah 163 (whole) and 204 (strategic volume).
    ("Storage capital, sourced reservoir range, USD per m³", "storage_capex", (130.0, 205.0)),
    # A storage system with pumping and transmission: Qatar's Water Security Mega Reservoirs (KAHRAMAA, 11 Dec
    # 2018), 15 reservoirs of 1,500 MIG (1,421 MIG in POWER magazine), over 650 km of large pipelines and a pumping
    # station at each of five sites, QR 14.5 bn. At 3.64 QR per USD and 4,546 m³ per MIG that is 584-616 USD per m³
    # in 2018 money, 773-815 in 2023 US$ (CEPCI 797.9/603.1).
    ("Storage capital with pumping and transmission, USD per m³", "storage_capex", (800.0,)),
    ("CCGT steam penalty, kWh per m³", "steam_penalty", (8.4, 15.5)),          # X3: Arunachalam 2026; Zeitoun 2023
    ("Electricity price, USD per kWh", "power_price", (0.032, 0.064)),         # E10, power the plant buys
    # E10c: value of CCGT output lost to steam extraction, fuel cost alone and the 2024 Saudi CCGT IPP tariff alone
    ("Value of lost CCGT output, USD per kWh", "steam_power_price", (0.015, 0.061)),
    ("Discount rate", "rate", (0.03, 0.10)),                                    # E17: IEA/NEA 2020 real 3-10%
    ("Economic life, years", "life_years", (20.0, 30.0)),                       # E18: World Bank 2019; Caldera 2018
    ("MSF capital, USD per m³/d", "msf_capex", COSTS.msf_capex_range),         # data-sheet row F7
    ("MSF CCGT steam penalty, kWh per m³", "msf_steam_penalty", (8.9, 17.2)),   # data-sheet row F9: Arunachalam et al. 2026
    # Further cases. A dict value sets several inputs at once; the key named
    # beside it is the one reported in the "value" column.
    # Gas at an economic price, with electricity priced from it (E9b, E10b), and a carbon price (E28).
    ("Economic gas price with power priced from it, USD per MMBtu", "gas_price",
     tuple({"gas_price": g, "power_price": ec.economic_power_price(g), "steam_power_price": ec.economic_power_price(g)}
           for g in ec.ECONOMIC_GAS)),
    ("Carbon price, USD per t CO2", "carbon_price", (50.0, 100.0)),
    # Running costs other than energy (World Bank 2019). The credit-only case credits the RO membranes and chemicals
    # saved (Table 5.3) without charging the MED chemicals. The other two charge both, from one figure or with RO
    # from Table 5.3, and add UF membrane replacement.
    ("RO membranes and chemicals credited alone, USD per m³", "ro_consumables", (ec.RO_CONSUMABLES_T53,)),
    ("Running costs other than energy, all from World Bank Fig. 5.5, RO credit USD per m³", "ro_consumables",
     ({"ro_consumables": ec.RO_CONSUMABLES_FIG55, "med_chemicals": ec.MED_CHEMICALS,
       "msf_chemicals": ec.MSF_CHEMICALS, "uf_membranes": ec.UF_MEMBRANES},)),
    ("Running costs other than energy, RO from World Bank Table 5.3, RO credit USD per m³", "ro_consumables",
     ({"ro_consumables": ec.RO_CONSUMABLES_T53, "med_chemicals": ec.MED_CHEMICALS,
       "msf_chemicals": ec.MSF_CHEMICALS, "uf_membranes": ec.UF_MEMBRANES},)),
    ("UF membrane replacement, USD per m³", "uf_membranes", (0.005, 0.02)),
    # An intake and outfall for the thermal units that their capital cost does not include (E27).
    ("Thermal intake and outfall added to thermal capital, share", "thermal_intake_share", ec.THERMAL_INTAKE_SHARE),
]


def case_inputs(key: str, value: float | dict) -> dict:
    """Cost inputs of one case value: BASE with ``key`` set to ``value``, or with every entry of a dict value."""
    return {**BASE, **value} if isinstance(value, dict) else {**BASE, key: value}


def design_costs(r: dict, p: dict) -> tuple[float, float]:
    """Extra capital and lifecycle cost, USD million, as in design_study.costs but with cost inputs p."""
    k1, k2, m, n = int(r["daf_uf_trains"]), int(r["subsurface_trains"]), int(r["med_units"]), int(r["msf_units"])
    boiler = r["steam"] == "boiler"
    d_c = float(r["dc_share"]) * P.capacity
    c_ro = p["swro_capex"]
    k_daf, k_sub, k_med = k1 * P.train_capacity, k2 * P.train_capacity, m * P.med_unit_capacity
    capex_daf = p["daf_premium"] * c_ro * k_daf
    capex_sub = p["sub_premium"] * c_ro * k_sub
    def boiler_capex(tech="med"):
        return ec.boiler_capex(tech, p["boiler_eff"], p["boiler_usd_per_kw"]) if boiler else 0.0

    capex_med = (p["med_capex"] - c_ro + boiler_capex()) * k_med
    capex_sto = p["storage_capex"] * max(float(r["storage_days"]) * d_c - P.storage, 0.0)
    source = "boiler" if boiler else "ccgt"
    electric = (p["med_electricity"] - p["ro_energy"]) * p["power_price"]
    energy = electric + (ec.boiler_fuel_cost(p["gas_price"], efficiency=p["boiler_eff"]) if boiler
                         else p["steam_penalty"] * p["steam_power_price"])
    annual = (p["fixed_om"] * (capex_daf + capex_sub + capex_med) + p["storage_om"] * capex_sto
              + p["daf_opex"] * 365 * p["a_ro"] * k_daf + energy * 365 * p["a_med"] * k_med)
    capital = capex_daf + capex_sub + capex_med + capex_sto
    # Revision terms, zero at BASE: running costs other than energy, a carbon price and an intake not in the MED cost.
    annual += p["uf_membranes"] * 365 * p["a_ro"] * k_daf
    if k_med:
        annual += (p["med_chemicals"] - p["ro_consumables"]
                   + p["carbon_price"] * ec.extra_co2(source, "med", p["steam_penalty"])) * 365 * p["a_med"] * k_med
        extra = p["thermal_intake_share"] * p["med_capex"] * k_med
        capital += extra
        annual += p["fixed_om"] * extra
    if n:  # as in design_study.costs
        k_msf = n * P.msf_unit_capacity
        capex_msf = (p["msf_capex"] * (1.0 + p["thermal_intake_share"]) - c_ro
                     + boiler_capex("msf")) * k_msf
        e_msf = (p["msf_electricity"] - p["ro_energy"]) * p["power_price"] + (
            ec.boiler_fuel_cost(p["gas_price"], "msf", p["boiler_eff"]) if boiler
            else p["msf_steam_penalty"] * p["steam_power_price"])
        e_msf += (p["msf_chemicals"] - p["ro_consumables"]
                  + p["carbon_price"] * ec.extra_co2(source, "msf", p["msf_steam_penalty"]))
        capital += capex_msf
        annual += p["fixed_om"] * capex_msf + e_msf * 365 * p["a_msf"] * k_msf
    return capital / 1e6, (capital + ec.annuity_factor(p["rate"], p["life_years"]) * annual) / 1e6


def feasible() -> list[dict]:
    with open(OUT / "design_enumeration.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r["meets_normal_demand"] == "True" and float(r["cov_min_target"]) >= TARGET]


def best(rows: list[dict], p: dict, dc: str) -> dict[tuple[str, str], dict]:
    """Cheapest design per family (no thermal, MED, MSF, MED and MSF) and basis (capital / lifecycle)."""
    out: dict[tuple[str, str], dict] = {}
    for r in rows:
        if r["dc_share"] != dc:
            continue
        cap, life = design_costs(r, p)
        fam = LABEL[family(int(r["med_units"]), int(r["msf_units"]))]
        for basis, v in (("capital", cap), ("lifecycle", life)):
            if (fam, basis) not in out or v < out[fam, basis]["value"]:
                out[fam, basis] = {"value": v, "capital_musd": cap, "lifecycle_musd": life,
                                   "design": f"{r['daf_uf_trains']}/{r['subsurface_trains']}/{r['med_units']}/"
                                             f"{r['msf_units']}/{float(r['storage_days']):g}", "steam": r["steam"]}
    return out


def check_base(rows: list[dict]) -> None:
    worst = max(max(abs(design_costs(r, BASE)[0] - float(r["capital_musd"])),
                    abs(design_costs(r, BASE)[1] - float(r["lifecycle_musd"]))) for r in rows)
    if worst > 1e-6:
        raise AssertionError(f"repricing does not reproduce design_study costs (max difference {worst} USD M)")


SEARCH_TOP = 6_000.0  # USD per m³/d, upper end of the search for a switching capital cost (2023 US$)


def switching_med_capex(rows: list[dict], dc: str, basis: str) -> tuple[float | None, str]:
    """MED capital cost (USD per m³/d) at which the cheapest designs with and without MED cost the same."""
    def gap(c):
        b = best(rows, {**BASE, "med_capex": c}, dc)
        return b["With MED", basis]["value"] - b["No thermal", basis]["value"]
    lo, hi = COSTS.swro_capex, SEARCH_TOP
    if ("No thermal", basis) not in best(rows, BASE, dc):
        return None, "only designs with MED meet the target"
    if gap(lo) >= 0:
        return None, "designs without MED are cheaper even with no MED premium over SWRO"
    if gap(hi) < 0:
        return None, f"designs with MED are cheaper up to {SEARCH_TOP:,.0f} USD per m3/d"
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi), "designs with MED are cheaper below this MED capital cost"


def switching_msf_capex(rows: list[dict], dc: str, basis: str) -> tuple[float | None, str]:
    """MSF capital cost (USD per m³/d) at which the cheapest design with MSF costs the same as the cheapest without."""
    def gap(c):
        b = best(rows, {**BASE, "msf_capex": c}, dc)
        with_msf = min(b[f, basis]["value"] for f in ("With MSF", "With MED and MSF") if (f, basis) in b)
        without = min(b[f, basis]["value"] for f in ("No thermal", "With MED") if (f, basis) in b)
        return with_msf - without
    lo, hi = COSTS.swro_capex, SEARCH_TOP
    if gap(lo) >= 0:
        return None, "designs without MSF are cheaper even with no MSF premium over SWRO"
    if gap(hi) < 0:
        return None, f"designs with MSF are cheaper up to {SEARCH_TOP:,.0f} USD per m3/d"
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi), "designs with MSF are cheaper below this MSF capital cost"


# SWRO cost, MED base, three steps between and the top of the range (2023 US$; 1,100-2,300 in the source years)
JOINT_MED = (COSTS.swro_capex, COSTS.med_capex, 2_200.0, 2_500.0, 2_950.0, COSTS.med_capex_range[1])
JOINT_PENALTY = (7.0, 10.0, 12.0, 14.0, 15.0, 16.0, 18.0)


def joint(rows: list[dict]) -> list[dict]:
    """MED capital and CCGT steam penalty changed together: cheapest family and the cost of the
    cheapest design without thermal units and with MED, per basis. A scenario map, not a probability."""
    out = []
    for dc in ("0.4", "0.5"):
        for med in JOINT_MED:
            for pen in JOINT_PENALTY:
                b = best(rows, {**BASE, "med_capex": med, "steam_penalty": pen}, dc)
                for basis in ("capital", "lifecycle"):
                    fams = {f: v["value"] for (f, k), v in b.items() if k == basis}
                    out.append({"dc_share": dc, "med_capex": med, "steam_penalty": pen, "basis": basis,
                                "cheapest_family": min(fams, key=fams.get),
                                "no_thermal_musd": fams.get("No thermal"), "with_med_musd": fams.get("With MED")})
    return out


def _inputs(key: str, value) -> set[str]:
    return set(value) if isinstance(value, dict) else {key}


def pair_values() -> list[tuple[tuple[str, object], tuple[str, object]]]:
    """Every pair of values from two cost cases that set different inputs."""
    vals = [(label, key, v) for label, key, vs in CASES for v in vs]
    return [((k1, v1), (k2, v2)) for i, (l1, k1, v1) in enumerate(vals) for (l2, k2, v2) in vals[i + 1:]
            if l1 != l2 and not (_inputs(k1, v1) & _inputs(k2, v2))]


def _cost_pair(args) -> list[dict]:
    (k1, v1), (k2, v2), dc = args
    p = {**case_inputs(k1, v1), **(v2 if isinstance(v2, dict) else {k2: v2})}
    b = best(_ROWS, p, dc)
    out = []
    for basis in ("capital", "lifecycle"):
        fams = {f: v["value"] for (f, k), v in b.items() if k == basis}
        nt, md = fams.get("No thermal"), fams.get("With MED")
        out.append({"input_1": k1, "value_1": v1[k1] if isinstance(v1, dict) else v1,
                    "input_2": k2, "value_2": v2[k2] if isinstance(v2, dict) else v2, "dc_share": dc, "basis": basis,
                    "no_thermal_musd": nt, "with_med_musd": md, "margin_musd": md - nt if nt and md else "",
                    "cheapest_family": min(fams, key=fams.get)})
    return out


_ROWS: list[dict] = []


def _init(rows: list[dict]) -> None:
    global _ROWS
    _ROWS = rows


def cost_pairs(rows: list[dict]) -> list[dict]:
    """Cheapest families with two cost inputs changed together, for every pair of pair_values()."""
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(a, b, dc) for a, b in pair_values() for dc in ("0.4", "0.5")]
    with ProcessPoolExecutor(initializer=_init, initargs=(rows,)) as pool:
        return [r for part in pool.map(_cost_pair, jobs, chunksize=8) for r in part]


def boiler_only(rows: list[dict]) -> list[dict]:
    """Cheapest design with MED when every MED unit has its own boiler (a stand-alone site with no combined-cycle
    steam), against the cheapest without thermal units and the cheapest with MED on CCGT steam."""
    out = []
    for dc in ("0.4", "0.5"):
        by_steam = {s: best([r for r in rows if r["steam"] in (s, "-")], BASE, dc) for s in ("boiler", "CCGT")}
        for basis in ("capital", "lifecycle"):
            b = by_steam["boiler"]
            out.append({"dc_share": dc, "basis": basis, "no_thermal_musd": b["No thermal", basis]["value"],
                        "med_boiler_musd": b["With MED", basis]["value"],
                        "med_boiler_design": b["With MED", basis]["design"],
                        "med_ccgt_musd": by_steam["CCGT"]["With MED", basis]["value"]})
    return out


def write(name: str, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    rows = feasible()
    check_base(rows)
    out = []
    for label, key, values in [("Base costs", "med_capex", (BASE["med_capex"],))] + CASES:
        for v in values:
            p = case_inputs(key, v)
            shown = v[key] if isinstance(v, dict) else v
            for dc in ("0.4", "0.5"):
                for (fam, basis), b in best(rows, p, dc).items():
                    out.append({"parameter": label, "value": shown, "dc_share": dc, "family": fam, "basis": basis,
                                "design": b["design"], "steam": b["steam"], "capital_musd": b["capital_musd"],
                                "lifecycle_musd": b["lifecycle_musd"]})
    write("cost_sensitivity.csv", out)
    sw = []
    for dc in ("0.4", "0.5"):
        for basis in ("capital", "lifecycle"):
            value, note = switching_med_capex(rows, dc, basis)
            msf_value, msf_note = switching_msf_capex(rows, dc, basis)
            sw.append({"dc_share": dc, "basis": basis, "switching_med_capex": value, "note": note,
                       "switching_msf_capex": msf_value, "msf_note": msf_note})
    write("cost_switching.csv", sw)
    write("cost_joint.csv", joint(rows))
    write("boiler_only.csv", boiler_only(rows))
    write("cost_pairs.csv", cost_pairs(rows))
    print(f"Wrote cost_sensitivity.csv ({len(out)} rows) and cost_switching.csv: "
          + "; ".join(f"{s['dc_share']} {s['basis']}: MED {s['switching_med_capex']}, MSF {s['switching_msf_capex']}"
                      for s in sw))


if __name__ == "__main__":
    main()
