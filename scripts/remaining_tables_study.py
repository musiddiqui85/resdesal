"""Fixed options, cost limits, pairs of changes and stress cases on the revised cost basis and base site.

    PYTHONPATH=src python scripts/remaining_tables_study.py [options] [limits] [pairs] [stress]

options: option_costs.csv, extra cost, cost per surviving m³/d and break-even length of the fixed options (main-text Table 4 and
Fig. 5, Tables S5 and S13). limits: cost_limits.csv, the value of each cost input at which the cheaper family changes (Table S23), and
cost_joint_round2.csv, MED capital and steam penalty together (Table S15). pairs: pairs_round2.csv, two changes at a time (Table S19).
stress: stress_round2.csv, the long severe bloom and the long oil closure for the base designs (Table S7).

Coverage and prices come from round2_model and design_pricing, so nothing here defines a new model. Designs are those of the base site
(no subsurface intake), without thermal units or with MED.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_basis_study as cb  # noqa: E402
import design_pricing as dp  # noqa: E402
import main_comparison_study as mc  # noqa: E402
import round2_model as rm  # noqa: E402
from assumption_study import CASES as COVERAGE_CASES, STRESS, write  # noqa: E402
from cost_sensitivity import JOINT_MED, JOINT_PENALTY  # noqa: E402
from pair_study import PAIR_COVERAGE  # noqa: E402
from run_studies import SHARE, P  # noqa: E402

from resdesal import economics as ec  # noqa: E402
from resdesal.architectures import A_MED, A_MSF, A_RO  # noqa: E402

MSF_UNITS = (1, 2, 3)  # matched capacity, in MSF units (Table S13)
FAMS = dp.FAMILIES[:2]
WORKERS = 8


# --- Fixed options ---------------------------------------------------------------------------------------------------

def _row(k1=0.0, k2=0.0, m=0.0, n=0.0, k3=0.0, boiler=False) -> dict:
    """One plant with the existing tanks, in the column format of round2_model.price."""
    a = lambda v: np.array([float(v)])  # noqa: E731
    return {"o": a(1), "k1": a(k1), "k2": a(k2), "m": a(m), "n": a(n), "k3": a(k3), "days": a(P.storage / P.critical_demand),
            "boiler": a(boiler), "dc": 0.4}


def option_rows(p: dict = dp.BASE) -> list[dict]:
    trains = {k: SHARE[k] * P.capacity / P.train_capacity for k in ("A1", "A2", "A3")}
    med, msf = SHARE["A4"] * P.capacity / P.med_unit_capacity, SHARE["A6"] * P.capacity / P.msf_unit_capacity
    # design, capacity installed (m³/d), availability x survival in a severe bloom at base values (main-text Table 3)
    single = {"A1": (dict(k1=trains["A1"]), SHARE["A1"], A_RO * 0.8), "A2": (dict(k2=trains["A2"]), SHARE["A2"], A_RO),
              "A3": (dict(k3=trains["A3"]), SHARE["A3"], A_RO * 0.3),  # expected output, the site escapes with probability 0.3
              "A4": (dict(m=med), SHARE["A4"], A_MED), "A5": (dict(m=med, boiler=True), SHARE["A5"], A_MED),
              "A6": (dict(n=msf), SHARE["A6"], A_MSF), "A7": (dict(n=msf, boiler=True), SHARE["A7"], A_MSF)}
    both = {"A1+A2": dict(k1=trains["A1"], k2=trains["A2"]), "A2+A5": dict(k2=trains["A2"], m=med, boiler=True),
            "A2+A7": dict(k2=trains["A2"], n=msf, boiler=True)}
    store = p["storage_capex"], p["storage_capex"] * (1.0 + p["storage_om"] * ec.annuity_factor(p["rate"], p["life_years"]))
    out = []

    def add(name, cap, life, surviving=None):
        r = {"option": name, "extra_capital_musd": cap / 1e6, "extra_lifecycle_musd": life / 1e6}
        if surviving:
            r |= {"capital_per_surviving": cap / surviving, "tstar_capital_d": cap / surviving / store[0],
                  "lifecycle_per_surviving": life / surviving, "tstar_lifecycle_d": life / surviving / store[1]}
        out.append(r)

    for name, (d, share, kept) in single.items():
        cap, life = (float(v[0]) * 1e6 for v in rm.price(_row(**d), p))
        add(name, cap, life, share * P.capacity * kept)
    capex = p["med_capex"] * (1.0 + p["integration"]) + ec.boiler_capex("med", p["boiler_eff"], p["boiler_usd_per_kw"])
    add("Standby MED + boiler", capex, capex * (1.0 + ec.LAYUP * ec.annuity_factor(p["rate"], p["life_years"])), A_MED)
    out[-1]["extra_capital_musd"] = out[-1]["extra_lifecycle_musd"] = None  # priced per m³/d only
    for name, d in both.items():
        add(name, *(float(v[0]) * 1e6 for v in rm.price(_row(**d), p)))
    for units in MSF_UNITS:
        same = units * P.msf_unit_capacity / P.med_unit_capacity
        for tech, d in (("MED", dict(m=same)), ("MSF", dict(n=units))):
            for boiler in (False, True):
                cap, life = (float(v[0]) * 1e6 for v in rm.price(_row(**d, boiler=boiler), p))
                add(f"{tech}, {units} MSF unit(s) worth, {'boiler' if boiler else 'CCGT'}", cap, life)
    return out


# --- Shared sizing ------------------------------------------------------------------------------------------------------

def sized(dc: float, eta: float, name: str = "Base case") -> dict:
    kw = dict(COVERAGE_CASES)[name]
    x = rm.cached_draws(dc, items=tuple((k, v) for k, v in kw.items() if k in mc.DRAW_KEYS))
    p = rm.params(ro_delay=kw["daf_delay"]) if "daf_delay" in kw else None
    return rm.size(rm.table(dc, rm.design_array(sub_max=0, msf_max=0), x, eta, p=p, shape=kw.get("shape", "plateau")))


def costs(s: dict, p: dict, steam=None) -> dict:
    """{basis: (cost without thermal units, cost with MED)}, None where no design meets the target"""
    return rm.pairs(rm.cheapest(s, p, 0, steam=steam, families=FAMS))


# --- Limits of single inputs, and two inputs on a grid -------------------------------------------------------------------

# Wider search than the sourced ranges for the inputs whose limits the text quotes.
WIDE = {"med_capex": (1_449.0, 6_000.0), "steam_penalty": (0.0, 40.0), "steam_power_price": (0.0, 0.2), "integration": (0.0, 2.0),
        "storage_capex": (50.0, 400.0)}


def _limits(args) -> tuple[list, list]:
    dc, short, eta = args
    s, limits, joint = sized(dc, eta), [], []
    ranges = [("sourced", keys, lo, hi) for keys, lo, _, hi, _ in cb.draw_ranges()] + [("wide", (k,), *v) for k, v in WIDE.items()]
    for kind, keys, lo, hi in ranges:
        def gap(v):
            c = costs(s, {**dp.BASE, **{k: float(v) for k in keys}})
            return np.array([c[b][1] - c[b][0] for b in dp.BASES])
        grid = np.linspace(lo, hi, 21)
        g = np.array([gap(v) for v in grid])
        for j, basis in enumerate(dp.BASES):
            row = {"range": kind, "input": keys[0], "dc_share": dc, "short_recovery": short, "basis": basis, "low": lo, "base": dp.BASE[keys[0]],
                   "high": hi, "margin_at_low": g[0, j], "margin_at_high": g[-1, j]}
            turns = np.flatnonzero((g[:-1, j] < 0) != (g[1:, j] < 0))
            if not turns.size:
                limits.append({**row, "switching_value": None, "note": "MED cheaper over the range" if g[0, j] < 0 else "MED dearer over the range"})
            for i in turns:
                a, b, below = grid[i], grid[i + 1], g[i, j] < 0
                while b - a > 1e-5 * (hi - lo):
                    mid = 0.5 * (a + b)
                    a, b = (mid, b) if (gap(mid)[j] < 0) == below else (a, mid)
                limits.append({**row, "switching_value": 0.5 * (a + b), "note": "MED cheaper below" if below else "MED cheaper above"})
    for capex in JOINT_MED:
        for steam in JOINT_PENALTY:
            for basis, (nt, med) in costs(s, {**dp.BASE, "med_capex": capex, "steam_penalty": steam}).items():
                joint.append({"dc_share": dc, "short_recovery": short, "med_capex": capex, "steam_penalty": steam, "basis": basis,
                              "no_thermal_musd": nt, "with_med_musd": med, "margin_musd": med - nt})
    for name, ch in (("With the 10% tie-in", {}), ("Without a tie-in", {"integration": 0.0})):
        for basis, (nt, med) in costs(s, {**dp.BASE, **ch}, steam="boiler").items():
            joint.append({"dc_share": dc, "short_recovery": short, "med_capex": "own boiler", "steam_penalty": name, "basis": basis,
                          "no_thermal_musd": nt, "with_med_musd": med, "margin_musd": med - nt})
    return limits, joint


# --- Pairs of changes ----------------------------------------------------------------------------------------------------

def _pairs(args) -> list[dict]:
    dc, short, eta, name = args
    s, out = sized(dc, eta, name), []
    cases = [(label, ch, steam) for label, ch, steam in mc.cost_cases()]

    def add(kind, a, b, p, steam):
        for basis, (nt, med) in costs(s, p, steam).items():
            out.append({"kind": kind, "change_1": a, "change_2": b, "dc_share": dc, "short_recovery": short, "basis": basis,
                        "no_thermal_musd": nt, "with_med_musd": med, "margin_musd": med - nt if None not in (nt, med) else None})

    for label, ch, steam in cases:
        add("event and cost", name, label, cb.inputs(ch), steam)
    if name == "Base case":
        for (a, ca, sa), (b, cbb, sb) in combinations(cases, 2):
            if not set(ca) & set(cbb) and not (sa and sb):
                add("two costs", a, b, cb.inputs({**ca, **cbb}), sa or sb)
    return out


# --- Stress cases of single hazards -----------------------------------------------------------------------------------------

def stress() -> list[dict]:
    """The long severe bloom and the long oil closure of Table S7. The mixed short bloom is the combined adverse case."""
    out = []
    for name, hazard, v in STRESS:
        if hazard == "short_bloom":
            continue
        for d in rm.base_designs():
            x = {"restart_fraction": 1.0, "derate": 0.0, **v}
            x = {k: np.array([float(u)]) for k, u in x.items()}
            if "daf_uf" in x:
                x = rm.with_area(x, rm.area_factor(d, hazard))
            need = float(rm.draw_ratios(d["design"], d["dc"], x, hazard)[0])
            out.append({"case": name, **rm.label(d), "storage_needed_days": need, "unserved_days": max(need - d["days"], 0.0) * v["fill"]})
    return out


def main(parts: list[str]) -> None:
    parts = parts or ["options", "limits", "pairs", "stress"]
    jobs = [(dc, short, eta) for dc in dp.DCS for short, eta in rm.SHORT.items()]
    t0 = time.time()
    if "options" in parts:
        write("option_costs.csv", option_rows())
    if "stress" in parts:
        write("stress_round2.csv", stress())
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        got = pool.map(_limits, jobs) if "limits" in parts else ()
        pairs = pool.map(_pairs, [(*j, name) for name in PAIR_COVERAGE for j in jobs]) if "pairs" in parts else ()
        got, pairs = list(got), [r for part in pairs for r in part]
    if got:
        write("cost_limits.csv", [r for a, _ in got for r in a])
        write("cost_joint_round2.csv", [r for _, b in got for r in b])
    if pairs:
        write("pairs_round2.csv", pairs)
    print(f"done in {time.time() - t0:.0f} s, {len(pairs)} pairs")


if __name__ == "__main__":
    main(sys.argv[1:])
