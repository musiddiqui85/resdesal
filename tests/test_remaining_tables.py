"""Results that replaced the last old-basis tables (scripts/remaining_tables_study.py) and the corrected adverse case."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cost_basis_study as cb  # noqa: E402
import design_pricing as dp  # noqa: E402
import frequency_adverse_study as fa  # noqa: E402
import remaining_tables_study as rt  # noqa: E402
import round2_model as rm  # noqa: E402

OLD = {"A1": "A1 DAF+UF retrofit", "A2": "A2 Subsurface intake", "A3": "A3 Second RO site", "A4": "A4 Hybrid MED, CCGT steam",
       "A5": "A5 Hybrid MED, own boiler", "Standby MED + boiler": "Standby MED + boiler (added)", "A6": "A6 Hybrid MSF, CCGT steam",
       "A7": "A7 Hybrid MSF, own boiler"}


def load(name, **where):
    with open(ROOT / "results" / name, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]


def test_option_prices_reproduce_the_submitted_table_on_the_submitted_costs():
    p = {**dp.SUBMITTED, "integration": 0.0, "uf_area_cost": 0.0, "uf_replacement": 0.0, "uf_replacement_normal": 0.0}
    got = {r["option"]: r for r in rt.option_rows(p)}
    old = {r["measure"]: r for r in load("costs_breakeven.csv")}
    for k, name in OLD.items():
        for a, b in (("capital_per_surviving", "capex_per_surviving"), ("tstar_capital_d", "tstar_capex_d"),
                     ("lifecycle_per_surviving", "lifecycle_per_surviving"), ("tstar_lifecycle_d", "tstar_lifecycle_d")):
            assert got[k][a] == pytest.approx(float(old[name][b]), rel=1e-9), (k, a)
    for r in load("table3_sigma.csv"):
        if r["option"] != "A0":
            assert got[r["option"]]["extra_capital_musd"] == pytest.approx(float(r["extra_capex_musd"]), rel=1e-9)
    matched = {(r["msf_units_equivalent"], r["option"]): float(r["extra_capex_musd"]) for r in load("matched_thermal.csv", hazard="oil")}
    for (units, key), v in matched.items():
        tech, steam = {"A4": ("MED", "CCGT"), "A5": ("MED", "boiler"), "A6": ("MSF", "CCGT"), "A7": ("MSF", "boiler")}[key]
        assert got[f"{tech}, {units} MSF unit(s) worth, {steam}"]["extra_capital_musd"] == pytest.approx(v, rel=1e-9)


def test_written_option_prices_are_current():
    for a, b in zip(load("option_costs.csv"), rt.option_rows()):
        assert a["option"] == b["option"]
        if b["extra_capital_musd"] is not None:
            assert float(a["extra_lifecycle_musd"]) == pytest.approx(b["extra_lifecycle_musd"], rel=1e-9)


def test_pairs_with_one_real_change_agree_with_the_single_cases():
    single = {(r["case"], r["dc_share"], r["short_recovery"], r["basis"], r["family"]): float(r["cost_musd"])
              for r in load("main_cases.csv", subsurface_cap_trains="0")}
    seen = 0
    for r in load("pairs_round2.csv", kind="event and cost", change_1="Base case"):
        for col, fam in (("no_thermal_musd", dp.FAMILIES[0]), ("with_med_musd", dp.FAMILIES[1])):
            assert float(r[col]) == pytest.approx(single[r["change_2"], r["dc_share"], r["short_recovery"], r["basis"], fam], abs=1e-6)
            seen += 1
    assert seen > 1000


def test_limits_are_zeros_of_the_margin():
    rows = [r for r in load("cost_limits.csv", range="sourced", dc_share="0.4", short_recovery="all") if r["switching_value"]]
    assert len({r["input"] for r in load("cost_limits.csv", range="sourced")}) == len(cb.draw_ranges()) == 24
    s, keys = rt.sized(0.4, 1.0), {k[0]: k for k, *_ in cb.draw_ranges()}
    for r in rows:
        nt, med = rt.costs(s, {**dp.BASE, **{k: float(r["switching_value"]) for k in keys[r["input"]]}})[r["basis"]]
        assert med - nt == pytest.approx(0.0, abs=0.05), r["input"]


def test_two_limits_on_one_path_use_the_tighter_one():
    D, one = np.array([[10, 0, 5, 0, 0]], dtype=float), np.ones(1)
    c = {**fa.START, "ro": 0.4, "thermal": 0.6}
    # an intake at 80% is no limit for processes that run at 40 and 60%
    assert fa.adverse_need(D, one, 0.4, {**c, "intake": 0.8}) == pytest.approx(fa.adverse_need(D, one, 0.4, c))
    # and it is the limit when they could run in full
    full = {**fa.START, "ro": 1.0, "thermal": 1.0, "intake": 0.5}
    assert fa.adverse_need(D, one, 0.4, full) == pytest.approx(fa.adverse_need(D, one, 0.4, {**full, "ro": 0.5, "thermal": 0.5, "intake": 1.0}))


def test_written_adverse_results_are_current():
    c = dict(fa.START)
    for _, change in fa.STEPS:
        c |= change
    fixed = {(str(d["dc"]), d["short"], d["family"], d["chosen_on"]): d for d in rm.base_designs()}
    for r in load("adverse_steps.csv", case=fa.STEPS[-1][0], daf_uf_output="0.1"):
        d = fixed[r["dc_share"], r["short_recovery"], r["family"], r["chosen_on"]]
        need = fa.adverse_need([d["design"]], np.array([d["uf_area"]]), d["dc"], {**c, "ro": 0.1})[0]
        assert float(r["storage_needed_days"]) == pytest.approx(float(need), abs=1e-9)
