"""Consistency of the result files with each other and with the model."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import design_pricing as dp  # noqa: E402
import frequency_adverse_study as fa  # noqa: E402
import knowledge_study as ks  # noqa: E402
import round2_model as rm  # noqa: E402

KEY = ("dc_share", "short_recovery", "family", "basis")


def load(name, **where):
    with open(ROOT / "results" / name, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]


def costs(rows, *extra):
    return {tuple(r[k] for k in (*KEY, *extra)): float(r["cost_musd"]) for r in rows if r["cost_musd"]}


@pytest.fixture(scope="module")
def base():
    return {k: v for k, v in costs(load("main_base.csv", target="0.99", subsurface_cap_trains="0")).items() if k[2] in dp.FAMILIES[:2]}


@pytest.mark.parametrize("name, where", [
    ("storage_steps_best.csv", dict(step="0.1 day", subsurface_cap_trains="0")),
    ("med_units_best.csv", dict(med_unit_m3d="29630.0", availability="long-run share")),
    ("main_fronts.csv", dict(target="0.99", subsurface_cap_trains="0")),
    ("main_cases.csv", dict(case="Base case", subsurface_cap_trains="0")),
    ("event_cases_best.csv", dict(case="Base case")),
    ("frequency_designs.csv", dict(hazards="all three")),
])
def test_every_study_starts_from_the_same_base(base, name, where):
    got = costs(load(name, **where))
    for k, v in base.items():
        assert got[k] == pytest.approx(v, abs=1e-6), k


def test_half_day_steps_reproduce_run_1():
    names = {f"Severe full, short {'full' if s == 'all' else s}": s for s in rm.SHORT}
    old = {(r["dc_share"], names[r["response"]], r["family"], r["basis"]): float(r["cost_musd"])
           for r in load("uf_sites_best.csv", case="Base costs", subsurface_cap_trains="0")
           if r["response"] in names and r["family"] in dp.FAMILIES[:2]}
    new = costs(load("storage_steps_best.csv", step="0.5 day (submitted)", subsurface_cap_trains="0"))
    assert len(old) == 24
    for k, v in old.items():
        assert new[k] == pytest.approx(v, abs=1e-6), k


def test_uf_map_passes_through_the_base_case(base):
    rows = load("main_ufmap.csv", subsurface_cap_trains="0")
    at = {(r["dc_share"], r["uf_effect"], r["basis"], r["uf_area_cost"]): (float(r["no_thermal_musd"]), float(r["with_med_musd"])) for r in rows}
    for (dc, short, family, basis), v in base.items():
        if family == dp.FAMILIES[0]:
            low, high = (at[dc, str(rm.SHORT[short]), basis, c] for c in ("0.08", "0.1"))
            med = base[dc, short, dp.FAMILIES[1], basis]
            assert low[0] - 1e-6 <= v <= high[0] + 1e-6
            assert low[1] - 1e-6 <= med <= high[1] + 1e-6


def test_finer_storage_never_costs_more_than_half_day_steps():
    half = costs(load("storage_steps_best.csv", step="0.5 day (submitted)"), "subsurface_cap_trains")
    for step in ("0.25 day", "continuous"):
        for k, v in costs(load("storage_steps_best.csv", step=step), "subsurface_cap_trains").items():
            assert v <= half[k] + 1e-6


def test_worse_events_never_cost_less(base):
    rows = load("event_cases_best.csv")
    better = {"At least 90% full at onset", "At least 70% full at onset", "Always full at onset", "Filled for 7 days after a bloom warning",
              "Filled for 14 days after a bloom warning", "Dead storage 17.5%, 74 to 100% full"}
    for r in rows:
        diff = float(r["cost_musd"]) - base[tuple(r[k] for k in KEY)]
        if r["case"] not in better:
            assert diff >= -1e-6, r["case"]
        elif "Dead" not in r["case"]:
            assert diff <= 1e-6, r["case"]


def test_base_designs_meet_the_target_when_held_fixed():
    for r in load("event_cases_fixed.csv", case="Base case"):
        assert float(r["coverage_lowest"]) >= rm.STRICT - 1e-9
        assert float(r["extra_storage_days"]) == pytest.approx(0.0, abs=1e-6)


def test_severe_blooms_do_not_set_the_design():
    a, b = (costs(load("frequency_designs.csv", hazards=h)) for h in ("all three", "without severe blooms"))
    assert a == pytest.approx(b)


def test_adverse_event_without_extras_is_the_closed_form():
    D = rm.design_array(sub_max=0, msf_max=0)[::7]
    c = {**fa.START, "ro": 0.2, "thermal": 0.8}
    x = {"duration": np.array([12.0]), "recovery": np.array([3.0]), "restart_fraction": np.array([0.5]), "derate": np.array([30.0]),
         "fill": np.array([0.75]), "daf_uf": np.array([0.2]), "med_process": np.array([0.8]), "msf_process": np.array([0.8])}
    got = fa.adverse_need(D, np.ones(len(D)), 0.4, c)
    np.testing.assert_allclose(got, rm.need_ratio(D, 0.4, x, "short_bloom", (1.0,))[:, 0], atol=1e-8)


def test_response_sets_span_the_ranges_and_counts_agree():
    S = ks.sets()
    low, high = np.array(list(ks.RANGES.values())).T
    assert (S >= low).all() and (S <= high).all()
    assert np.allclose(np.sort(np.floor((S - low) / (high - low) * len(S)), axis=0), np.arange(len(S))[:, None])
    bands = load("knowledge_bands.csv")
    for r in load("knowledge_fixed.csv"):
        same = [b for b in bands if all(b[k] == r[k] for k in ("dc_share", "short_recovery", "family", "chosen_on", "uf_area", "storage_days"))]
        assert sum(int(b["sets"]) for b in same) == len(S)
        assert sum(int(b["sets_met"]) for b in same) == int(r["sets_met"])
        if r["short_recovery"] == "any":
            assert int(r["sets_met"]) == len(S)


def test_refill_and_clustering_only_add_shortage():
    rows = [r for r in load("frequency_annual.csv") if r["target"]]
    assert rows
    for r in rows:
        a, b, c = (float(r[k]) for k in ("unserved_m3_per_year", "unserved_m3_per_year_refill", "unserved_m3_per_year_refill_clustered"))
        assert 0 <= a <= b <= c
        assert 0 < float(r["chance_next_event_before_refill"]) < float(r["chance_next_event_before_refill_clustered"]) < 1


def test_switch_point_falls_with_more_subsurface_intake():
    rows = load("main_threshold.csv", costs="Base costs")
    at = {tuple(r[k] for k in ("dc_share", "thermal_output", "short_recovery", "basis", "subsurface_cap_trains")): float(r["med_cheaper_up_to"])
          for r in rows if r["med_cheaper_up_to"]}
    assert {k[-1] for k in at} == {"0", "1", "2"}
    for k, v in at.items():
        if k[-1] != "0" and k[1] in ("0.9", "1.0") and k[3] == "capital":
            assert v <= at[*k[:-1], "0"] + 1e-9, k
