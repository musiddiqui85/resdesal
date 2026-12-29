"""Pricing of designs (scripts/design_pricing.py, cost_basis_study.py, uf_sites_study.py)."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import design_pricing as dp  # noqa: E402
from cost_sensitivity import design_costs  # noqa: E402

NEED = dp.load_needs("point")  # the rule of the first version, which its results need
BOUND = dp.load_needs()
AS_SUBMITTED = {**dp.SUBMITTED, "uf_area_cost": 0.04, "uf_replacement": 0.0, "uf_replacement_normal": 0.0,
                "integration": 0.0}
# A cost basis that moves every input, so an input that price() drops would show.
MOVED = {**AS_SUBMITTED, **{k: v * 1.1 for k, v in dp.SUBMITTED.items() if v}, "carbon_price": 60.0,
         "ro_consumables": 0.06, "med_chemicals": 0.08, "msf_chemicals": 0.05, "uf_membranes": 0.01,
         "thermal_intake_share": 0.1, "life_years": 20.0}


def results(name):
    with open(ROOT / "results" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("p", (AS_SUBMITTED, MOVED), ids=("submitted", "every input moved"))
@pytest.mark.parametrize("dc", dp.DCS)
def test_price_agrees_with_the_submitted_cost_code(dc, p):
    t = dp.table(NEED, dc, areas=(1.0,))
    cap, life = dp.price(t, p)
    for i in np.random.default_rng(1).choice(cap.size, 300, replace=False):
        r = {"daf_uf_trains": t["k1"][i], "subsurface_trains": t["k2"][i], "med_units": t["m"][i],
             "msf_units": t["n"][i], "steam": "boiler" if t["boiler"][i] else "CCGT", "dc_share": dc,
             "storage_days": t["days"][i]}
        assert (cap[i], life[i]) == pytest.approx(design_costs(r, p), rel=1e-12)


@pytest.mark.parametrize("dc", dp.DCS)
def test_submitted_basis_reproduces_the_submitted_comparison(dc):
    base = {(r["family"], r["basis"]): r for r in results("assumption_sensitivity.csv")
            if r["case"] == "Base case" and float(r["dc_share"]) == dc}
    new = dp.cheapest(dp.table(NEED, dc, areas=(1.0,), storage_top=12.0), AS_SUBMITTED)
    for (fam, basis), r in new.items():
        assert r["cost_musd"] == pytest.approx(float(base[fam, f"{basis}_musd"][f"{basis}_musd"]), abs=1e-6)


@pytest.mark.parametrize("dc", dp.DCS)
def test_effective_area_reproduces_the_earlier_uf_study(dc):
    p = {**AS_SUBMITTED, "uf_area_cost": 0.10, "uf_replacement": 0.01}
    old = {(r["family"], r["basis"], int(r["subsurface_cap_trains"])): float(r[r["basis"]])
           for r in results("uf_area_best.csv") if float(r["dc_share"]) == dc and float(r["max_uf_area"]) == 1.5
           and float(r["uf_cost_share"]) == 0.10 and float(r["uf_replacement_share"]) == 0.01}
    t = dp.table(NEED, dc, areas=(1.0, 1.25, 1.5), storage_top=12.0)
    for sub in (0, 1, 2):
        for (fam, basis), r in dp.cheapest(t, p, sub, 1.5).items():
            assert r["cost_musd"] == pytest.approx(old[fam, f"{basis}_musd", sub], abs=1e-6)


def test_needs_never_rise_with_effective_area():
    for dc in dp.DCS:
        for h in dp.BLOOMS:
            for a, b in zip(dp.EFFECTIVE, dp.EFFECTIVE[1:]):
                low, high = NEED[dc, h, a], NEED[dc, h, b]
                assert all(v <= low[d] + 1e-9 for d, v in high.items())


def test_ineffective_area_is_never_bought():
    t = dp.table(NEED, 0.4, 0.0, 0.0)
    assert all(r["uf_area"] == 1.0 for r in dp.cheapest(t, dp.BASE).values())


def test_approved_base():
    """10% tie-in, and the same membrane replacement on the normal UF area as on the extra area."""
    assert dp.BASE["integration"] == 0.10
    assert dp.BASE["uf_replacement_normal"] == dp.BASE["uf_replacement"] == 0.008


def test_base_rule_is_the_lower_bound():
    """The base needs are those of robust_selection_study.py with availability as a long-run share."""
    import robust_selection_study as rs

    for key, found in rs.load_needs()["derate", "bound"].items():
        assert all(v == BOUND[key][d] for d, v in found.items())
    assert all(BOUND[k][d] >= v for k, found in NEED.items() for d, v in found.items())


def test_prices_in_2023_dollars():
    assert dp.in_2023(1.0, 2024) == pytest.approx(0.976, abs=5e-4)
    assert dp.in_2023(1.0, 2025) == pytest.approx(0.949, abs=5e-4)
    assert dp.in_2023(dp.TARIFF_2027, 2027, 0.0) == pytest.approx(0.0582, abs=5e-5)
    assert dp.PRICES_2023["power_price"] == pytest.approx(0.0560, abs=5e-5)
