"""UF area as a design variable (scripts/uf_area_study.py)."""

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import uf_area_study as uf  # noqa: E402
from assumption_study import draws_for, needs  # noqa: E402


def rows(name):
    with open(ROOT / "results" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


BEST = {(float(r["dc_share"]), float(r["uf_cost_share"]), float(r["uf_replacement_share"]), float(r["max_uf_area"]),
         int(r["subsurface_cap_trains"]), r["family"], r["basis"]): r for r in rows("uf_area_best.csv")}


@pytest.mark.parametrize("dc", uf.DCS)
@pytest.mark.parametrize("basis", uf.BASES)
def test_normal_area_reproduces_the_main_comparison(dc, basis):
    base = {(float(r["dc_share"]), r["family"], r["basis"]): r for r in rows("assumption_sensitivity.csv")
            if r["case"] == "Base case"}
    for fam in ("No thermal", "With MED", "With MSF"):
        new = BEST[dc, 0.04, 0.0, 1.0, 2, fam, basis]
        assert float(new[basis]) == pytest.approx(float(base[dc, fam, basis][basis]), abs=1e-6)


def test_doubled_area_is_never_better_than_a_free_choice_up_to_two():
    doubled = [r for r in rows("assumption_sensitivity.csv") if r["case"] == "UF area doubled"]
    for r in doubled:
        free = BEST[float(r["dc_share"]), 0.04, 0.0, 2.0, 2, r["family"], r["basis"]]
        assert float(free[r["basis"]]) <= float(r[r["basis"]]) + 1e-6


def test_cost_never_falls_with_uf_price_or_a_tighter_limit():
    for (dc, g, r, top, sub, fam, basis), row in BEST.items():
        for other in ((dc, round(g + 0.02, 2), r, top, sub, fam, basis), (dc, g, 0.01, top, sub, fam, basis)):
            if other in BEST:
                assert float(BEST[other][basis]) >= float(row[basis]) - 1e-9
        for smaller in uf.MAX_OVERSIZE:
            key = (dc, g, r, smaller, sub, fam, basis)
            if smaller < top and key in BEST:
                assert float(BEST[key][basis]) >= float(row[basis]) - 1e-9


def test_uf_area_does_not_change_the_oil_case():
    designs = [(14, 2, 0, 0, 0), (8, 2, 3, 0, 0)]
    one = needs(0.4, draws_for(0.4, 2000), designs, hazards=("oil",))
    three = needs(0.4, draws_for(0.4, 2000, uf_oversize=3.0), designs, hazards=("oil",))
    assert one == three
