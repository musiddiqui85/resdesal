"""Selection with unit outages and on the lower confidence bound (scripts/robust_selection_study.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import design_pricing as dp  # noqa: E402
import robust_selection_study as rs  # noqa: E402

NEED = rs.load_needs()


def test_exact_interval():
    # Clopper-Pearson, checked against the closed forms at the ends and scipy's own exact interval.
    from scipy.stats import binomtest

    assert rs.interval(100, 100) == pytest.approx((0.025 ** 0.01, 1.0))
    ci = binomtest(990, 1000).proportion_ci(0.95, "exact")
    assert rs.interval(990, 1000) == pytest.approx((ci.low, ci.high))


def test_bound_target_is_the_smallest_count_that_qualifies():
    n = rs.N_DRAWS
    k = round(rs.bound_target(n) * n)
    assert rs.interval(k, n)[0] >= 0.99 > rs.interval(k - 1, n)[0]


def test_long_run_share_reproduces_the_needs_of_run_1():
    base = dp.load_needs("point")
    for key, found in NEED["derate", "point"].items():
        assert all(v == base[key][d] for d, v in found.items())


def test_bound_and_whole_event_never_need_less_storage():
    for mode in rs.MODES:
        for key, found in NEED[mode, "point"].items():
            assert all(NEED[mode, "bound"][key][d] >= v for d, v in found.items())
    for key, found in NEED["repair", "point"].items():
        assert all(NEED["whole_event", "point"][key][d] >= v - 1e-9 for d, v in found.items())


def test_needs_never_rise_with_uf_area_under_outages():
    areas = sorted(e for dc, h, e in NEED["whole_event", "point"] if dc == 0.4 and h == "short_bloom")
    for a, b in zip(areas, areas[1:]):
        low, high = (NEED["whole_event", "point"][0.4, "short_bloom", e] for e in (a, b))
        assert all(v <= low[d] + 1e-9 for d, v in high.items())


def test_fresh_draws_are_not_the_selection_draws():
    assert rs.FRESH_STATE_SEED != rs.STATE_SEED
    a, b = rs.draws_for(0.4, 1000)["oil"]["fill"], rs.draws_for(0.4, 1000, seed=rs.HOLDOUT_SEED)["oil"]["fill"]
    assert not np.any(a == b)
