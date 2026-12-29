"""Checks of scripts/round2_model.py against the original coverage code and the time-stepping simulator of Section S13."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import design_pricing as dp  # noqa: E402
import round2_model as rm  # noqa: E402
from assumption_study import draws_for, need_days, option  # noqa: E402

from resdesal.architectures import HAZARDS  # noqa: E402
from resdesal.montecarlo import evaluate  # noqa: E402
from resdesal.waterbalance import simulate  # noqa: E402

DESIGNS = np.array([(0, 0, 0, 0, 0), (16, 0, 0, 0, 0), (10, 0, 5, 0, 0), (8, 2, 3, 0, 0), (9, 1, 0, 1, 0), (4, 0, 2, 2, 0)],
                   dtype=float)


@pytest.mark.parametrize("dc", dp.DCS)
def test_same_needs_as_the_saved_file(dc):
    """Every design of results/design_needs.csv, both selection rules, normal and enlarged UF area."""
    point, bound = dp.load_needs("point"), dp.load_needs("bound")
    x = rm.cached_draws(dc)
    for h, e in (("severe_bloom", 1.0), ("short_bloom", 1.0), ("short_bloom", 1.5), ("oil", 1.0)):
        keys = list(point[dc, h, e])
        D = np.array([(*k, 0) for k in keys], dtype=float)
        got = rm.need_ratio(D, dc, rm.with_area(x[h], e), h, (0.99, rm.STRICT))
        want = np.array([(point[dc, h, e][k], bound[dc, h, e][k]) for k in keys])
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("shape", ["plateau", "rising"])
def test_closed_form_matches_evaluate_with_a_second_site(shape):
    D = np.array([(6, 1, 2, 0, 2), (8, 0, 0, 0, 4)], dtype=float)
    for h, x in draws_for(0.4, 5_000).items():
        for d, got in zip(D, rm.need_ratio(D, 0.4, x, h, (0.95, 0.99), shape)):
            peak = evaluate(option(*(int(v) for v in d)), HAZARDS[h], x, shape=shape).shortfall
            np.testing.assert_allclose(got, [need_days(peak, x["fill"], t) for t in (0.95, 0.99)], rtol=1e-9)


@pytest.mark.parametrize("dc", dp.DCS)
def test_profile_without_changes_is_the_closed_form(dc):
    for h, x in draws_for(dc, 20_000).items():
        a = rm.need_ratio(DESIGNS, dc, x, h, (0.9, 0.99))
        b = rm.profile_ratio(DESIGNS, dc, x, h, rm.params(), (0.9, 0.99))
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8)


def test_table_and_prices_match_design_pricing():
    """Same cheapest designs as the pricing code with half-day steps."""
    need = dp.load_needs("bound")
    for dc in dp.DCS:
        for eta in (0.0, 1.0):
            old = dp.cheapest(dp.table(need, dc, 1.0, eta, rm.AREAS), dp.BASE, sub=2)
            s = rm.size(rm.table(dc, rm.design_array(), rm.cached_draws(dc), eta), step=0.5)
            new = rm.cheapest(s, dp.BASE, sub=2, families=dp.FAMILIES)
            assert old.keys() == new.keys()
            for k in old:
                assert new[k]["cost_musd"] == pytest.approx(old[k]["cost_musd"], abs=1e-6), k


# --- Event cases against the time-stepping simulator -------------------------------------------------------------------

DT = 0.0025
CASES = {
    "hold": dict(hold=2.0), "falling": dict(fall_ro=0.5, fall_th=0.5), "failed restarts": dict(fails=2, fail_up=1.5, fail_down=2.0),
    "second pulse": dict(pulse=0.5, pulse_gap=7.0), "late demand cut": dict(late=2.0), "higher demand": dict(demand=0.1),
    "daily cycle": dict(cycle=0.3), "warning": dict(warn=7.0), "dead storage": dict(dead=0.175),
    "together": dict(hold=1.0, fall_ro=0.5, fails=1, fail_up=1.0, fail_down=2.0, pulse=0.5, pulse_gap=5.0, late=1.0, demand=0.05,
                     dead=0.1),
}


def series(T, start, low, normal, rec, frac, derate, p, normal_demand):
    """Supply and demand of one draw at the midpoints of DT steps, written independently of the kernel."""
    parts = []  # (length, function of the time inside the part)

    def outage(L):
        parts.append((L, lambda u: start + (low - start) * u / L))
        if p.get("hold"):
            parts.append((p["hold"], lambda u: np.full_like(u, low)))

    def recovery(length):
        def rate(u):
            up = np.minimum(u / rec, 1.0) * frac * (normal - low) + low
            return np.where((u > rec) & (u > derate), normal, up)
        parts.append((length, rate))

    outage(T)
    for _ in range(int(p.get("fails", 0))):
        recovery(p["fail_up"])
        parts.append((p["fail_down"], lambda u: np.full_like(u, low)))
    if p.get("pulse"):
        recovery(rec + p["pulse_gap"])
        outage(p["pulse"] * T)
    recovery(max(rec, derate) + 5.0)
    ends = np.cumsum([L for L, _ in parts])
    t = (np.arange(int(round(ends[-1] / DT))) + 0.5) * DT
    supply = np.zeros_like(t)
    for (L, f), end in zip(parts, ends):
        k = (t > end - L) & (t <= end)
        supply[k] = f(t[k] - (end - L))
    demand = np.full_like(t, 1.0 + p.get("demand", 0.0)) + p.get("cycle", 0.0) * np.sin(2 * np.pi * t)
    demand[t < p.get("late", 0.0)] += normal_demand - 1.0
    return supply, demand


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("hazard", ["short_bloom", "oil"])
def test_event_cases_against_the_simulator(name, hazard):
    """With the storage of the kernel the simulated tanks just last. With 3% less they run dry."""
    p, dc = CASES[name], 0.4
    x = {k: v[:12] for k, v in draws_for(dc, 200, seed=5)[hazard].items()}
    design = np.array([(10, 1, 3, 0, 0)], dtype=float)
    part, normal = rm.shares(design, dc)
    f = rm.factors(x, hazard)
    nd = rm.P.normal_demand / (dc * rm.P.capacity)
    for j in range(12):
        one = {k: v[j:j + 1] for k, v in x.items()}
        b = rm.profile_ratio(design, dc, one, hazard, rm.params(**p), (1.0,))[0, 0]
        ro, th, sub = part[0, 0] * f[0, j], part[0, 2] * f[2, j], part[0, 1] * f[1, j]
        low = sub + ro * (1 - p.get("fall_ro", 0.0)) + th * (1 - p.get("fall_th", 0.0))
        supply, demand = series(x["duration"][j], sub + ro + th, low, normal[0], x["recovery"][j], x["restart_fraction"][j],
                                x["derate"][j], p, nd)

        def unserved(days):
            usable = days * (1 - p.get("dead", 0.0))
            gain = 0.0 if hazard == "oil" else p.get("warn", 0.0) * max(normal[0] - nd, 0.0)
            level = min(days * (x["fill"][j] - p.get("dead", 0.0)) + gain, usable)
            return simulate(supply, demand, dt=DT, s0=level, s_max=usable).unserved()

        if b == 0.0:
            continue
        assert unserved(b * 1.005 + 0.01) < 1e-9
        loose = p.get("cycle", 0.0) / np.pi  # the daily cycle is covered by an upper bound
        less = b * 0.97 - 0.01 - 2.2 * loose
        if less * (x["fill"][j] - p.get("dead", 0.0)) > 0.0:
            assert unserved(less) > 0.0


@pytest.mark.parametrize("dc", dp.DCS)
def test_tabulated_needs_match_the_kernel(dc):
    D = rm.design_array(sub_max=0, mixed=False)
    rng = np.random.default_rng(1)
    for h in ("severe_bloom", "short_bloom"):
        x = rm.cached_draws(dc)[h]
        n = x["duration"].size
        table = rm.FixedNeeds(D, dc, x)
        for ro, th in [(0.1, 0.8), (0.8, 1.0), *rng.uniform((0.1, 0.5), (0.9, 1.0), (6, 2))]:
            y = {**x, "daf_uf": np.full(n, ro), "med_process": np.full(n, th), "msf_process": np.full(n, th)}
            np.testing.assert_allclose(table(ro, th), rm.need_ratio(D, dc, y, h)[:, 0], atol=0.005)


def test_start_up_delay_matches_evaluate():
    for h, x in draws_for(0.4, 5_000).items():
        for d in ((8, 1, 2), (12, 0, 0)):
            peak = evaluate(option(*d, daf_delay=1.0), HAZARDS[h], x).shortfall
            got = rm.profile_ratio(np.array([(*d, 0, 0)], float), 0.4, x, h, rm.params(ro_delay=1.0), (0.99,))[0, 0]
            assert got == pytest.approx(need_days(peak, x["fill"]), rel=1e-9)


def test_discharge_limit():
    """In an oil closure without a subsurface intake the tanks must supply all of the critical demand."""
    x = draws_for(0.4, 2_000)["oil"]
    open_only, with_sub = np.array([(10, 0, 5, 0, 0)], float), np.array([(10, 2, 3, 0, 0)], float)
    assert np.isinf(rm.profile_ratio(open_only, 0.4, x, "oil", rm.params(discharge=0.99))[0, 0])
    a = rm.profile_ratio(open_only, 0.4, x, "oil", rm.params(discharge=1.0))
    assert a == pytest.approx(rm.need_ratio(open_only, 0.4, x, "oil"))
    assert np.isfinite(rm.profile_ratio(with_sub, 0.4, x, "oil", rm.params(discharge=0.85))[0, 0])
