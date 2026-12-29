"""Storage steps and thermal unit sizes (Section S27).

    PYTHONPATH=src python scripts/storage_unit_study.py [steps] [draws] [med] [msf]

Selection on the lower end of the 95% interval of coverage, UF area up to 1.75x, up to 20 days of storage. Writes:

- results/storage_steps_best.csv: cheapest designs with storage in steps of 1, 0.5, 0.25 and 0.1 days and continuous.
- results/storage_steps_draws.csv: share of 10,000 cost draws in which designs with MED are cheaper, per step.
- results/msf_units_best.csv: cheapest designs with MSF units of 92,600, 46,300 and 30,000 m³/d.
- results/med_units_best.csv: cheapest designs with MED units of other sizes, with
  availability as a long-run share and with units down for the whole event. Cost per m³/d does not change with size.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_basis_study as cb  # noqa: E402
import design_pricing as dp  # noqa: E402
import round2_model as rm  # noqa: E402
from run_studies import P  # noqa: E402
from unit_states import STATE_SEED  # noqa: E402

from resdesal.architectures import A_MED, A_MSF, A_RO  # noqa: E402

STEPS = {"1 day": 1.0, "0.5 day (submitted)": 0.5, "0.25 day": 0.25, "0.1 day": 0.1, "continuous": 0.0}
# MED-TVC units in service range from about 24,000 to 91,200 m³/d (Shoaiba). 15,000 is a small unit for comparison.
MED_UNITS = (15_000.0, 24_500.0, P.med_unit_capacity, 38_000.0, 45_000.0, 68_190.0, 91_200.0)
SITES = (0, 1, 2)


def steps() -> list[dict]:
    out = []
    for dc in dp.DCS:
        for short, eta in rm.SHORT.items():
            t = rm.table(dc, rm.design_array(), rm.cached_draws(dc), eta)
            for name, step in STEPS.items():
                s = rm.size(t, step)
                for sub in SITES:
                    for (fam, basis), r in rm.cheapest(s, dp.BASE, sub).items():
                        out.append({"step": name, "dc_share": dc, "short_recovery": short, "subsurface_cap_trains": sub,
                                    "family": fam, "basis": basis, **r})
    return out


# --- Cost draws --------------------------------------------------------------------------------------------------------

def draw_table(s: dict, sub: int) -> dict:
    """Rows of ``s`` that can be the cheapest: no MSF, within the intake cap. Of designs that differ only in UF area
    and storage, one that needs both more area and more storage than another is never cheaper, so it is dropped."""
    keep = (s["n"] == 0) & (s["k2"] <= sub) & (s["k3"] == 0)
    idx = np.flatnonzero(keep)
    order = idx[np.lexsort((s["days"][idx], s["o"][idx], s["boiler"][idx], s["m"][idx], s["k2"][idx], s["k1"][idx]))]
    chosen, last, low = [], None, np.inf
    for i in order:
        key = (s["k1"][i], s["k2"][i], s["m"][i], s["boiler"][i])
        if key != last:
            last, low = key, np.inf
        if s["days"][i] < low - 1e-12:
            chosen.append(i)
            low = s["days"][i]
    return {k: v[np.array(chosen)] if isinstance(v, np.ndarray) else v for k, v in s.items()}


def _margins(args) -> list:
    s, draws = args
    no, med = s["family"] == 0, s["family"] == 1
    out = []
    for p in draws:
        costs = dp.price(s, p)
        out.append([c[med].min() - c[no].min() if no.any() else np.nan for c in costs] + [c[no].min() if no.any() else np.nan for c in costs])
    return out


def margins(s: dict, sub: int, draws: list, pool) -> np.ndarray:
    """Cost with MED minus cost without thermal units (capital, lifecycle), and the two costs without, per draw."""
    s = draw_table(s, sub)
    return np.array([x for part in pool.map(_margins, [(s, draws[i:i + 500]) for i in range(0, len(draws), 500)]) for x in part])


def summary(m: np.ndarray) -> list[dict]:
    out = []
    for j, basis in enumerate(dp.BASES):
        v = m[:, j]
        out.append({"basis": basis, "draws": len(v), "share_med_cheaper": float(np.mean(v < 0)), "margin_mean": float(v.mean()),
                    **{f"margin_p{q}": float(np.percentile(v, q)) for q in (5, 50, 95)},
                    "mean_saving_if_med_cheaper": float(-v[v < 0].mean()) if (v < 0).any() else 0.0,
                    "mean_loss_if_med_dearer": float(v[v >= 0].mean()) if (v >= 0).any() else 0.0})
    return out


def step_draws(pool) -> list[dict]:
    out, draws = [], cb.draw(0.0)
    for dc in dp.DCS:
        for short, eta in rm.SHORT.items():
            t = rm.table(dc, rm.design_array(mixed=False), rm.cached_draws(dc), eta)
            for name in ("0.5 day (submitted)", "0.1 day", "continuous"):
                m = margins(rm.size(t, STEPS[name]), 0, draws, pool)
                out += [{"step": name, "dc_share": dc, "short_recovery": short, **r} for r in summary(m)]
    return out


# --- Unit sizes --------------------------------------------------------------------------------------------------------

def outage_draws(D: np.ndarray, dc: float, x: dict, h: str, eta_area: float, med_unit: float) -> np.ndarray:
    """Storage need with every train and thermal unit up or down for the whole event (unit_states "whole_event"). The
    number of units up is binomial, so the draw is per block and not per named unit: same law, one stream per block."""
    n = x["duration"].size
    y = rm.with_area(x, eta_area)
    f = rm.factors(y, h)
    out = np.empty(len(D))
    k = rm.order(rm.STRICT, n)
    u = np.random.default_rng(STATE_SEED).random((4, n))
    from scipy.stats import binom

    d_c = dc * P.capacity
    avail = (A_RO, A_RO, A_MED, A_MSF)
    sizes = (P.train_capacity, P.train_capacity, med_unit, P.msf_unit_capacity)
    cache = {}
    part, normal = rm.shares(D, dc, med_unit)
    for i, d in enumerate(D):
        up = np.zeros(n)
        mean = np.zeros(n)
        for q in range(4):
            if d[q] == 0:
                continue
            key = (q, int(d[q]))
            if key not in cache:
                cache[key] = binom.ppf(u[q], int(d[q]), avail[q]) * sizes[q] / d_c
            up += cache[key] * f[q]
            mean += part[i, q] * f[q]
        # During the event the units that are up give their full capacity. Afterwards the plant returns to its expected
        # output, as in montecarlo.evaluate_states.
        peak = event_then_expected(x, up, mean, normal[i])
        out[i] = np.partition(peak / x["fill"], k)[k]
    return out


def event_then_expected(x: dict, during: np.ndarray, mean: np.ndarray, normal: float) -> np.ndarray:
    from resdesal.montecarlo import max_shortfall

    sig = np.stack([during, mean - during], axis=-1)
    delays = np.stack([np.zeros_like(during), np.full_like(during, np.inf)], axis=-1)
    return max_shortfall(x["duration"], sig, delays, x["recovery"], normal - mean, x["restart_fraction"], x["derate"])


def _unit_job(args) -> list[dict]:
    dc, unit, mode, short = args
    eta = rm.SHORT[short]
    D = rm.design_array(sub_max=0, msf_max=0, med_unit=unit)
    x = rm.cached_draws(dc)
    if mode == "long-run share":
        t = rm.table(dc, D, x, eta, med_unit=unit)
    else:
        need = {(h, e): outage_draws(D, dc, x[h], h, e, unit) for h, e in
                {("oil", 1.0)} | {("severe_bloom", o) for o in rm.AREAS} | {("short_bloom", round(1 + eta * (o - 1), 5)) for o in rm.AREAS}}
        rows = []
        for o in rm.AREAS:
            keep = np.arange(len(D)) if o == 1.0 else np.flatnonzero(D[:, 0] > 0)
            want = np.maximum.reduce([need["oil", 1.0], need["severe_bloom", o], need["short_bloom", round(1 + eta * (o - 1), 5)]])
            rows.append(np.column_stack([np.full(keep.size, o), D[keep], want[keep]]))
        t = dict(zip(("o", "k1", "k2", "m", "n", "k3", "need"), np.concatenate(rows).T))
        t["dc"], t["med_unit"] = dc, unit
    best = rm.cheapest(rm.size(t), dp.BASE, 0)
    return [{"med_unit_m3d": unit, "availability": mode, "dc_share": dc, "short_recovery": short, "family": fam, "basis": basis,
             **r, "med_capacity_m3d": r["med_units"] * unit} for (fam, basis), r in best.items()]


def med_units(pool) -> list[dict]:
    jobs = [(dc, u, "units down for the whole event", s) for dc in dp.DCS for u in MED_UNITS for s in ("none", "all")]
    rows = [r for part in pool.map(_unit_job, jobs) for r in part]
    return rows + [r for dc in dp.DCS for u in MED_UNITS for s in rm.SHORT for r in _unit_job((dc, u, "long-run share", s))]


def msf_units() -> list[dict]:
    """MSF units of the base size (92,600 m³/d), half of it and 30,000 m³/d, at the same cost per m³/d."""
    out = []
    for unit in (P.msf_unit_capacity, P.msf_unit_capacity / 2, 30_000.0):
        D = rm.design_array(sub_max=0, msf_max=int(6 * P.msf_unit_capacity / unit), msf_unit=unit, mixed=False)
        D = D[D[:, 2] == 0]
        for dc in dp.DCS:
            for short, eta in rm.SHORT.items():
                best = rm.cheapest(rm.size(rm.table(dc, D, rm.cached_draws(dc), eta, msf_unit=unit)), dp.BASE, 0)
                out += [{"msf_unit_m3d": unit, "dc_share": dc, "short_recovery": short, "family": f, "basis": b, **r}
                        for (f, b), r in best.items() if f == "With MSF"]
    return out


def main(parts: list[str]) -> None:
    parts = parts or ["steps", "draws", "med", "msf"]
    if "steps" in parts:
        dp.write("storage_steps_best.csv", steps())
    if "msf" in parts:
        dp.write("msf_units_best.csv", msf_units())
    if {"draws", "med"} & set(parts):
        with ProcessPoolExecutor(max_workers=10) as pool:
            if "draws" in parts:
                dp.write("storage_steps_draws.csv", step_draws(pool))
            if "med" in parts:
                dp.write("med_units_best.csv", med_units(pool))


if __name__ == "__main__":
    main(sys.argv[1:])
