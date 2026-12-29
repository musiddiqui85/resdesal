"""Tests of the assumptions that decide the design choice (first version, its cases are reused in Section 3.5 of the paper).

    PYTHONPATH=src python scripts/assumption_study.py [sensitivity] [stress] [map] [grid]

Builds on the equal-service enumeration of scripts/design_study.py and finds, for each
case, the cheapest design in each family (no thermal, MED, MSF, MED and MSF) that meets
critical demand in at least 99% of sampled scenarios of each of severe blooms, short
blooms and precautionary oil closures. Writes:

- results/survival_map.csv: joint map over the output kept by DAF + UF and by the thermal
  units in a short (picoplankton-rich) bloom, both fixed instead of sampled, at D_c 40%, 50%
  and 60%. MSF keeps the same share as MED (the linked draw).
- results/response_grid.csv: the output kept by DAF + UF, MED and MSF each fixed at 0, 0.25,
  0.5, 0.75 or 1 in one bloom type (short or severe), the others sampled as usual.
- results/assumption_sensitivity.csv: tank fill, DAF + UF start-up delay, intake cap,
  an optional second site, two alternative weightings of the input ranges, independent
  MED and MSF draws, and the design space without MSF.
- results/stress_cases.csv: Table 5 designs under a few coherent adverse cases.

The minimum storage that meets a target is found from order statistics: a design meets
coverage X in a hazard with b days of storage when at least X of its draws have
peak shortfall / fill ≤ b. This gives the same answer as design_study.py's loop over
storage levels.
"""

from __future__ import annotations

import csv
import dataclasses
import inspect
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design_study import FAMILY, MED_MAX, MSF_MAX, MSF_UNIT, STORAGE_DAYS, TARGET_HAZARDS, TRAIN, costs, family, option_for  # noqa: E402
from run_studies import N_DRAWS, OUT, P, SEED  # noqa: E402

from resdesal import economics as ec  # noqa: E402
from resdesal.architectures import HAZARDS, MAX_SHARE, PREMIUM, Spread, combine  # noqa: E402
from resdesal.montecarlo import evaluate, sample_inputs, severity_copula  # noqa: E402
from resdesal.params import COSTS  # noqa: E402

TARGET = 0.99
MED_UNIT = P.med_unit_capacity / P.capacity
BASE_SUB_CAP = MAX_SHARE["A2"]  # E14: 12.5% of capacity
BASE_SUB_TRAINS = round(BASE_SUB_CAP / TRAIN)
MAP_DC = (0.4, 0.5, 0.6)
MAP_N = 20_000
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
RESPONSE_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)  # the report's sensitivity levels: settings, not estimates
LABEL = {"ro": "No thermal", "med": "With MED", "msf": "With MSF", "med_msf": "With MED and MSF"}
BASES = ("capital_musd", "lifecycle_musd")
# E12b, A. Share of the DAF + UF premium that scales with UF membrane area (the rest is DAF, pumps and civil works).
# A design with o times the base UF area pays 0.08 (1 + UF_AREA_SHARE (o - 1)) of SWRO capital on its trains.
UF_AREA_SHARE = 0.5


# --- Designs ---------------------------------------------------------------

def design_list(sub_max: int = BASE_SUB_TRAINS, site_b: tuple[int, ...] = (0,), msf_max: int = MSF_MAX,
                med_max: int = MED_MAX):
    """(DAF+UF trains, subsurface trains, MED units, MSF units, second-site trains) with total share ≤ 1."""
    for k1 in range(17):
        for k2 in range(sub_max + 1):
            for k3 in site_b:
                for m in range(med_max + 1):
                    for n in range(msf_max + 1):
                        if (k1 + k2 + k3) * TRAIN + m * MED_UNIT + n * MSF_UNIT <= 1.0 + 1e-9:
                            yield k1, k2, m, n, k3


def option(k1: int, k2: int, m: int, n: int = 0, k3: int = 0, daf_delay: float = 0.0, sub_cap: float = BASE_SUB_CAP):
    """The design as an Option. ``sub_cap`` is the subsurface-intake cap as a share of capacity; the
    modelled subsurface capacity must equal the k2 trains that design_cost charges for."""
    caps = {"A2": sub_cap}
    if k3 == 0:
        opt = option_for(k1, k2, m, max_share=caps, n=n)
    else:
        parts = [(key, s) for key, s in (("A1", k1 * TRAIN), ("A2", k2 * TRAIN), ("A3", k3 * TRAIN),
                                         ("A5", m * MED_UNIT), ("A7", n * MSF_UNIT)) if s > 0]
        opt = combine(*parts, max_share=caps)
    modelled = sum(a.capacity for a in opt.assets if a.name == "RO subsurface")
    if abs(modelled - k2 * P.train_capacity) > 1e-6:
        raise ValueError(f"{k2} subsurface trains charged but {modelled:.0f} m3/d modelled (cap {sub_cap:.3f})")
    if daf_delay > 0 and k1 > 0:
        opt = dataclasses.replace(opt, delays={"RO DAF+UF": daf_delay})
    return opt


def design_cost(k1: int, k2: int, m: int, n: int, k3: int, storage_days: float, d_c: float,
                variant: str = "A4", daf_factor: float = 1.0) -> tuple[float, float]:
    """Extra capital and lifecycle cost, USD, with every thermal unit on CCGT steam ("A4") or its own boiler ("A5")."""
    capital, lifecycle = costs(k1, k2, m, variant, storage_days, d_c, n, daf_factor)
    if k3:
        capex_b = PREMIUM["site_b"] * COSTS.swro_capex * k3 * P.train_capacity
        capital += capex_b
        lifecycle += capex_b * (1.0 + ec.FIXED_OM * ec.annuity_factor())
    return capital, lifecycle


# --- Coverage --------------------------------------------------------------

def need_days(peak: np.ndarray, fill: np.ndarray, target: float = TARGET) -> float:
    """Smallest storage, days of D_c, that meets ``target`` of draws."""
    r = peak / fill
    k = math.ceil(target * r.size - 1e-9)
    return float(np.partition(r, k - 1)[k - 1])


def storage_levels(d_c: float) -> list[float]:
    return sorted(b for b in set(STORAGE_DAYS) | {P.storage / d_c} if b >= P.storage / d_c - 1e-12)


def cheapest(need: dict[tuple, float], d_c: float, sub_cap: float = BASE_SUB_CAP,
             daf_factor: float = 1.0, normal_demand: float | None = None) -> dict[tuple[str, str], dict]:
    """Cheapest design meeting the target, per (family, cost basis), from the storage each needs.

    Thermal designs are costed on CCGT steam and on their own boilers, and the cheaper of the two is
    kept for each basis (for MED, CCGT steam is cheaper on both; for MSF, not always). ``daf_factor`` scales the
    DAF + UF premium (see UF_AREA_SHARE). ``normal_demand`` (m³/d) replaces the output every design must deliver in
    normal operation.
    """
    normal_demand = P.normal_demand if normal_demand is None else normal_demand
    levels = storage_levels(d_c)
    best: dict[tuple[str, str], dict] = {}
    for (k1, k2, m, n, k3), b_need in need.items():
        if sum(a.capacity * a.availability for a in option(k1, k2, m, n, k3, sub_cap=sub_cap).assets) < normal_demand:
            continue
        b = next((lv for lv in levels if lv >= b_need - 1e-12), None)
        if b is None:
            continue
        fam = family(m, n)
        for variant in (("A4", "A5") if m or n else ("A4",)):
            capital, lifecycle = design_cost(k1, k2, m, n, k3, b, d_c, variant, daf_factor)
            row = dict(daf_uf_trains=k1, subsurface_trains=k2, med_units=m, msf_units=n, site_b_trains=k3,
                       steam={"A4": "CCGT", "A5": "boiler"}[variant] if m or n else "-", storage_days=b,
                       capital_musd=capital / 1e6, lifecycle_musd=lifecycle / 1e6)
            for basis in BASES:
                key = (fam, basis)
                if key not in best or (row[basis], row["capital_musd"]) < (best[key][basis], best[key]["capital_musd"]):
                    best[key] = row
    return best


def needs(dc_share: float, draws: dict, designs, daf_delay: float = 0.0, hazards=TARGET_HAZARDS,
          sub_cap: float = BASE_SUB_CAP, shape: str = "plateau") -> dict:
    """Storage each design needs to meet the target in every hazard, days of D_c."""
    out = {}
    for d in designs:
        opt = option(*d, daf_delay=daf_delay, sub_cap=sub_cap)
        out[d] = max(need_days(evaluate(opt, HAZARDS[h], draws[h], shape=shape).shortfall, draws[h]["fill"])
                     for h in hazards)
    return out


def correlate(a: np.ndarray, a_spread, b: np.ndarray, b_spread, rho: float) -> np.ndarray:
    """``a`` redrawn so that it follows ``b`` with correlation ``rho`` (one bloom severity may
    lower the output of DAF + UF and of the thermal units together).

    Both inputs are uniform on their ranges. Their uniform variates are tied by a Gaussian copula:
    z_a' = rho z_b + sqrt(1 - rho^2) z_a. Each input keeps its own range and uniform law, rho = 0 returns ``a``
    unchanged and rho = 1 puts both at the same point of their ranges in every draw. ``rho`` is the correlation
    of the normal scores, close to the rank correlation.
    """
    eps = 1e-12
    u_a = np.clip((a - a_spread.low) / (a_spread.high - a_spread.low), eps, 1 - eps)
    u_b = np.clip((b - b_spread.low) / (b_spread.high - b_spread.low), eps, 1 - eps)
    z = rho * norm.ppf(u_b) + math.sqrt(1.0 - rho * rho) * norm.ppf(u_a)
    return a_spread.low + norm.cdf(z) * (a_spread.high - a_spread.low)


def draws_for(dc_share: float, n: int = N_DRAWS, fill=(0.5, 1.0), law: str = "base", site_b_p: float | None = None,
              linked: bool = True, sub_oil: float | None = None, oil_top: float | None = None,
              rho: float | None = None, thermal_low: float | None = None, *, daf_low: float | None = None,
              short_top: float | None = None, thermal_stop: float | None = None, uf_oversize: float = 1.0,
              severity_rho: float = 0.0, seed: int = SEED):
    """Draws for the target hazards. ``sub_oil`` fixes the protected intake's output in precautionary oil closures
    (its bloom response is unchanged), separating its oil response from its size. ``oil_top`` moves the longest
    precautionary oil closure, in days (base 3; one 5-day stop is on record in Israel, January 2017). ``rho`` ties
    the output kept by DAF + UF to the output kept by the thermal units in each bloom (see ``correlate``).
    ``thermal_low`` lowers the bottom of the MED and MSF bloom ranges (base 0.8).

    Further cases: ``daf_low`` raises the bottom of the DAF + UF range in short
    blooms (base 0.1). ``short_top`` lengthens the longest short bloom, in days (base 12). ``thermal_stop`` is the
    probability that the MED and MSF units stop for a whole severe bloom; it is drawn from its own stream, so every
    other draw is unchanged. ``uf_oversize`` installs that many times the base UF area: UF output in a
    bloom is limited by membrane area, so the DAF + UF factor is multiplied by it, up to 1. ``seed`` replaces the
    base seed."""
    if severity_rho and law != "base":
        raise ValueError("the severity copula inverts the base law only")
    out = {}
    for h in TARGET_HAZARDS:
        hazard = HAZARDS[h]
        if oil_top is not None and h == "oil":
            d = hazard.duration
            hazard = dataclasses.replace(hazard, duration=Spread(d.low, d.base, oil_top, d.kind))
        if short_top is not None and h == "short_bloom":
            d = hazard.duration
            hazard = dataclasses.replace(hazard, duration=Spread(d.low, d.base, short_top, d.kind))
        if daf_low is not None and h == "short_bloom":
            v = hazard.factors["daf_uf"]
            hazard = dataclasses.replace(hazard, factors={**hazard.factors,
                                                          "daf_uf": Spread(daf_low, max(v.base, daf_low), v.high, v.kind)})
        if thermal_low is not None and "med_process" in hazard.factors:
            wide = {k: Spread(thermal_low, v.base, v.high, v.kind) if k in ("med_process", "msf_process") else v
                    for k, v in hazard.factors.items()}
            hazard = dataclasses.replace(hazard, factors=wide)
        x = sample_inputs(hazard, n, seed, dc_share=(dc_share, dc_share), fill=fill, law=law, linked=linked)
        if severity_rho:
            x = severity_copula(x, hazard, severity_rho, seed)
        if site_b_p is not None:
            x["site_b"] = (np.random.default_rng(seed + 7).random(n) < site_b_p).astype(float)
        if sub_oil is not None and h == "oil":
            x["subsurface_intake"] = np.full(n, sub_oil)
        if rho is not None and "daf_uf" in x:
            x["daf_uf"] = correlate(x["daf_uf"], hazard.factors["daf_uf"], x["med_process"],
                                    hazard.factors["med_process"], rho)
        if thermal_stop is not None and h == "severe_bloom":  # after the correlation, which reads the drawn range
            stop = np.random.default_rng(seed + 11).random(n) < thermal_stop
            for k in ("med_process", "msf_process"):
                x[k] = np.where(stop, 0.0, x[k])
        if uf_oversize != 1.0 and "daf_uf" in x:  # last, so the correlation above reads the drawn range
            x["daf_uf"] = np.minimum(1.0, x["daf_uf"] * uf_oversize)
        out[h] = x
    return out


def design_code(b: dict) -> str:
    """DAF+UF trains / subsurface trains / MED units / MSF units / storage days."""
    return f"{b['daf_uf_trains']}/{b['subsurface_trains']}/{b['med_units']}/{b['msf_units']}/{b['storage_days']:g}"


def family_columns(best: dict) -> dict:
    """Cost and design of the cheapest design in each family, plus the cheapest family, per basis."""
    row = {}
    for fam in FAMILY:
        for basis in BASES:
            row[f"{fam}_{basis}"] = best[fam, basis][basis] if (fam, basis) in best else float("nan")
        if (fam, "lifecycle_musd") in best:
            row[f"{fam}_design"] = design_code(best[fam, "lifecycle_musd"])
    for basis in BASES:
        found = [(best[f, basis][basis], f) for f in FAMILY if (f, basis) in best]
        row[f"cheapest_{basis}"] = min(found)[1] if found else ""
    return row


# --- Joint survival map ----------------------------------------------------

def _map_point(args):
    dc_share, f_daf, f_med, fixed_need = args
    x = sample_inputs(HAZARDS["short_bloom"], MAP_N, SEED, dc_share=(dc_share, dc_share))
    x["daf_uf"] = np.full(MAP_N, f_daf)
    x["med_process"] = np.full(MAP_N, f_med)
    x["msf_process"] = np.full(MAP_N, f_med)  # linked draw: MSF keeps what MED keeps
    need = {}
    for d, other in fixed_need.items():
        short = need_days(evaluate(option(*d), HAZARDS["short_bloom"], x).shortfall, x["fill"])
        need[d] = max(other, short)
    return {"dc_share": dc_share, "f_daf_uf": f_daf, "f_med": f_med,
            **family_columns(cheapest(need, dc_share * P.capacity))}


def survival_map() -> list[dict]:
    designs = list(design_list())
    jobs = []
    for dc in MAP_DC:
        draws = draws_for(dc, MAP_N)
        fixed_need = needs(dc, draws, designs, hazards=("severe_bloom", "oil"))
        jobs += [(dc, fd, fm, fixed_need) for fd in GRID for fm in GRID]
    with ProcessPoolExecutor() as pool:
        return list(pool.map(_map_point, jobs, chunksize=8))


# --- Response grid over DAF + UF, MED and MSF ------------------------------

def _grid_point(args):
    """One (D_c, bloom, DAF + UF, MED) point, over every MSF level. Designs without MSF are evaluated once."""
    dc_share, h, f_daf, f_med, fixed_need = args
    x = sample_inputs(HAZARDS[h], MAP_N, SEED, dc_share=(dc_share, dc_share))
    x["daf_uf"] = np.full(MAP_N, f_daf)
    x["med_process"] = np.full(MAP_N, f_med)
    rows, no_msf = [], {}
    for f_msf in RESPONSE_GRID:
        x["msf_process"] = np.full(MAP_N, f_msf)
        need = {}
        for d, other in fixed_need.items():
            if d[3] == 0 and d in no_msf:
                need[d] = no_msf[d]
                continue
            need[d] = max(other, need_days(evaluate(option(*d), HAZARDS[h], x).shortfall, x["fill"]))
            if d[3] == 0:
                no_msf[d] = need[d]
        rows.append({"dc_share": dc_share, "hazard": h, "f_daf_uf": f_daf, "f_med": f_med, "f_msf": f_msf,
                     **family_columns(cheapest(need, dc_share * P.capacity))})
    return rows


def response_grid() -> list[dict]:
    designs = list(design_list())
    jobs = []
    for dc in MAP_DC:
        draws = draws_for(dc, MAP_N)
        for h in ("short_bloom", "severe_bloom"):
            fixed_need = needs(dc, draws, designs, hazards=tuple(k for k in TARGET_HAZARDS if k != h))
            jobs += [(dc, h, fd, fm, fixed_need) for fd in RESPONSE_GRID for fm in RESPONSE_GRID]
    with ProcessPoolExecutor() as pool:
        return [r for rows in pool.map(_grid_point, jobs) for r in rows]


# --- Sensitivity cases -----------------------------------------------------

CASES = [
    ("Base case", {}),
    ("Tanks full at onset", {"fill": (1.0, 1.0)}),
    ("Tanks half full at onset", {"fill": (0.5, 0.5)}),
    ("DAF + UF online 1 d after onset", {"daf_delay": 1.0}),
    ("DAF + UF online 2 d after onset", {"daf_delay": 2.0}),
    ("No subsurface intake", {"sub_max": 0}),
    ("Subsurface intake cap 6.25% (one train)", {"sub_max": 1}),
    ("Subsurface intake cap 25% (beyond demonstrated)", {"sub_max": 4}),
    ("Second site allowed, base escape probabilities", {"site_b": (0, 2, 4)}),
    ("Second site allowed, escape probability 0.8", {"site_b": (0, 2, 4), "site_b_p": 0.8}),
    # Second site. 0: the second site is always hit with the first (full correlation). 0.6: the middle of the
    # 0.45-0.8 that the satellite record gives for Gulf of Oman sites 29-248 km apart (results/exposure_pairs.csv).
    ("Second site allowed, never escapes", {"site_b": (0, 2, 4), "site_b_p": 0.0}),
    ("Second site allowed, escape probability 0.6 (satellite record)", {"site_b": (0, 2, 4), "site_b_p": 0.6}),
    ("Triangular weighting, peak at base values", {"law": "triangular"}),
    ("Triangular weighting, peak at adverse ends", {"law": "adverse"}),
    ("Severe-bloom durations uniform (more long events)", {"law": "uniform_duration"}),
    ("MED and MSF responses drawn independently", {"linked": False}),
    ("No MSF in the design space (before 3 Nov 2026)", {"msf_max": 0}),
    ("MED capped at 12 units (draft v0.5)", {"med_max": 12}),
    ("Protected intake keeps no output in oil closures", {"sub_oil": 0.0}),
    ("Protected intake keeps half its output in oil closures", {"sub_oil": 0.5}),
    ("Rising recovery to the same full-return date", {"shape": "rising"}),
    ("Precautionary oil closures up to 5 days", {"oil_top": 5.0}),
    ("DAF + UF and thermal responses correlated, 0.5", {"rho": 0.5}),
    ("DAF + UF and thermal responses correlated, 0.8", {"rho": 0.8}),
    ("DAF + UF and thermal responses fully correlated", {"rho": 1.0}),
    ("Thermal units keep 30-100% of output in blooms", {"thermal_low": 0.3}),
    ("Thermal units keep 30-100%, correlated with DAF + UF, 0.5", {"thermal_low": 0.3, "rho": 0.5}),
    ("Thermal units keep 30-100%, fully correlated with DAF + UF", {"thermal_low": 0.3, "rho": 1.0}),
    # Further cases. The low end of the DAF + UF range in short blooms
    # decides the capital ranking (Section 3.4), so it is raised; tank fill and short-bloom length at their endpoints.
    ("Short-bloom DAF + UF output at least 20%", {"daf_low": 0.2}),
    ("Short-bloom DAF + UF output at least 30%", {"daf_low": 0.3}),
    ("Short-bloom DAF + UF output at least 40%", {"daf_low": 0.4}),
    ("Tanks at least 70% full at onset", {"fill": (0.7, 1.0)}),
    ("Tanks at least 90% full at onset", {"fill": (0.9, 1.0)}),
    ("Short blooms up to 16 days", {"short_top": 16.0}),
    ("Short blooms up to 20 days", {"short_top": 20.0}),
    # Thermal stop: the thermal factor in large-cell blooms rests on qualitative records, so the units may stop.
    ("Thermal units stop for a whole severe bloom, probability 0.1", {"thermal_stop": 0.1}),
    ("Thermal units stop for a whole severe bloom, probability 0.2", {"thermal_stop": 0.2}),
    ("Thermal units stop for a whole severe bloom, probability 0.3", {"thermal_stop": 0.3}),
    # Joint severity: event length, pretreatment loss, restart fraction and derated period drawn with one severity factor.
    ("Joint severity, one-factor copula 0.3", {"severity_rho": 0.3}),
    ("Joint severity, one-factor copula 0.6", {"severity_rho": 0.6}),
    # UF area: UF output in a bloom scales with installed membrane area.
    ("UF area 25% above design", {"uf_oversize": 1.25}),
    ("UF area 50% above design", {"uf_oversize": 1.5}),
    ("UF area doubled", {"uf_oversize": 2.0}),
    # Normal demand: Gulf fleets produce 75-88% of capacity on average (DEWA 2023, Kahramaa 2023, SWCC). The base
    # of 90% is the stricter test of the output every design must deliver in normal operation.
    ("Normal demand 85% of capacity", {"normal_demand": 0.85 * P.capacity}),
]


DRAW_KEYS = frozenset(inspect.signature(draws_for).parameters) - {"dc_share", "n"}


def case_needs(kw: dict, dc: float) -> tuple[dict, float]:
    """Storage each design of a sensitivity case needs (days of D_c), and the case's subsurface-intake cap."""
    draws = draws_for(dc, N_DRAWS, **{k: v for k, v in kw.items() if k in DRAW_KEYS})
    sub_max = kw.get("sub_max", BASE_SUB_TRAINS)
    sub_cap = max(sub_max, 1) * TRAIN  # the cap equals the largest subsurface size enumerated
    designs = list(design_list(sub_max, kw.get("site_b", (0,)), kw.get("msf_max", MSF_MAX), kw.get("med_max", MED_MAX)))
    return needs(dc, draws, designs, kw.get("daf_delay", 0.0), sub_cap=sub_cap,
                 shape=kw.get("shape", "plateau")), sub_cap


def daf_factor(kw: dict) -> float:
    """Multiplier on the DAF + UF premium for a case with oversized UF."""
    return 1.0 + UF_AREA_SHARE * (kw.get("uf_oversize", 1.0) - 1.0)


def _case(args):
    name, kw, dc = args
    need, sub_cap = case_needs(kw, dc)
    best = cheapest(need, dc * P.capacity, sub_cap, daf_factor(kw), kw.get("normal_demand"))
    return [{"case": name, "dc_share": dc, "family": LABEL[fam], "basis": basis, **b}
            for (fam, basis), b in best.items()]


SEEDS = tuple(SEED + 101 * i for i in range(5))  # Monte Carlo resolution of the selection


def seed_spread(seeds=SEEDS, dcs=(0.4, 0.5)) -> list[dict]:
    """The base case selected on fresh draws from each seed: the spread shows which cost margins are ties."""
    jobs = [("Base case", {"seed": s}, dc) for s in seeds for dc in dcs]
    with ProcessPoolExecutor() as pool:
        return [{"seed": job[1]["seed"], **r} for job, rows in zip(jobs, pool.map(_case, jobs)) for r in rows]


def sensitivity() -> list[dict]:
    jobs = [(name, kw, dc) for name, kw in CASES for dc in (0.4, 0.5)]
    with ProcessPoolExecutor() as pool:
        return [r for rows in pool.map(_case, jobs) for r in rows]


# --- Coherent adverse (stress) cases ---------------------------------------

STRESS = [
    ("Long severe bloom, weak response", "severe_bloom",
     dict(duration=120.0, recovery=10.0, dmf=0.0, daf_uf=0.5, med_process=0.8, msf_process=0.8, subsurface_intake=0.9,
          site_b=0.0, restart_fraction=0.5, derate=60.0, fill=0.5)),
    ("Mixed bloom, pretreatment fails, slow return", "short_bloom",
     dict(duration=12.0, recovery=7.0, dmf=0.0, daf_uf=0.1, med_process=0.8, msf_process=0.8, subsurface_intake=0.9,
          site_b=0.0, restart_fraction=0.4, derate=40.0, fill=0.5)),
    ("As above, MED and MSF also lose half their output", "short_bloom",
     dict(duration=12.0, recovery=7.0, dmf=0.0, daf_uf=0.1, med_process=0.5, msf_process=0.5, subsurface_intake=0.9,
          site_b=0.0, restart_fraction=0.4, derate=40.0, fill=0.5)),
    ("As above, MED loses half but MSF keeps 80%", "short_bloom",
     dict(duration=12.0, recovery=7.0, dmf=0.0, daf_uf=0.1, med_process=0.5, msf_process=0.8, subsurface_intake=0.9,
          site_b=0.0, restart_fraction=0.4, derate=40.0, fill=0.5)),
    ("Long precautionary closure, tanks half full", "oil",
     dict(duration=3.0, recovery=1.0, open_intake=0.0, subsurface_intake=0.7, site_b=0.0, fill=0.5)),
]


def stress_cases() -> list[dict]:
    with open(OUT / "design_best.csv", encoding="utf-8") as f:
        table5 = [r for r in csv.DictReader(f) if r.get("capital_musd") and float(r["target"]) == TARGET]
    seen, rows = set(), []
    for r in table5:
        d = (int(r["daf_uf_trains"]), int(r["subsurface_trains"]), int(r["med_units"]), int(r["msf_units"]),
             float(r["storage_days"]), float(r["dc_share"]))
        if d in seen:
            continue
        seen.add(d)
        k1, k2, m, n, b, dc = d
        opt = option(k1, k2, m, n)
        for name, h, v in STRESS:
            x = {k: np.array([val]) for k, val in v.items()}
            x["dc_share"] = np.array([dc])
            peak = evaluate(opt, HAZARDS[h], x).shortfall[0]
            rows.append({"dc_share": dc, "design": f"{k1}/{k2}/{m}/{n}/{b:g}", "family": LABEL[family(m, n)],
                         "case": name, "peak_shortfall_days": peak, "storage_available_days": v["fill"] * b,
                         "unserved_days": max(peak - v["fill"] * b, 0.0)})
    return rows


def write(name: str, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(parts: list[str]) -> None:
    """Run all studies, or only those named: sensitivity, seeds, stress, map, grid."""
    parts = parts or ["sensitivity", "seeds", "stress", "map", "grid"]
    if "sensitivity" in parts:
        write("assumption_sensitivity.csv", sensitivity())
    if "seeds" in parts:
        write("seed_spread.csv", seed_spread())
    if "stress" in parts:
        write("stress_cases.csv", stress_cases())
    if "map" in parts:
        write("survival_map.csv", survival_map())
    if "grid" in parts:
        write("response_grid.csv", response_grid())
    print(f"Wrote assumption studies to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
