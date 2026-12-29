"""Fast coverage kernels shared by the studies of the revised comparison.

``need_ratio`` repeats resdesal.montecarlo.evaluate for assets that are online from the start. With no start-up delay
the closed form depends on a design only through its surviving output sigma and its lost output rho, both in units of
critical demand. ``profile_ratio`` integrates the net supply exactly over a piecewise-linear event, so output may fall,
stop again or be held back and demand may change. Both return, for every draw, the storage in days of critical demand
that keeps the tanks from running dry. tests/test_round2_model.py compares them with the original code and with the
time-stepping simulator of Section S13.

A design is a row (DAF + UF trains, subsurface trains, MED units, MSF units, second-site trains). Unit sizes may be
changed (scripts/storage_unit_study.py). Costs come from design_pricing.price.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_pricing as dp  # noqa: E402
from assumption_study import design_list, draws_for  # noqa: E402
from run_studies import N_DRAWS, P, SEED  # noqa: E402

from resdesal.architectures import A_MED, A_MSF, A_RO, PREMIUM  # noqa: E402
from resdesal.params import COSTS  # noqa: E402

nb.set_num_threads(min(10, nb.get_num_threads()))
HAZARD_KEYS = ("severe_bloom", "short_bloom", "oil")
SHORT = {"none": 0.0, "half": 0.5, "all": 1.0}  # share of the short-bloom loss that extra UF area recovers
AREAS = tuple(o for o in dp.AREAS if o <= dp.MAX_AREA)
STEP = 0.1  # days, storage step of the revised comparison; the first version used 0.5
STRICT = dp.bound_target(N_DRAWS)
NODES = ("daf_uf", "subsurface_intake", "med_process", "msf_process", "site_b")


# --- Closed form ---------------------------------------------------------------------------------------------------------

@nb.njit(cache=True, fastmath=False)
def _peak(T, sigma, rho, rec, frac, derate, rising):
    """Largest cumulative shortfall of one draw, days of critical demand (montecarlo.max_shortfall without delays)."""
    rate = 1.0 - sigma
    if rate <= 0.0:
        return 0.0
    rho_p = frac * rho
    n = rate * T
    if rate <= rho_p:
        return n + 0.5 * rec * rate * rate / rho_p
    if rate > rho:
        return np.inf
    span = max(derate, rec) - rec
    if rising:
        a, b = rate - rho_p, rate - rho
        after = 0.0 if span <= 0.0 else (0.5 * span * (a + b) if b >= 0.0 else 0.5 * span * a * a / (a - b))
    else:
        after = (rate - rho_p) * span
    return n + rec * (rate - 0.5 * rho_p) + after


@nb.njit(cache=True, parallel=True)
def _need_many(out_share, normal, f, T, rec, frac, derate, fill, ks, rising):
    """Order statistics ``ks`` of peak / fill for every design. ``out_share`` (designs x nodes) is normal output per
    node over critical demand, ``normal`` the total, ``f`` (nodes x draws) the node factors."""
    n_d, n = out_share.shape[0], T.size
    res = np.empty((n_d, ks.size))
    for i in nb.prange(n_d):
        r = np.empty(n)
        for j in range(n):
            s = 0.0
            for q in range(f.shape[0]):
                s += out_share[i, q] * f[q, j]
            r[j] = _peak(T[j], s, normal[i] - s, rec[j], frac[j], derate[j], rising) / fill[j]
        r = np.partition(r, ks)
        for q in range(ks.size):
            res[i, q] = r[ks[q]]
    return res


def shares(designs: np.ndarray, dc: float, med_unit: float = P.med_unit_capacity, msf_unit: float = P.msf_unit_capacity):
    """Normal output of each node over critical demand (designs x nodes), and of the whole plant."""
    D = np.asarray(designs, dtype=float)
    k1, k2, m, n, k3 = D.T
    cap = np.stack([k1 * P.train_capacity, k2 * P.train_capacity, m * med_unit, n * msf_unit, k3 * P.train_capacity], 1)
    part = cap * np.array([A_RO, A_RO, A_MED, A_MSF, A_RO])
    normal = part.sum(1) + (P.capacity - cap.sum(1)) * A_RO
    return part / (dc * P.capacity), normal / (dc * P.capacity)


def factors(x: dict, hazard: str) -> np.ndarray:
    """Node factors (nodes x draws). In an oil closure only the subsurface intake and the second site keep output."""
    n = x["duration"].size
    keep = NODES if hazard != "oil" else ("subsurface_intake", "site_b")
    return np.stack([np.asarray(x[k], dtype=float) if k in keep and k in x else np.zeros(n) for k in NODES])


def order(target: float, n: int) -> int:
    return int(np.ceil(target * n - 1e-9)) - 1


def need_ratio(designs, dc, x, hazard, targets=(STRICT,), shape="plateau", **units) -> np.ndarray:
    """Storage (days of critical demand) that each design needs to meet each of ``targets`` (designs x targets)."""
    part, normal = shares(designs, dc, **units)
    n = x["duration"].size
    ks = np.array([order(t, n) for t in targets])
    f = factors(x, hazard)
    return _need_many(part, normal, f, x["duration"], x["recovery"], np.broadcast_to(x["restart_fraction"], n).astype(float),
                      np.broadcast_to(x["derate"], n).astype(float), x["fill"], ks, shape == "rising")


# --- Exact integration of a piecewise-linear event ----------------------------------------------------------------------
# Parameters of an event case, in this order (all zero gives the closed form):
PARAMS = ("hold",  # d, restarted production is held back this long before release
          "fall_ro",  # share of its output that DAF + UF loses linearly over the event
          "fall_th",  # the same for thermal units
          "fails",  # number of failed restarts
          "fail_up",  # d a failed restart runs
          "fail_down",  # d of the new stop
          "pulse",  # length of a second outage over that of the first
          "pulse_gap",  # d between the end of the first recovery ramp and the second outage
          "late",  # d from onset until demand is cut from normal to critical
          "demand",  # critical demand in the event over its normal value, minus 1
          "cycle",  # amplitude of a daily demand cycle, share of critical demand
          "warn",  # d of warning, during which spare production fills the tanks
          "dead",  # dead storage, share of tank volume
          "discharge",  # largest discharge rate over critical demand (0: no limit)
          "ro_delay")  # d from onset until DAF + UF trains deliver (0: from the start)


def params(**kw) -> np.ndarray:
    unknown = set(kw) - set(PARAMS)
    if unknown:
        raise KeyError(unknown)
    return np.array([float(kw.get(k, 0.0)) for k in PARAMS])


@nb.njit(cache=True)
def _seg(s, L, a, b, late, extra):
    """Advance the state by ``L`` days with net supply going linearly from ``a`` to ``b``. The state is (time, stored
    water X, highest X so far, lowest X, largest fall from a high, largest deficit rate)."""
    while L > 1e-12:
        if s[0] < late - 1e-12 and s[0] + L > late + 1e-12:  # demand changes inside the segment
            L1 = late - s[0]
        else:
            L1 = L
        c = a + (b - a) * L1 / L
        cut = extra if s[0] < late - 1e-12 else 0.0
        u, v, rest = a - cut, c - cut, L1
        s[5] = max(s[5], -min(u, v))
        if u * v < 0.0:
            z = L1 * u / (u - v)
            s[1] += 0.5 * u * z
            s[2], s[3], s[4] = max(s[2], s[1]), min(s[3], s[1]), max(s[4], s[2] - s[1])
            u, rest = 0.0, L1 - z
        s[1] += 0.5 * (u + v) * rest
        s[2], s[3] = max(s[2], s[1]), min(s[3], s[1])
        s[4] = max(s[4], s[2] - s[1])
        s[0] += L1
        a, L = c, L - L1


@nb.njit(cache=True)
def _recover(s, stop, low, rho, rec, frac, derate, demand, late, extra):
    """Play the recovery after an outage for at most ``stop`` days, from the surviving output ``low``."""
    L = min(rec, stop)
    _seg(s, L, low - demand, low + frac * rho * L / rec - demand, late, extra)
    if stop <= rec:
        return
    L = min(max(derate, rec), stop) - rec
    _seg(s, L, low + frac * rho - demand, low + frac * rho - demand, late, extra)
    if stop > max(derate, rec):
        full = low + rho - demand
        # to the end of the window, or long enough after the last recovery for a late cut in demand to pass
        _seg(s, stop - max(derate, rec) if stop < 1e8 else max(late - s[0], 0.0), full, full, late, extra)


@nb.njit(cache=True)
def _event(T, fixed, ro, th, normal, rec, frac, derate, fill, p, extra, spare):
    """Storage needed in one draw. inf where critical demand cannot be met with any storage."""
    demand = 1.0 + p[9]
    late = p[8]
    s = np.zeros(6)
    start = fixed + ro + th
    low = fixed + ro * (1.0 - p[1]) + th * (1.0 - p[2])
    wait = min(p[14], T)
    if wait > 0.0:
        _seg(s, wait, start - ro - demand, start - ro - demand, late, extra)
    _seg(s, T - wait, start - demand, low - demand, late, extra)
    if p[0] > 0.0:
        _seg(s, p[0], low - demand, low - demand, late, extra)
    for _ in range(int(p[3])):
        _recover(s, p[4], low, normal - low, rec, frac, derate, demand, late, extra)
        _seg(s, p[5], low - demand, low - demand, late, extra)
    if p[6] > 0.0:
        _recover(s, rec + p[7], low, normal - low, rec, frac, derate, demand, late, extra)
        _seg(s, p[6] * T, start - demand, low - demand, late, extra)
        if p[0] > 0.0:
            _seg(s, p[0], low - demand, low - demand, late, extra)
    if normal < demand:
        return np.inf
    _recover(s, 1e9, low, normal - low, rec, frac, derate, demand, late, extra)
    if p[13] > 0.0 and s[5] + p[10] > p[13] + 1e-9:
        return np.inf
    lowest, fall = -s[3] + p[10] / np.pi, s[4] + p[10] / np.pi  # a daily cycle adds at most amplitude / pi
    if s[5] <= 0.0 and p[10] <= 0.0:
        return 0.0
    # The level at onset is fill x volume, plus what the warning adds up to a full tank. Dead storage is not usable.
    usable = fill - p[12]
    return max(lowest / usable if p[11] <= 0.0 else max(lowest / (1.0 - p[12]), (lowest - p[11] * spare) / usable),
               fall / (1.0 - p[12]))


@nb.njit(cache=True, parallel=True)
def _profile_many(part, normal, f, T, rec, frac, derate, fill, ks, p, extra, spare):
    n_d, n = part.shape[0], T.size
    res = np.empty((n_d, ks.size))
    for i in nb.prange(n_d):
        r = np.empty(n)
        for j in range(n):
            r[j] = _event(T[j], part[i, 1] * f[1, j] + part[i, 4] * f[4, j], part[i, 0] * f[0, j],
                          part[i, 2] * f[2, j] + part[i, 3] * f[3, j], normal[i], rec[j], frac[j], derate[j], fill[j],
                          p, extra, spare[i])
        r = np.partition(r, ks)
        for q in range(ks.size):
            res[i, q] = r[ks[q]]
    return res


def profile_ratio(designs, dc, x, hazard, p: np.ndarray, targets=(STRICT,), **units) -> np.ndarray:
    """As need_ratio, for an event case ``p`` (see PARAMS). A warning applies to blooms only."""
    part, normal = shares(designs, dc, **units)
    n = x["duration"].size
    p = p.copy()
    if hazard == "oil":
        p[PARAMS.index("warn")] = 0.0
    normal_demand = P.normal_demand / (dc * P.capacity)
    return _profile_many(part, normal, factors(x, hazard), x["duration"], x["recovery"],
                         np.broadcast_to(x["restart_fraction"], n).astype(float), np.broadcast_to(x["derate"], n).astype(float),
                         x["fill"], np.array([order(t, n) for t in targets]), p, normal_demand - 1.0,
                         np.maximum(normal - normal_demand, 0.0))


@nb.njit(cache=True, parallel=True)
def _event_draws(part, normal, f, T, rec, frac, derate, fill, p, extra, spare):
    r = np.empty(T.size)
    for j in nb.prange(T.size):
        r[j] = _event(T[j], part[1] * f[1, j] + part[4] * f[4, j], part[0] * f[0, j], part[2] * f[2, j] + part[3] * f[3, j],
                      normal, rec[j], frac[j], derate[j], fill[j], p, extra, spare)
    return r


def draw_ratios(design, dc, x, hazard, p=None) -> np.ndarray:
    """Storage (days of critical demand) one design needs in every draw. Coverage with ``days`` of storage is the share
    of draws at or below ``days``."""
    part, normal = shares(np.atleast_2d(design), dc)
    n = x["duration"].size
    p = params() if p is None else p.copy()
    if hazard == "oil":
        p[PARAMS.index("warn")] = 0.0
    nd = P.normal_demand / (dc * P.capacity)
    return _event_draws(part[0], normal[0], factors(x, hazard), x["duration"], x["recovery"],
                        np.broadcast_to(x["restart_fraction"], n).astype(float), np.broadcast_to(x["derate"], n).astype(float),
                        x["fill"], p, nd - 1.0, max(normal[0] - nd, 0.0))


class FixedNeeds:
    """Storage needed when the node outputs are fixed. The need then depends only on the surviving output sigma, for a given
    normal output of the plant, so it is tabulated on a grid of sigma for each normal output and read by linear
    interpolation (error below 0.005 days, tests/test_round2_model.py)."""

    GRID = np.linspace(0.0, 1.0, 3201)

    def __init__(self, D: np.ndarray, dc: float, x: dict, target: float = STRICT):
        part, normal = shares(D, dc)
        self.part, n = part, x["duration"].size
        levels, self.row = np.unique(np.round(normal, 10), return_inverse=True)
        sig = np.tile(self.GRID, levels.size)[:, None]
        got = _need_many(sig, np.repeat(levels, self.GRID.size), np.ones((1, n)), x["duration"], x["recovery"],
                         np.broadcast_to(x["restart_fraction"], n).astype(float), np.broadcast_to(x["derate"], n).astype(float),
                         x["fill"], np.array([order(target, n)]), False)
        self.need = got.reshape(levels.size, self.GRID.size)

    def __call__(self, ro: float, thermal: float, subsurface: float = 0.95) -> np.ndarray:
        """Need of every design with DAF + UF at ``ro``, thermal units at ``thermal`` and any subsurface intake at the middle
        of its 90 to 100% range (no second site)."""
        sigma = np.minimum(self.part[:, 0] * min(1.0, ro) + self.part[:, 1] * subsurface
                           + (self.part[:, 2] + self.part[:, 3]) * thermal, 1.0)
        pos = sigma * (self.GRID.size - 1)
        i = np.minimum(pos.astype(int), self.GRID.size - 2)
        w = pos - i
        return (1 - w) * self.need[self.row, i] + w * self.need[self.row, i + 1]


def base_designs(target: str = "0.99", sub: str = "0", families=dp.FAMILIES[:2], shorts=tuple(SHORT)) -> list[dict]:
    """Cheapest designs of results/main_base.csv, each once per assumed effect of extra UF area, with the selection
    bases that chose it."""
    import csv

    from run_studies import OUT

    out = {}
    with open(OUT / "main_base.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["target"], r["subsurface_cap_trains"]) != (target, sub) or r["family"] not in families or r["short_recovery"] not in shorts:
                continue
            d = tuple(int(r[k]) for k in ("daf_uf_trains", "subsurface_trains", "med_units", "msf_units", "site_b_trains"))
            key = (float(r["dc_share"]), r["short_recovery"], r["family"], d, float(r["uf_area"]), float(r["storage_days"]))
            row = out.setdefault(key, {"dc": key[0], "short": key[1], "family": key[2], "design": d, "uf_area": key[4], "days": key[5],
                                       "capital_musd": float(r["capital_musd"]), "lifecycle_musd": float(r["lifecycle_musd"]), "chosen_on": []})
            row["chosen_on"].append(r["basis"])
    return [{**v, "chosen_on": " and ".join(v["chosen_on"])} for v in out.values()]


def label(d: dict) -> dict:
    """The columns that name a design of base_designs in a result file."""
    k = d["design"]
    return {"dc_share": d["dc"], "short_recovery": d["short"], "family": d["family"], "chosen_on": d["chosen_on"],
            "daf_uf_trains": k[0], "uf_area": d["uf_area"], "subsurface_trains": k[1], "med_units": k[2], "storage_days": d["days"]}


def area_factor(d: dict, hazard: str) -> float:
    """Effective UF area of a base design in ``hazard``: in full in severe blooms, by the assumed share in short ones."""
    return 1.0 if hazard == "oil" else round(1.0 + (1.0 if hazard == "severe_bloom" else SHORT[d["short"]]) * (d["uf_area"] - 1.0), 5)


# --- Designs, storage and cost -----------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def design_array(sub_max: int = 2, site_b: tuple = (0,), msf_max: int = 6, med_unit: float = P.med_unit_capacity,
                 mixed: bool = True, normal_demand: float = P.normal_demand, msf_unit: float = P.msf_unit_capacity) -> np.ndarray:
    """Designs that deliver normal demand at long-run availability."""
    if med_unit == P.med_unit_capacity and msf_unit == P.msf_unit_capacity:
        D = np.array(list(design_list(sub_max, site_b, msf_max)), dtype=float)
    else:
        top = int(P.capacity / med_unit)
        D = np.array([(k1, k2, m, n, k3) for k1 in range(17) for k2 in range(sub_max + 1) for k3 in site_b
                      for m in range(top + 1) for n in range(msf_max + 1)
                      if (k1 + k2 + k3) * P.train_capacity + m * med_unit + n * msf_unit <= P.capacity * (1 + 1e-9)],
                     dtype=float)
    if not mixed:
        D = D[(D[:, 2] == 0) | (D[:, 3] == 0)]
    normal = shares(D, 1.0, med_unit, msf_unit)[1] * P.capacity
    return D[normal >= normal_demand]


@lru_cache(maxsize=12)
def cached_draws(dc: float, n: int = N_DRAWS, seed: int = SEED, items: tuple = ()) -> dict:
    return draws_for(dc, n, seed=seed, **dict(items))


def with_area(x: dict, e: float) -> dict:
    """The draws with the DAF + UF factor multiplied by the effective area ``e``, up to full output."""
    return x if e == 1.0 or "daf_uf" not in x else {**x, "daf_uf": np.minimum(1.0, x["daf_uf"] * e)}


def table(dc: float, D: np.ndarray, x: dict, eta_short: float, eta_severe: float = 1.0, areas=AREAS, p=None,
          target: float = STRICT, shape: str = "plateau", med_unit: float = P.med_unit_capacity,
          hazards=HAZARD_KEYS, msf_unit: float = P.msf_unit_capacity) -> dict:
    """Storage needed by every design and UF area over the target hazards, in the column format of design_pricing."""
    def need(h, e, rows):
        y = with_area(x[h], e)
        if p is None:
            return need_ratio(D[rows], dc, y, h, (target,), shape, med_unit=med_unit, msf_unit=msf_unit)[:, 0]
        return profile_ratio(D[rows], dc, y, h, p, (target,), med_unit=med_unit, msf_unit=msf_unit)[:, 0]

    everything = np.arange(len(D))
    oil = need("oil", 1.0, everything) if "oil" in hazards else np.zeros(len(D))
    done, cols = {}, []
    for o in areas:
        rows = everything if o == 1.0 else np.flatnonzero(D[:, 0] > 0)
        want = oil[rows]
        for h, eta in (("severe_bloom", eta_severe), ("short_bloom", eta_short)):
            if h not in hazards:
                continue
            e = round(1.0 + eta * (o - 1.0), 5)
            if (h, e) not in done:
                got = np.full(len(D), np.inf)
                got[rows] = need(h, e, rows)
                done[h, e] = got
            want = np.maximum(want, done[h, e][rows])
        cols.append(np.column_stack([np.full(rows.size, o), D[rows], want]))
    a = np.concatenate(cols)
    t = dict(zip(("o", "k1", "k2", "m", "n", "k3", "need"), a.T))
    t["dc"], t["med_unit"], t["msf_unit"] = dc, med_unit, msf_unit
    return t


def size(t: dict, step: float = STEP, top: float = dp.STORAGE_TOP) -> dict:
    """Round the storage up to ``step`` days (at least the existing tanks), drop designs above ``top`` and list each
    thermal design with both steam supplies. MED units of another size are written as an equal number of base units."""
    held = P.storage / (t["dc"] * P.capacity)
    days = np.maximum(np.ceil(np.round(t["need"] / step, 9)) * step if step else t["need"], held)
    ok = np.isfinite(days) & (days <= top + 1e-9)
    thermal = (t["m"] + t["n"]) > 0
    idx = np.concatenate([np.flatnonzero(ok), np.flatnonzero(ok & thermal)])
    out = {k: t[k][idx] for k in ("o", "k1", "k2", "m", "n", "k3", "need")}
    out["units"], out["msf_count"] = out["m"], out["n"]
    out["n"] = out["n"] * t.get("msf_unit", P.msf_unit_capacity) / P.msf_unit_capacity
    out["m"] = out["m"] * t["med_unit"] / P.med_unit_capacity
    out["days"] = days[idx]
    out["boiler"] = np.concatenate([np.zeros(ok.sum()), np.ones((ok & thermal).sum())])
    out["dc"] = t["dc"]
    out["family"] = (out["m"] > 0) + 2 * (out["n"] > 0)
    return out


def price(s: dict, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """design_pricing.price plus the premium of trains at a second site (assumption_study.design_cost)."""
    cap, life = dp.price(s, p)
    if np.any(s["k3"]):
        from resdesal import economics as ec

        b = PREMIUM["site_b"] * COSTS.swro_capex * s["k3"] * P.train_capacity / 1e6
        cap, life = cap + b, life + b * (1.0 + p["fixed_om"] * ec.annuity_factor(p["rate"], p["life_years"]))
    return cap, life


def cheapest(s: dict, p: dict = dp.BASE, sub: int = 0, max_area: float = dp.MAX_AREA, steam: str | None = None,
             families=dp.FAMILIES[:3], top: float = dp.STORAGE_TOP) -> dict:
    """{(family, basis): cheapest design}, as design_pricing.cheapest."""
    cap, life = price(s, p)
    ok = (s["k2"] <= sub) & (s["o"] <= max_area) & (s["days"] <= top + 1e-9)
    if steam:
        ok &= (s["family"] == 0) | (s["boiler"] == (steam == "boiler"))
    out = {}
    for code, fam in enumerate(dp.FAMILIES):
        idx = np.flatnonzero(ok & (s["family"] == code))
        if fam not in families or not idx.size:
            continue
        for basis, cost in (("capital", cap), ("lifecycle", life)):
            i = idx[np.lexsort((cap[idx], cost[idx]))[0]]
            out[fam, basis] = {
                "cost_musd": float(cost[i]), "capital_musd": float(cap[i]), "lifecycle_musd": float(life[i]),
                "daf_uf_trains": int(s["k1"][i]), "uf_area": float(s["o"][i]), "subsurface_trains": int(s["k2"][i]),
                "med_units": int(s["units"][i]), "msf_units": int(s["msf_count"][i]), "site_b_trains": int(s["k3"][i]),
                "storage_days": round(float(s["days"][i]), 6), "steam": "-" if code == 0 else "boiler" if s["boiler"][i] else "CCGT"}
    return out


def pairs(best: dict, families=dp.FAMILIES[:2]) -> dict:
    return {b: tuple(best[f, b]["cost_musd"] if (f, b) in best else None for f in families) for b in dp.BASES}


def text(best: dict, families=dp.FAMILIES[:2]) -> str:
    """'capital pair, lifecycle pair' for printing."""
    return "  ".join("/".join("none" if v is None else f"{v:.0f}" for v in pairs(best, families)[b]) for b in dp.BASES)
