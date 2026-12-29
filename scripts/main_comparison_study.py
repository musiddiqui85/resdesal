"""Main comparison of the paper (Sections 3.3 to 3.5).

    PYTHONPATH=src python scripts/main_comparison_study.py [base] [ufmap] [fronts] [cases] [map] [threshold] [draws] [regret] [seeds]

Basis: costs of scripts/design_pricing.py, UF area up to 1.75 times normal, up to 20 days of storage in steps
of 0.1 day, selection on the lower end of the 95% interval of coverage. Extra UF area recovers severe-bloom losses
in full and none, half or all of short-bloom losses. The base site has no subsurface intake. Writes
results/main_*.csv:

- main_base.csv: cheapest designs per family for the 95 and 99% targets at three sites (Table 5), main_check.csv: their
  coverage on 200,000 fresh draws.
- main_fronts.csv: least cost against the coverage target (Fig. 6).
- main_cases.csv: assumption and cost cases (Tables 6 and S14).
- main_map.csv: cheapest cost over fixed DAF + UF and thermal output in short blooms (Fig. 7).
- main_ufmap.csv: cost with and without MED over the effect and the cost of extra UF area (Fig. 9).
- main_threshold.csv: DAF + UF output below which designs with MED are cheaper.
- main_draws.csv: joint cost draws. main_regret.csv: designs held fixed over the cost draws.
- main_seeds.csv: selection repeated on other random draws.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_basis_study as cb  # noqa: E402
import cost_sensitivity as cs  # noqa: E402
import design_pricing as dp  # noqa: E402
import robust_selection_study as rs  # noqa: E402
import round2_model as rm  # noqa: E402
from assumption_study import DRAW_KEYS, SEEDS  # noqa: E402
from assumption_study import CASES as ASSUMPTIONS  # noqa: E402
from design_study import FRONT_TARGETS  # noqa: E402
from run_studies import N_DRAWS, P  # noqa: E402
from storage_unit_study import draw_table, margins, summary  # noqa: E402
from uf_sites_study import COST_CASES  # noqa: E402

from resdesal.screening import refill_time  # noqa: E402

SITES = (0, 1, 2)
FAMILIES = dp.FAMILIES


def base() -> tuple[list[dict], list[dict]]:
    out = []
    for dc in dp.DCS:
        x = rm.cached_draws(dc)
        for target in (0.95, 0.99):
            for short, eta in rm.SHORT.items():
                s = rm.size(rm.table(dc, rm.design_array(), x, eta, target=dp.bound_target(N_DRAWS, target)))
                for sub in SITES:
                    for (fam, basis), r in rm.cheapest(s, dp.BASE, sub, families=FAMILIES).items():
                        d = np.array([[r[k] for k in ("daf_uf_trains", "subsurface_trains", "med_units", "msf_units", "site_b_trains")]], float)
                        out_normal = float(rm.shares(d, 1.0)[1][0]) * P.capacity
                        volume = r["storage_days"] * dc * P.capacity
                        out.append({"dc_share": dc, "target": target, "short_recovery": short, "subsurface_cap_trains": sub,
                                    "family": fam, "basis": basis, **r, "storage_m3": volume, "spare_output_m3d": out_normal - P.normal_demand,
                                    "refill_from_empty_d": float(refill_time(volume, out_normal, P.normal_demand))})
    keys = sorted({rs.design_key(r) for r in out if r["target"] == 0.99})
    with ProcessPoolExecutor(max_workers=10) as pool:
        return out, list(pool.map(rs._check, keys, chunksize=2))


def fronts() -> list[dict]:
    out = []
    targets = tuple(dp.bound_target(N_DRAWS, t) for t in FRONT_TARGETS)
    for dc in dp.DCS:
        x = rm.cached_draws(dc)
        for short, eta in rm.SHORT.items():
            for target, strict in zip(FRONT_TARGETS, targets):
                s = rm.size(rm.table(dc, rm.design_array(mixed=False), x, eta, target=strict))
                for sub in (0, 2):
                    for (fam, basis), r in rm.cheapest(s, dp.BASE, sub).items():
                        out.append({"dc_share": dc, "target": target, "short_recovery": short, "subsurface_cap_trains": sub,
                                    "family": fam, "basis": basis, **r})
    return out


# Cases of the first version that the revised comparison replaces: UF area is a design variable, sites are a main condition, and the
# two reduced design spaces repeat old drafts.
DROPPED = {"No subsurface intake", "Subsurface intake cap 6.25% (one train)", "No MSF in the design space (before 3 Nov 2026)",
           "MED capped at 12 units (draft v0.5)", "UF area 25% above design", "UF area 50% above design", "UF area doubled"}


def cost_cases() -> list[tuple[str, dict, str | None]]:
    out = [(name, ch, None) for name, ch in COST_CASES.items() if name != "Base costs"] + [(cb.OWN_BOILER, {}, "boiler")]
    for label, key, values in cs.CASES:
        for v in values:
            ch = dict(v) if isinstance(v, dict) else {key: v}
            if "heat integration" in label:
                continue  # now the tie-in cases
            out.append((f"{label}: {v[key] if isinstance(v, dict) else v:g}", ch, None))
    return out


def cases() -> list[dict]:
    out = []

    def add(kind, name, dc, short, s, p=dp.BASE, steam=None, sites=(0, 2)):
        for sub in sites:
            for (fam, basis), r in rm.cheapest(s, p, sub, steam=steam).items():
                out.append({"kind": kind, "case": name, "dc_share": dc, "short_recovery": short, "subsurface_cap_trains": sub,
                            "family": fam, "basis": basis, **r})

    for dc in dp.DCS:
        for name, kw in ASSUMPTIONS:
            if name in DROPPED:
                continue
            x = rm.cached_draws(dc, items=tuple((k, v) for k, v in kw.items() if k in DRAW_KEYS))
            sub = kw.get("sub_max", 2)
            D = rm.design_array(sub, kw.get("site_b", (0,)), mixed=False, normal_demand=kw.get("normal_demand", P.normal_demand))
            p = rm.params(ro_delay=kw["daf_delay"]) if "daf_delay" in kw else None
            for short, eta in rm.SHORT.items():
                s = rm.size(rm.table(dc, D, x, eta, p=p, shape=kw.get("shape", "plateau")))
                add("assumption", name, dc, short, s, sites=(sub,) if sub > 2 else (0, 2))
                if name == "Base case":
                    for label, ch, steam in cost_cases():
                        add("cost", label, dc, short, s, cb.inputs(ch), steam)
    return out


# --- Response map and threshold ----------------------------------------------------------------------------------------

F_RO = np.round(np.arange(0.0, 1.0001, 0.05), 3)
F_TH = np.round(np.arange(0.0, 1.0001, 0.05), 3)


class Responses:
    """Cheapest designs with DAF + UF and thermal output fixed in short blooms. Up to ``sub_max`` trains may use a subsurface
    intake (none at the base site)."""

    def __init__(self, dc: float, sub_max: int = 0):
        self.dc, x = dc, rm.cached_draws(dc)
        self.D = rm.design_array(sub_max=sub_max, mixed=False)
        self.oil = rm.need_ratio(self.D, dc, x["oil"], "oil")[:, 0]
        self.severe = {o: rm.need_ratio(self.D, dc, rm.with_area(x["severe_bloom"], o), "severe_bloom")[:, 0] for o in rm.AREAS}
        self.short = rm.FixedNeeds(self.D, dc, x["short_bloom"])

    def sized(self, f_ro: float, f_th: float, eta: float) -> dict:
        cols = []
        for o in rm.AREAS:
            keep = np.ones(len(self.D), bool) if o == 1.0 else self.D[:, 0] > 0
            want = np.maximum.reduce([self.oil, self.severe[o], self.short(f_ro * (1.0 + eta * (o - 1.0)), f_th)])
            cols.append(np.column_stack([np.full(keep.sum(), o), self.D[keep], want[keep]]))
        t = dict(zip(("o", "k1", "k2", "m", "n", "k3", "need"), np.concatenate(cols).T))
        t["dc"], t["med_unit"] = self.dc, P.med_unit_capacity
        return rm.size(t)

    def best(self, f_ro: float, f_th: float, eta: float, p=dp.BASE) -> dict:
        return rm.cheapest(self.sized(f_ro, f_th, eta), p, 0)


def response_map() -> list[dict]:
    out = []
    for dc in dp.DCS:
        model = Responses(dc)
        for short, eta in rm.SHORT.items():
            for a in F_RO:
                for b in F_TH:
                    best = model.best(float(a), float(b), eta)
                    row = {"dc_share": dc, "short_recovery": short, "f_daf_uf": a, "f_thermal": b}
                    for fam in FAMILIES[:3]:
                        for basis in dp.BASES:
                            row[f"{fam}_{basis}"] = best[fam, basis]["cost_musd"] if (fam, basis) in best else None
                    out.append(row)
    return out


THRESHOLD_COSTS = {"Base costs": {}, "Conventional MED": cb.CONVENTIONAL, "MED-TVC, 15.5 kWh/m³": dict(steam_penalty=15.5),
                   "UF at 4% per normal area": dict(uf_area_cost=0.04), "UF at 20% per normal area": dict(uf_area_cost=0.20),
                   "Storage at USD 130 per m³": dict(storage_capex=130.0), "Storage at USD 205 per m³": dict(storage_capex=205.0)}


def _threshold_rows(model: Responses, f_th: float) -> list[dict]:
    dc, out, grid = model.dc, [], np.round(np.arange(0.0, 0.801, 0.01), 3)
    for short, eta in rm.SHORT.items():
        tables = [model.sized(float(f), f_th, eta) for f in grid]
        for sub in SITES:
            for name, ch in THRESHOLD_COSTS.items() if sub == 0 else [("Base costs", {})]:
                p, found = cb.inputs(ch), {b: [] for b in dp.BASES}
                for s in tables:
                    for b, (ro, med) in rm.pairs(rm.cheapest(s, p, sub)).items():
                        found[b].append(med is not None and (ro is None or med < ro))
                for b, wins in found.items():
                    hit = np.flatnonzero(wins)
                    out.append({"dc_share": dc, "thermal_output": f_th, "short_recovery": short, "subsurface_cap_trains": sub, "costs": name,
                                "basis": b, "med_cheaper_up_to": float(grid[hit[-1]]) if hit.size else None,
                                "share_of_10_80_range": float(np.mean(np.array(wins)[(grid >= 0.10) & (grid <= 0.80)])),
                                "single_switch": bool(hit.size == 0 or np.all(np.diff(hit) == 1))})
    return out


def threshold() -> list[dict]:
    """Highest DAF + UF output in short blooms at which a design with MED costs less than any design without thermal units,
    with outputs fixed. Read on a 1% grid from 0 to 80%, the top of the assumed range."""
    return [r for model in (Responses(dc, sub_max=2) for dc in dp.DCS) for f_th in (0.5, 0.8, 0.9, 1.0) for r in _threshold_rows(model, f_th)]


def _uf_map_rows(dc: float, eta: float) -> list[dict]:
    s = rm.size(rm.table(dc, rm.design_array(mixed=False, msf_max=0), rm.cached_draws(dc), eta))
    return [{"dc_share": dc, "uf_effect": eta, "uf_area_cost": cost, "subsurface_cap_trains": sub, "basis": basis,
             "no_thermal_musd": ro, "with_med_musd": med, "margin_musd": med - ro}
            for cost in (round(0.02 * i, 2) for i in range(2, 11)) for sub in (0, 2)
            for basis, (ro, med) in rm.pairs(rm.cheapest(s, {**dp.BASE, "uf_area_cost": cost}, sub)).items()]


def uf_map() -> list[dict]:
    """Cost with and without MED over the effect of extra UF area in short blooms and its cost."""
    tasks = [(dc, round(0.1 * i, 1)) for dc in dp.DCS for i in range(11)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        return [r for rows in pool.map(_uf_map_rows, *zip(*tasks)) for r in rows]


# --- Cost draws ----------------------------------------------------------------------------------------------------------

def _sized(dc: float, eta: float) -> dict:
    return rm.size(rm.table(dc, rm.design_array(mixed=False), rm.cached_draws(dc), eta))


def draws() -> list[dict]:
    out = []
    with ProcessPoolExecutor(max_workers=10) as pool:
        for rho in cb.RHOS:
            sample = cb.draw(rho)
            for dc in dp.DCS:
                for short, eta in rm.SHORT.items():
                    s = _sized(dc, eta)
                    for sub in (SITES if rho == 0.0 else (0,)):
                        out += [{"rho": rho, "dc_share": dc, "short_recovery": short, "subsurface_cap_trains": sub, **r}
                                for r in summary(margins(s, sub, sample, pool))]
    return out


def _regret(args):
    s, sample = args
    total, regret, worst, n_best = (np.zeros((2, s["o"].size)) for _ in range(4))
    for p in sample:
        for j, c in enumerate(dp.price(s, p)):
            r = c - c.min()
            total[j] += c
            regret[j] += r
            worst[j] = np.maximum(worst[j], r)
            n_best[j, np.argmin(c)] += 1
    return total, regret, worst, n_best


def regret() -> list[dict]:
    """Designs held fixed over the joint cost draws: expected cost and regret, at 0% subsurface intake."""
    out, sample = [], cb.draw(0.0)
    with ProcessPoolExecutor(max_workers=10) as pool:
        for dc in dp.DCS:
            for short in ("none", "all"):
                s = draw_table(_sized(dc, rm.SHORT[short]), 0)
                parts = list(pool.map(_regret, [(s, sample[i:i + 500]) for i in range(0, len(sample), 500)]))
                n = len(sample)
                mean, reg = (sum(q[i] for q in parts) / n for i in (0, 1))
                worst, share = np.maximum.reduce([q[2] for q in parts]), sum(q[3] for q in parts) / n
                cap, life = dp.price(s, dp.BASE)
                for fam in (0, 1):
                    idx = np.flatnonzero(s["family"] == fam)
                    for rule, score in (("least expected lifecycle cost", mean[1]), ("least largest lifecycle regret", worst[1]),
                                        ("least expected capital cost", mean[0])):
                        i = idx[np.argmin(score[idx])]
                        out.append({"dc_share": dc, "short_recovery": short, "family": FAMILIES[fam], "rule": rule,
                                    "daf_uf_trains": int(s["k1"][i]), "uf_area": s["o"][i], "med_units": int(s["units"][i]),
                                    "storage_days": round(float(s["days"][i]), 3), "steam": "boiler" if s["boiler"][i] else "CCGT",
                                    "base_capital_musd": cap[i], "base_lifecycle_musd": life[i], "mean_capital_musd": mean[0, i],
                                    "mean_lifecycle_musd": mean[1, i], "mean_lifecycle_regret_musd": reg[1, i],
                                    "largest_lifecycle_regret_musd": worst[1, i], "share_cheapest_lifecycle": share[1, i]})
    return out


def seeds() -> list[dict]:
    out = []
    for seed in SEEDS:
        for dc in dp.DCS:
            for short, eta in rm.SHORT.items():
                s = rm.size(rm.table(dc, rm.design_array(sub_max=0, mixed=False), rm.cached_draws(dc, seed=seed), eta))
                for (fam, basis), r in rm.cheapest(s, dp.BASE, 0).items():
                    out.append({"seed": seed, "dc_share": dc, "short_recovery": short, "family": fam, "basis": basis, **r})
    return out


PARTS = {"ufmap": uf_map, "fronts": fronts, "cases": cases, "map": response_map, "threshold": threshold, "draws": draws, "regret": regret, "seeds": seeds}


def main(parts: list[str]) -> None:
    import time

    for name in parts or ["base", *PARTS]:
        start = time.time()
        if name == "base":
            rows, check = base()
            dp.write("main_base.csv", rows)
            dp.write("main_check.csv", check)
        else:
            rows = PARTS[name]()
            dp.write(f"main_{name}.csv", rows)
        print(f"{name}: {len(rows)} rows, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
