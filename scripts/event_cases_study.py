"""Event shape, restart, tank strategy, demand, losses and discharge limit (Sections 3.5, 3.6 and S28).

    PYTHONPATH=src python scripts/event_cases_study.py [cases] [fixed] [discharge]

Basis as scripts/main_comparison_study.py, site without a subsurface intake. The event is integrated exactly with
round2_model.profile_ratio (checked against the time-stepping simulator of Section S13). Writes:

- results/event_cases_best.csv: cheapest designs in each case, with up to 60 days of storage (20 in the base).
- results/event_cases_fixed.csv: coverage of the base designs, kept as they are, and the storage they would need.
- results/discharge_best.csv: cheapest designs with a limited tank discharge rate, for all hazards and blooms alone.
- results/discharge_needs.csv: discharge rate and storage that the base designs need, per hazard, including blackouts.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_pricing as dp  # noqa: E402
import round2_model as rm  # noqa: E402
from run_studies import N_DRAWS, P, SEED  # noqa: E402

from resdesal.architectures import HAZARDS  # noqa: E402
from resdesal.montecarlo import sample_inputs  # noqa: E402

TOP = 60.0
# (group, case, event parameters, draw options). Lengths marked "assumed" in the notes have no published source.
CASES = [
    ("Base", "Base case", {}, {}),
    ("Falling output", "DAF + UF loses 25% of its output by the end of the event", dict(fall_ro=0.25), {}),
    ("Falling output", "DAF + UF loses 50% of its output by the end of the event", dict(fall_ro=0.50), {}),
    ("Falling output", "DAF + UF loses 50% and thermal units 25%", dict(fall_ro=0.50, fall_th=0.25), {}),
    ("Falling output", "DAF + UF and thermal units both lose 50%", dict(fall_ro=0.50, fall_th=0.50), {}),
    ("Second outage", "Half as long, 3 days after the restart", dict(pulse=0.5, pulse_gap=3.0), {}),
    ("Second outage", "Half as long, 14 days after the restart", dict(pulse=0.5, pulse_gap=14.0), {}),
    ("Restart", "One failed restart, 1 day up and 1 day down", dict(fails=1, fail_up=1.0, fail_down=1.0), {}),
    ("Restart", "Two failed restarts, 2 days up and 3 days down each", dict(fails=2, fail_up=2.0, fail_down=3.0), {}),
    ("Release hold", "1 day", dict(hold=1.0), {}),
    ("Release hold", "2 days", dict(hold=2.0), {}),
    ("Release hold", "3 days", dict(hold=3.0), {}),
    ("Tanks", "Filled for 7 days after a bloom warning", dict(warn=7.0), {}),
    ("Tanks", "Filled for 14 days after a bloom warning", dict(warn=14.0), {}),
    ("Tanks", "Always full at onset", {}, dict(fill=(1.0, 1.0))),
    ("Tanks", "At least 90% full at onset", {}, dict(fill=(0.9, 1.0))),
    ("Tanks", "At least 70% full at onset", {}, dict(fill=(0.7, 1.0))),
    ("Tanks", "Half full at onset", {}, dict(fill=(0.5, 0.5))),
    ("Tanks", "Dead storage 17.5%, 74 to 100% full", dict(dead=0.175), dict(fill=(0.74, 1.0))),
    ("Tanks", "Dead storage 17.5%, 50 to 100% full", dict(dead=0.175), {}),
    ("Demand", "Critical demand 10% higher in the event", dict(demand=0.10), {}),
    ("Demand", "Daily cycle of 30% around critical demand", dict(cycle=0.30), {}),
    ("Demand", "Cut from normal to critical demand after 1 day", dict(late=1.0), {}),
    ("Demand", "Cut from normal to critical demand after 3 days", dict(late=3.0), {}),
    ("Losses", "5% of critical demand lost", dict(demand=0.05), {}),
]


def _draws(dc: float, options: dict) -> dict:
    return rm.cached_draws(dc, items=tuple(options.items()))


def cases() -> list[dict]:
    out = []
    D = rm.design_array(sub_max=0, msf_max=0)
    for group, name, kw, options in CASES:
        for dc in dp.DCS:
            for short, eta in rm.SHORT.items():
                s = rm.size(rm.table(dc, D, _draws(dc, options), eta, p=rm.params(**kw)), top=TOP)
                for (fam, basis), r in rm.cheapest(s, dp.BASE, 0, top=TOP).items():
                    out.append({"group": group, "case": name, "dc_share": dc, "short_recovery": short, "family": fam, "basis": basis, **r})
    return out


def fixed() -> list[dict]:
    out = []
    for d in rm.base_designs():
        for group, name, kw, options in CASES:
            x, row = _draws(d["dc"], options), {"group": group, "case": name, **rm.label(d)}
            need = 0.0
            for h in rm.HAZARD_KEYS:
                r = rm.draw_ratios(d["design"], d["dc"], rm.with_area(x[h], rm.area_factor(d, h)), h, rm.params(**kw))
                row[f"coverage_{h}"] = float(np.mean(r <= d["days"] + 1e-9))
                need = max(need, float(np.partition(r, rm.order(rm.STRICT, r.size))[rm.order(rm.STRICT, r.size)]))
            row.update(coverage_lowest=min(row[f"coverage_{h}"] for h in rm.HAZARD_KEYS), storage_needed_days=need,
                       extra_storage_days=max(need - d["days"], 0.0),
                       extra_storage_musd=max(need - d["days"], 0.0) * d["dc"] * P.capacity * dp.BASE["storage_capex"] / 1e6)
            out.append(row)
    return out


# --- Discharge -------------------------------------------------------------------------------------------------

def discharge() -> list[dict]:
    out = []
    for hazards, name in ((rm.HAZARD_KEYS, "blooms and oil closure"), (rm.HAZARD_KEYS[:2], "blooms only")):
        for sub in (0, 2):
            D = rm.design_array(sub_max=sub, msf_max=0)
            for limit in (0.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
                for dc in dp.DCS:
                    for short in ("none", "all"):
                        s = rm.size(rm.table(dc, D, rm.cached_draws(dc), rm.SHORT[short], p=rm.params(discharge=limit), hazards=hazards))
                        best = rm.cheapest(s, dp.BASE, sub) if s["o"].size else {}
                        for fam in dp.FAMILIES[:2]:
                            for basis in dp.BASES:
                                r = best.get((fam, basis), {"cost_musd": None})
                                out.append({"hazards": name, "subsurface_cap_trains": sub, "discharge_limit": limit or None, "dc_share": dc,
                                            "short_recovery": short, "family": fam, "basis": basis, **r})
    return out


def discharge_needs() -> list[dict]:
    """Per base design: the discharge rate that 99% of events need (deficit rate at its highest) and what blackouts need."""
    out = []
    x_b = sample_inputs(HAZARDS["grid_blackout"], N_DRAWS, SEED, dc_share=(0.4, 0.4))
    x_b.setdefault("restart_fraction", np.ones(N_DRAWS))
    x_b.setdefault("derate", np.zeros(N_DRAWS))
    for d in rm.base_designs():
        part, normal = rm.shares(np.array([d["design"]], float), d["dc"])
        row = rm.label(d)
        x = rm.cached_draws(d["dc"])
        for h in rm.HAZARD_KEYS:
            sigma = part[0] @ rm.factors(rm.with_area(x[h], rm.area_factor(d, h)), h)
            rate = np.maximum(1.0 - sigma, 0.0)
            row[f"discharge_rate_{h}"] = float(np.partition(rate, rm.order(0.99, rate.size))[rm.order(0.99, rate.size)])
        peak = rm.draw_ratios(d["design"], d["dc"], x_b, "oil") * x_b["fill"]  # nothing runs in a blackout
        row.update(blackout_longest_days=float(peak.max()), blackout_half_full_days=0.5 * d["days"],
                   blackout_coverage=float(np.mean(peak <= d["days"] * x_b["fill"])),
                   critical_flow_m3d=d["dc"] * P.capacity, pump_power_mw=0.30 * d["dc"] * P.capacity / 24 / 1000,
                   pump_backup_musd=0.30 * d["dc"] * P.capacity / 24 * 1040 / 1e6)
        x_o = x["oil"]
        r = rm.draw_ratios(d["design"], d["dc"], x_o, "oil")
        for name, fill in (("sampled", x_o["fill"]), ("full", 1.0), ("half", 0.5)):
            v = r * x_o["fill"] / fill
            row[f"oil_need_{name}_tanks_days"] = float(np.partition(v, rm.order(0.99, v.size))[rm.order(0.99, v.size)])
            row[f"oil_longest_{name}_tanks_days"] = float(v.max())
        out.append(row)
    return out


PARTS = {"cases": (("event_cases_best.csv", cases),), "fixed": (("event_cases_fixed.csv", fixed),),
         "discharge": (("discharge_best.csv", discharge), ("discharge_needs.csv", discharge_needs))}

if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        for file, run in PARTS[part]:
            t0 = time.time()
            rows = run()
            dp.write(file, rows)
            print(f"{file}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
