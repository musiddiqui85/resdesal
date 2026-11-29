"""Economic study: the cost inputs over their sourced ranges, one at a time and all together.

    PYTHONPATH=src python scripts/economic_study.py

Coverage does not depend on cost, so every feasible design in results/design_enumeration.csv (99% target) is
repriced, as in scripts/cost_sensitivity.py, and the cheapest design of each family is reselected. The margin is the
cost of the cheapest design with MED minus that of the cheapest design without thermal units (USD million, 2023
US$): negative when designs with MED are cheaper.

1. One at a time: each input is swept over its sourced range on a grid, with the others at base, and the value at
   which a margin changes sign is found by bisection (economic_sweep.csv, economic_switching.csv).
2. All together: every input is drawn independently over its range, 10,000 times, from its own random stream. The
   main draws are triangular, with the mode at the best-sourced base value (economic_mc.csv). Uniform draws over the
   same ranges, from the same random numbers, are the check (economic_mc_uniform.csv). The summary gives, for each
   law, the share of draws in which each family is cheapest, percentiles of the margins and the rank correlation of
   each input with each margin (economic_mc_summary.csv).

Thermal availability changes only the share of the year in which the energy premium is paid here. Its effect on
coverage is in the base designs, which use 0.90. The ranges and their sources are in
research/ECONOMIC_INPUTS_SOURCES.md.
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cost_sensitivity import BASE, best, feasible  # noqa: E402
from run_studies import OUT, SEED  # noqa: E402

from resdesal.params import to_price_year  # noqa: E402

N_DRAWS = 10_000
MC_SEED = SEED + 31  # own stream (7, 11, 13, 17 and SEED + 4 are used elsewhere)
SHARES = ("0.4", "0.5")
BASES = ("capital", "lifecycle")
DISTS = ("triangular", "uniform")


def _inp(label, keys, low, high, unit, source):
    keys = keys if isinstance(keys, tuple) else (keys,)
    return {"label": label, "keys": keys, "base": BASE[keys[0]], "low": low, "high": high, "unit": unit,
            "source": source}


# Sourced ranges (2023 US$). The base of each lies inside its range.
INPUTS = [
    _inp("SWRO capital", "swro_capex", 1_120.0, 1_750.0, "USD per m³/d",
         "Eight GCC water-only IWPs closed 2019-2024 (Jubail 3A, 3B, Shuaibah 3, Taweelah, Mirfa 2, Rabigh 4, Hassyan, "
         "Shuqaiq 3). Yanbu 4 left out: its cost includes a 39 km pipeline"),
    _inp("MED capital", "med_capex", 1_768.0, 3_388.0, "USD per m³/d", "World Bank 2019, MED-TVC range"),
    _inp("MSF capital", "msf_capex", 2_504.0, 4_566.0, "USD per m³/d", "World Bank 2019, MSF range"),
    _inp("Storage capital", "storage_capex", 130.0, 205.0, "USD per m³",
         "Kuwait West Funaitees, DEWA Hatta, Lusaily, Nakhali, Juranah"),
    _inp("DAF + UF premium", "daf_premium", 0.05, 0.18, "share of SWRO capital", "Data sheet E12"),
    _inp("Subsurface intake premium", "sub_premium", 0.045, 0.20, "share of SWRO capital", "Data sheet E13"),
    _inp("Steam penalty, MED", "steam_penalty", 8.4, 15.5, "kWh per m³",
         "Arunachalam et al. 2026 (steam only, PR 15.8-10.1); Zeitoun et al. 2023"),
    _inp("Steam penalty, MSF", "msf_steam_penalty", 8.9, 17.2, "kWh per m³", "Arunachalam et al. 2026"),
    _inp("Electricity price", "power_price", 0.032, 0.064, "USD per kWh",
         "Saudi intensive-consumption tariff 12-24 halalas; industrial 23 halalas from 2027"),
    _inp("Value of lost CCGT output", "steam_power_price", 0.015, 0.061, "USD per kWh",
         "Fuel alone at the regulated gas price; SPPC CCGT IPP tariffs 2024 (0.045-0.046, gas included); industrial tariff"),
    _inp("Gas price", "gas_price", 2.15, 9.0, "USD per MMBtu",
         "Regulated 2.15 (Platts 2025); KAPSARC equilibrium and LNG shadow prices up to 9"),
    _inp("Discount rate (real)", "rate", 0.03, 0.10, "per year", "IEA/NEA 2020; KAPSARC 2024 (Saudi 7.19%)"),
    _inp("Economic life", "life_years", 20.0, 30.0, "years", "World Bank 2019; Caldera et al. 2018"),
    _inp("Thermal availability", ("a_med", "a_msf"), 0.88, 0.95, "share of the year",
         "SWCC Al-Jubail MSF II 0.90; World Bank 2019 0.95"),
    _inp("Boiler efficiency (HHV)", "boiler_eff", 0.80, 0.90, "", "US EPA 2013; Danish Energy Agency"),
    _inp("Boiler capital", "boiler_usd_per_kw", 80.0, 170.0,
         "USD per kW of fuel", "Danish Energy Agency datasheets (about 86-118); US EPA 2013 escalated (168)"),
    _inp("SWRO energy", "ro_energy", 2.8, 5.4, "kWh per m³", "Jubail 3A claim; Al Dur; World Bank 2019"),
    _inp("MED electricity", "med_electricity", 1.2, 2.5, "kWh per m³", "World Bank 2019; Arunachalam et al. 2026"),
    _inp("Fixed O&M", "fixed_om", 0.015, 0.04, "share of capital per year", "IRENA 2012; Caldera et al. 2018"),
    _inp("Storage O&M", "storage_om", 0.005, 0.02, "share of capital per year",
         "Caldera et al. 2018; SFWMD 2023"),
    _inp("DAF + UF running cost", "daf_opex", 0.01, 0.06, "USD per m³", "Kim et al. 2020; IAEA DEEP 5; World Bank"),
]


def margins(rows: list[dict], p: dict) -> dict[tuple[str, str], float | None]:
    """MED minus no-thermal cost of the cheapest designs, per share and basis (USD million)."""
    out = {}
    for dc in SHARES:
        b = best(rows, p, dc)
        for basis in BASES:
            nt, med = b.get(("No thermal", basis)), b.get(("With MED", basis))
            out[dc, basis] = med["value"] - nt["value"] if nt and med else None
    return out


def cheapest(rows: list[dict], p: dict) -> dict[tuple[str, str], str]:
    out = {}
    for dc in SHARES:
        b = best(rows, p, dc)
        for basis in BASES:
            fams = {f: v["value"] for (f, k), v in b.items() if k == basis}
            out[dc, basis] = min(fams, key=fams.get)
    return out


def _with(inp: dict, value: float) -> dict:
    return {**BASE, **{k: value for k in inp["keys"]}}


def sweep(rows: list[dict], inputs=INPUTS, points=None, n: int = 21) -> list[dict]:
    """Margins and cheapest family with one input at a time on a grid over its range."""
    out = []
    for inp in inputs:
        grid = points if points is not None else sorted(set(np.linspace(inp["low"], inp["high"], n)) | {inp["base"]})
        for v in grid:
            p = _with(inp, float(v))
            m, c = margins(rows, p), cheapest(rows, p)
            for (dc, basis), val in m.items():
                out.append({"input": inp["label"], "value": float(v), "dc_share": dc, "basis": basis,
                            "margin_musd": val, "cheapest_family": c[dc, basis]})
    return out


def switching(rows: list[dict], inputs=INPUTS, tol: float = 1e-4) -> list[dict]:
    """Value in the range at which each margin changes sign, by bisection, or why there is none."""
    out = []
    for inp in inputs:
        lo_m, hi_m = margins(rows, _with(inp, inp["low"])), margins(rows, _with(inp, inp["high"]))
        for key in lo_m:
            a, b = lo_m[key], hi_m[key]
            row = {"input": inp["label"], "dc_share": key[0], "basis": key[1], "low": inp["low"], "high": inp["high"],
                   "margin_at_low": a, "margin_at_high": b, "switching_value": None}
            if a is None or b is None:
                row["note"] = "no design without thermal units at one end"
            elif (a < 0) == (b < 0):
                row["note"] = "with MED cheaper across the range" if a < 0 else "without thermal units cheaper across the range"
            else:
                lo, hi = inp["low"], inp["high"]
                while hi - lo > tol * max(1.0, abs(hi)):
                    mid = 0.5 * (lo + hi)
                    m = margins(rows, _with(inp, mid))[key]
                    if m is not None and (m < 0) == (a < 0):
                        lo = mid
                    else:
                        hi = mid
                row["switching_value"] = 0.5 * (lo + hi)
                row["note"] = "with MED cheaper below" if a < 0 else "with MED cheaper above"
            out.append(row)
    return out


def _quantile(u: float, lo: float, c: float, hi: float, dist: str) -> float:
    """Inverse distribution function: uniform over [lo, hi], or triangular with its mode at the base c."""
    if hi <= lo:
        return c
    if dist == "uniform":
        return lo + u * (hi - lo)
    fc = (c - lo) / (hi - lo)
    if u < fc:
        return lo + np.sqrt(u * (hi - lo) * (c - lo))
    return hi - np.sqrt((1.0 - u) * (hi - lo) * (hi - c))


def draw_inputs(n: int = N_DRAWS, seed: int = MC_SEED, inputs=INPUTS, dist: str = "triangular") -> list[dict]:
    """n independent draws of every input over its range, tied keys moving together.

    Triangular draws (the default) peak at the best-sourced base value. Uniform draws use the same random numbers,
    so the two laws can be compared draw by draw.
    """
    if dist not in DISTS:
        raise ValueError(f"unknown distribution {dist!r}")
    rng = np.random.default_rng(seed)
    u = rng.random((n, len(inputs)))
    draws = []
    for i in range(n):
        p = dict(BASE)
        for j, inp in enumerate(inputs):
            v = float(_quantile(u[i, j], inp["low"], inp["base"], inp["high"], dist))
            for k in inp["keys"]:
                p[k] = v
        draws.append(p)
    return draws


def evaluate_draws(rows: list[dict], draws: list[dict]) -> list[dict]:
    return [{"margins": margins(rows, p), "cheapest": cheapest(rows, p)} for p in draws]


def _chunk(args):
    return evaluate_draws(feasible(), args)


def margin_stats(m: np.ndarray) -> dict:
    """Share of draws with MED cheaper, mean and percentiles of the margins, ignoring draws without a margin."""
    ok = m[~np.isnan(m)]
    return {"share_med_cheaper_than_no_thermal": float(np.mean(ok < 0)), "margin_mean": float(np.mean(ok)),
            **{f"margin_p{q}": float(np.percentile(ok, q)) for q in (5, 25, 50, 75, 95)}}


def monte_carlo(n: int = N_DRAWS, seed: int = MC_SEED, dist: str = "triangular") -> tuple[list[dict], list[dict]]:
    draws = draw_inputs(n, seed, dist=dist)
    chunks = [draws[i:i + 200] for i in range(0, n, 200)]
    with ProcessPoolExecutor() as pool:
        results = [r for part in pool.map(_chunk, chunks) for r in part]
    rows_out = []
    for p, r in zip(draws, results):
        row = {inp["label"]: p[inp["keys"][0]] for inp in INPUTS}
        for (dc, basis), m in r["margins"].items():
            row[f"margin_{dc}_{basis}"] = m
            row[f"cheapest_{dc}_{basis}"] = r["cheapest"][dc, basis]
        rows_out.append(row)
    summary = []
    for dc in SHARES:
        for basis in BASES:
            m = np.array([r[f"margin_{dc}_{basis}"] if r[f"margin_{dc}_{basis}"] is not None else np.nan
                          for r in rows_out])
            fams = [r[f"cheapest_{dc}_{basis}"] for r in rows_out]
            ok = ~np.isnan(m)
            stats = margin_stats(m)
            entry = {"distribution": dist, "dc_share": dc, "basis": basis, "draws": n,
                     "share_med_cheaper_than_no_thermal": stats.pop("share_med_cheaper_than_no_thermal"),
                     "share_no_design_without_thermal": float(np.mean(~ok)),
                     **{f"share_cheapest_{f.lower().replace(' ', '_')}": fams.count(f) / n
                        for f in ("No thermal", "With MED", "With MSF", "With MED and MSF")},
                     **stats}
            ranks_m = np.argsort(np.argsort(m[ok]))
            for inp in INPUTS:
                x = np.array([r[inp["label"]] for r in rows_out])[ok]
                entry[f"rank_corr_{inp['keys'][0]}"] = float(np.corrcoef(np.argsort(np.argsort(x)), ranks_m)[0, 1])
            summary.append(entry)
    return rows_out, summary


def write(name: str, rows: list[dict]) -> None:
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    rows = feasible()
    write("economic_inputs.csv", [{k: (", ".join(v) if k == "keys" else v) for k, v in i.items()} for i in INPUTS])
    write("economic_sweep.csv", sweep(rows))
    sw = switching(rows)
    write("economic_switching.csv", sw)
    summary = []
    for dist in DISTS:
        draws, s = monte_carlo(dist=dist)
        write("economic_mc.csv" if dist == "triangular" else f"economic_mc_{dist}.csv", draws)
        summary += s
    write("economic_mc_summary.csv", summary)
    for s in summary:
        print(f"{s['distribution']:10s} {s['dc_share']} {s['basis']:9s} MED cheaper than no thermal in {100 * s['share_med_cheaper_than_no_thermal']:.1f}% "
              f"of draws; margin p5/p50/p95 {s['margin_p5']:.0f}/{s['margin_p50']:.0f}/{s['margin_p95']:.0f}")
    for r in sw:
        if r["switching_value"] is not None:
            print(f"switch: {r['input']} {r['dc_share']} {r['basis']} at {r['switching_value']:.4g} ({r['note']})")
    print(f"Wrote economic_*.csv to {OUT}")


if __name__ == "__main__":
    main()
