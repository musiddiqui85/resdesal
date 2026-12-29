"""Figures 2, 3 and 5 to 9 of the paper, written to figures/round2/.

    PYTHONPATH=src python scripts/make_figures_round2.py

fig7_cost_fronts (Fig. 6): least extra cost against the coverage target. fig8_response_map (Fig. 7): cost with MED minus cost without, over fixed
outputs of DAF + UF and thermal units in short blooms. fig_uf_map (Fig. 9): the same margin over the effect and the cost of extra UF area.
fig_response_sets (Fig. 8): coverage of designs held fixed while the unknown responses change. fig3_event and fig5_breakeven: Figs. 3
and 5 with the base designs (extra UF area without effect) and prices. Costs are USD million, 2023 US$.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "round2"
FIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["RESDESAL_FIG_DIR"] = str(FIG_DIR)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from make_figures import COLOR, INK, MM, MUTED, WIDTH, finish, panel, read, save  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

RO, MED = COLOR["A1"], COLOR["A4"]
LEVELS = [-300, -100, -50, -25, 0, 25, 50, 100, 300]
CMAP = ListedColormap(["#8a5a00", "#c98500", "#eda100", "#f7d58a", "#bcd6f5", "#86b6ef", "#2a78d6", "#104281"])
CMAP.set_over("#104281")
CMAP.set_under("#8a5a00")
NORM = BoundaryNorm(LEVELS, CMAP.N)
BASES = (("capital", "Extra capital cost"), ("lifecycle", "Extra lifecycle cost"))
DEMAND = (("0.4", "40% critical demand"), ("0.5", "50% critical demand"))
CBAR = "Cost with MED minus cost without thermal units (USD million)"


def fronts() -> None:
    rows = read("main_fronts.csv")
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 138 * MM), layout="constrained", sharex=True)
    targets = sorted({float(r["target"]) for r in rows})
    for i, (dc, dn) in enumerate(DEMAND):
        for j, (basis, name) in enumerate(BASES):
            ax = axs[i, j]
            for fam, color in (("No thermal", RO), ("With MED", MED)):
                y = {}
                for short in ("none", "all"):
                    v = {float(r["target"]): float(r["cost_musd"]) for r in rows
                         if (r["dc_share"], r["basis"], r["family"], r["short_recovery"], r["subsurface_cap_trains"]) == (dc, basis, fam, short, "0")}
                    y[short] = [v.get(t, np.nan) for t in targets]
                x = np.arange(len(targets))
                label = "Without thermal units" if fam == "No thermal" else "With MED"
                ax.fill_between(x, y["all"], y["none"], color=color, alpha=0.18, lw=0)
                ax.plot(x, y["none"], "-o", color=color, ms=3.2, label=f"{label}, extra UF area has no effect")
                ax.plot(x, y["all"], "--o", color=color, ms=3.2, mfc="white", label=f"{label}, extra UF area works fully")
            ax.set_xticks(np.arange(len(targets)), [f"{100 * t:g}" for t in targets])
            ax.set_ylim(bottom=0)
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.set_ylabel(f"{name} (USD million)")
            if i == 1:
                ax.set_xlabel("Coverage target (% of simulated events)")
            panel(ax, "abcd"[2 * i + j], dn)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=7.5)
    finish(fig, list(axs.flat))
    save(fig, "fig7_cost_fronts")


def _map(ax, x, y, z):
    def edges(v):
        d = np.diff(v) / 2
        return np.r_[v[0] - d[0], v[:-1] + d, v[-1] + d[-1]]

    m = ax.pcolormesh(edges(x), edges(y), z, cmap=CMAP, norm=NORM, rasterized=True)
    if np.nanmin(z) < 0 < np.nanmax(z):
        ax.contour(x, y, np.ma.masked_invalid(np.clip(z, -50, 50)), levels=[0], colors=INK, linewidths=0.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    return m


def response_map() -> None:
    rows = read("main_map.csv")
    fig, axs = plt.subplots(2, 4, figsize=(WIDTH, 92 * MM), layout="constrained", sharex=True, sharey=True)
    ro, th = (np.array(sorted({float(r[k]) for r in rows})) for k in ("f_daf_uf", "f_thermal"))
    m = None
    for i, (basis, name) in enumerate(BASES):
        for j, (dc, short) in enumerate((d, s) for d in ("0.4", "0.5") for s in ("none", "all")):
            ax, z = axs[i, j], np.full((th.size, ro.size), np.nan)
            for r in rows:
                if (r["dc_share"], r["short_recovery"]) == (dc, short):
                    a, b = r[f"No thermal_{basis}"], r[f"With MED_{basis}"]
                    # Beyond 20 days of storage no design exists: drawn at the end of the scale of the family that is left.
                    v = np.nan if not a and not b else -999.0 if not a else 999.0 if not b else float(b) - float(a)
                    z[np.searchsorted(th, float(r["f_thermal"])), np.searchsorted(ro, float(r["f_daf_uf"]))] = v
            ax.set_facecolor(MUTED)
            m = _map(ax, ro, th, z)
            ax.add_patch(plt.Rectangle((0.1, 0.8), 0.7, 0.2, fill=False, ec=INK, lw=0.9, ls=(0, (3, 2)), zorder=4))
            ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
            ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"])
            ax.set_aspect("equal")
            head = f"{100 * float(dc):.0f}% demand,\nextra UF {'no effect' if short == 'none' else 'works fully'}"
            ax.set_title(head if i == 0 else "", fontsize=7.5, loc="left")
            ax.text(0.95, 0.06, "abcdefgh"[4 * i + j], transform=ax.transAxes, fontsize=8.5, weight="bold", ha="right", color="white" if i else INK)
        axs[i, 0].set_ylabel(f"{name}\nThermal output kept")
    fig.supxlabel("Output kept by DAF + UF at normal area in short blooms (assumed value, share of normal)", fontsize=8)
    fig.colorbar(m, ax=axs, orientation="vertical", ticks=LEVELS, extend="both", shrink=0.85, label=CBAR)
    save(fig, "fig8_response_map")


def uf_map() -> None:
    rows = [r for r in read("main_ufmap.csv") if r["subsurface_cap_trains"] == "0"]
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 118 * MM), layout="constrained", sharex=True, sharey=True)
    x, y = (np.array(sorted({float(r[k]) for r in rows})) for k in ("uf_effect", "uf_area_cost"))
    m = None
    for i, (dc, dn) in enumerate(DEMAND):
        for j, (basis, name) in enumerate(BASES):
            ax, z = axs[i, j], np.full((y.size, x.size), np.nan)
            for r in rows:
                if (r["dc_share"], r["basis"]) == (dc, basis):
                    z[np.searchsorted(y, float(r["uf_area_cost"])), np.searchsorted(x, float(r["uf_effect"]))] = float(r["margin_musd"])
            m = _map(ax, 100 * x, 100 * y, z)
            ax.axhline(9, color=INK, lw=0.8, ls=(0, (3, 2)))
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_yticks([4, 8, 12, 16, 20])
            if i == 1:
                ax.set_xlabel("Lost output that extra UF area recovers\nin short blooms (assumed, % of full effect)")
            if j == 0:
                ax.set_ylabel("Cost of extra UF area\n(% of SWRO capital per normal area)")
            ax.set_title(f"$\\bf{{{'abcd'[2 * i + j]}}}$  {name}, {dn}", fontsize=8, loc="left")
    fig.colorbar(m, ax=axs, orientation="vertical", ticks=LEVELS, extend="both", shrink=0.8, label=CBAR)
    save(fig, "fig_uf_map")


def response_sets() -> None:
    """Share of response sets met by designs held fixed, per band of DAF + UF output."""
    rows = read("knowledge_bands.csv")
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 84 * MM), layout="constrained", sharey=True)
    show = (("No thermal", "none", RO, "-", RO, "Without thermal units, chosen for no effect of extra UF"),
            ("No thermal", "all", RO, "--", "white", "Without thermal units, chosen for full effect of extra UF"),
            ("With MED", "none", MED, "-", MED, "With MED, chosen for no effect of extra UF"),
            ("With MED", "all", MED, "--", "white", "With MED, chosen for full effect of extra UF"))
    for ax, (dc, dn), letter in zip(axs, DEMAND, "ab"):
        for fam, short, color, ls, mfc, label in show:
            v = [r for r in rows if (r["dc_share"], r["family"], r["short_recovery"]) == (dc, fam, short) and "lifecycle" in r["chosen_on"]]
            ax.plot(range(len(v)), [100 * float(r["coverage_mean"]) for r in v], ls=ls, marker="o", ms=3.4, color=color, mfc=mfc, label=label)
        ax.axhline(99, color=INK, lw=0.8, ls=(0, (1, 2)))
        ax.set_xticks(range(len(v)), [f"{100 * float(r['daf_uf_short_from']):.0f}–{100 * float(r['daf_uf_short_to']):.0f}" for r in v])
        ax.set_xlabel("Output kept by DAF + UF in short blooms (assumed, %)")
        ax.grid(axis="y")
        panel(ax, letter, dn)
    axs[0].set_ylabel("Mean coverage over response sets (%)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=7.5)
    finish(fig, list(axs))
    save(fig, "fig_response_sets")


def event() -> None:
    """Fig. 3 with the cheapest designs to build at the base site and 40% critical demand, extra UF area without effect."""
    names = {"No thermal": "Strengthened RO and storage (no thermal)", "With MED": "With MED"}
    rows = [{**r, "family": names[r["family"]], "basis": "capital_musd"} for r in read("main_base.csv")
            if r["family"] in names and (r["dc_share"], r["target"], r["basis"], r["short_recovery"], r["subsurface_cap_trains"])
            == ("0.4", "0.99", "capital", "none", "0")]
    assert len(rows) == 2 and all(float(r["uf_area"]) == 1.0 for r in rows)

    def place(fig, name):  # the larger storage moves the curves, so two kinds of label need a new place
        for t in fig.axes[1].texts:
            if t.get_text().startswith("Storage") and "2.5" not in t.get_text():
                t.set_x(42.5)
            elif t.get_text().startswith("Unserved"):
                t.set_y(4.0)
        save(fig, name)

    with patch.object(mf, "read", lambda name: rows if name == "design_best.csv" else read(name)), patch.object(mf, "save", place):
        mf.fig_event()


def breakeven() -> None:
    """Fig. 5 with the prices of the fixed options (scripts/remaining_tables_study.py)."""
    label = {r["measure"][:2]: r["measure"] for r in read("costs_breakeven.csv")}
    basis = {r["measure"]: r["basis"] for r in read("costs_breakeven.csv")}
    rows = [{"measure": label[r["option"][:2]], "basis": basis[label[r["option"][:2]]], "tstar_capex_d": r["tstar_capital_d"],
             "tstar_lifecycle_d": r["tstar_lifecycle_d"], "surviving": float(r["capital_per_surviving"])}
            for r in read("option_costs.csv") if r["capital_per_surviving"]]
    measures = [SimpleNamespace(label=r["measure"], capex_per_surviving=lambda v=r["surviving"]: v) for r in rows]

    def rename(fig, name):  # the 8% is a premium over the baseline filters of a new plant, so it is not called a retrofit
        a, b = fig.axes[:2]
        a.set_yticks(a.get_yticks(), [t.get_text().replace("DAF+UF retrofit", "DAF + UF") for t in a.get_yticklabels()])
        for t in b.get_legend().get_texts():
            t.set_text(t.get_text().replace("DAF+UF retrofit", "DAF + UF"))
        save(fig, name)

    with patch.object(mf, "read", lambda name: rows if name == "costs_breakeven.csv" else read(name)), patch.object(mf, "save", rename), \
            patch.object(mf.ec, "measures", lambda: measures):
        mf.fig_breakeven()


def events() -> None:
    """Fig. 2. The labels carry reference numbers only when the paper is built with it."""
    path = ROOT / "manuscript" / "P1 revision round 2" / "ref_numbers.json"
    if not path.exists():  # labels without reference numbers
        mf.fig_events()
        return
    numbers = json.loads(path.read_text(encoding="utf-8"))
    cite = mf.cite_text
    with patch.object(mf, "cite_text", lambda keys, _: cite(keys, numbers)):
        mf.fig_events()


if __name__ == "__main__":
    for f in (fronts, response_map, uf_map, response_sets, event, breakeven, events):
        if not sys.argv[1:] or f.__name__ in sys.argv[1:]:
            f()
