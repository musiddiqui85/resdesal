"""Coverage and cost of a complete design that you choose (Section 3.3 of the paper).

    python examples/04_custom_design.py                                   # the cheapest to build with MED at 99%, Table 5
    python examples/04_custom_design.py --daf 16 --med 0 --storage 12.7   # the cheapest without thermal units
    python examples/04_custom_design.py --daf 16 --med 0 --uf-area 1.75 --uf-effect 1 --storage 8.1

A design replaces part of the 16 baseline RO trains with protected or diverse capacity at the same nominal
capacity: DAF + UF ahead of some trains, MED units of 29,630 m³/d and MSF units of 92,600 m³/d, and storage in days
of critical demand. A subsurface intake for 1 or 2 trains (6.25 or 12.5% of capacity) is a site case. The DAF + UF
trains may have up to 1.75 times the normal UF area. How much of the loss in a short bloom that extra area recovers is
not known, so --uf-effect sets it (0 none, 1 all). It works fully in severe blooms. The design is scored as in
scripts/main_comparison_study.py: coverage in each target hazard from 50,000 draws with the paper's seed, the lower end
of its exact 95% interval, and the extra cost over the reference plant in 2023 USD (25 years at 7%), storage included.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from assumption_study import draws_for  # noqa: E402
from design_pricing import BASE, interval, price  # noqa: E402
from design_study import TARGET_HAZARDS, option_for  # noqa: E402
from run_studies import N_DRAWS  # noqa: E402

from resdesal import GCRP600  # noqa: E402
from resdesal.architectures import HAZARDS  # noqa: E402
from resdesal.montecarlo import evaluate  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--daf", type=int, default=10, help="RO trains with DAF + UF (0-16)")
ap.add_argument("--uf-area", type=float, default=1.0, help="UF area of those trains, times normal (1-1.75)")
ap.add_argument("--uf-effect", type=float, default=0.0, help="share of the short-bloom loss that extra UF area recovers (0-1)")
ap.add_argument("--sub", type=int, default=0, help="trains' worth of capacity on a subsurface intake (0-2)")
ap.add_argument("--med", type=int, default=5, help="MED units")
ap.add_argument("--msf", type=int, default=0, help="MSF units")
ap.add_argument("--storage", type=float, default=5.5, help="storage in days of critical demand (at least 2.5)")
ap.add_argument("--steam", choices=("ccgt", "boiler"), default="ccgt", help="steam for the thermal units")
ap.add_argument("--dc", type=float, default=0.4, help="critical demand as a share of capacity")
ap.add_argument("--draws", type=int, default=N_DRAWS)
args = ap.parse_args()

P = GCRP600
option = option_for(args.daf, args.sub, args.med, "A5" if args.steam == "boiler" else "A4", n=args.msf)
normal = sum(a.capacity * a.availability for a in option.assets)
extra = args.uf_area - 1.0
gain = {"severe_bloom": 1.0 + extra, "short_bloom": 1.0 + args.uf_effect * extra, "oil": 1.0}

print(f"Design: DAF + UF on {args.daf} of 16 trains with {args.uf_area:g} times the normal UF area, subsurface intake on "
      f"{args.sub}, {args.med} MED and {args.msf} MSF units ({args.steam} steam), {args.storage:g} days of storage, "
      f"critical demand {args.dc:.0%} of capacity")
print(f"Normal output at long-run availability: {normal:,.0f} m³/d "
      f"({'meets' if normal >= P.normal_demand else 'does NOT meet'} normal demand of {P.normal_demand:,.0f})\n")
for h in TARGET_HAZARDS:
    x = draws_for(args.dc, args.draws, uf_oversize=gain[h])[h]
    met = int(np.sum(evaluate(option, HAZARDS[h], x).shortfall <= x["fill"] * args.storage))  # tanks 50-100% full at onset
    print(f"  {HAZARDS[h].label:<40} coverage {met / args.draws:.2%}, lower end of the interval {interval(met, args.draws)[0]:.2%}")
row = dict(o=args.uf_area, k1=args.daf, k2=args.sub, m=args.med, n=args.msf, days=args.storage, boiler=args.steam == "boiler")
capital, lifecycle = price({**{k: np.array([float(v)]) for k, v in row.items()}, "dc": args.dc}, BASE)
print(f"\nExtra cost over the reference plant: USD {capital[0]:.0f} million of capital, "
      f"USD {lifecycle[0]:.0f} million over the plant's life")

# Expected for the default design (Table 5): coverage 100.00% / 99.23% / 99.10%, USD 294 million of capital and
# USD 696 million over the plant's life.
