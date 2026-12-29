# resdesal: resilience screening of large seawater desalination plants

resdesal is the Python package behind the paper

> M. Usama Siddiqui and Syed M. Zubair, *Screening the resilience of large seawater desalination plants to algal
> blooms and oil spills: a least-cost comparison of storage, reverse osmosis, and thermal diversity*
> (manuscript submitted to *Desalination*).

Version 2.0.0 holds the code, data and results of the revised paper. The base plant has no subsurface intake, the
area of the ultrafiltration (UF) membranes is a design variable, storage goes up to 20 days in steps of 0.1 day, a
design is selected on the lower end of the 95% interval of its coverage, and costs are in constant 2023 USD.

The repository also holds the data and results of the paper: the compiled outage events, the 2026 Israeli plant
reports, every model output behind the tables and figures, and the scripts that produce them.

It asks a practical question for a large seawater reverse osmosis (SWRO) plant: which combination of product
storage, strengthened RO (dissolved air flotation with ultrafiltration, a subsurface intake, a second site) and
thermal units (MED, MSF) keeps critical demand supplied through an algal bloom, an oil spill or a power failure at
least cost. It does this in four steps:

1. **Dependency paths.** Every production asset depends on a chain of nodes (intake, pretreatment, power, steam).
   A hazard gives each node a survival factor, and an asset delivers its normal output times the product of the
   factors on its path.
2. **Water balance.** A closed-form storage–yield balance of the plant's product storage over one event, with
   start-up delay, a recovery ramp and a derated restart, gives the peak cumulative shortfall and the unserved
   water. A time-stepping simulator checks it.
3. **Coverage.** Monte Carlo sampling of each hazard gives the share of events in which critical demand is met.
4. **Least cost at equal service.** Every complete design that delivers the same normal demand is priced
   (capital and lifecycle), and the cheapest that reaches a coverage target is selected.

This is a screening method. The output that each process keeps in a bloom is largely assumed, and costs and rankings
apply to the reference plant only.

The default plant is the synthetic GCRP-600 reference plant (600,000 m³/d, Saudi Gulf coast) described in the
paper. Its values are in `src/resdesal/params.py` and `src/resdesal/architectures.py`, and any of them can be
changed.

## Install

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
python -m pytest                   # runs the tests
```

Only `numpy` is needed for the package itself. The scripts of the revised comparison also need `numba` and `scipy`. `SALib` is needed for the sensitivity indices in
`scripts/run_studies.py`, and `matplotlib` and `pillow` for the figures. `requirements-lock.txt` pins the exact
versions used for the paper.

## Worked examples

| Example | What it shows | Run time |
|---|---|---|
| [`01_storage_and_surviving_production.py`](examples/01_storage_and_surviving_production.py) | One day of storage bridges 2.5 days of critical demand, and the production that must survive outages of 3–120 days | instant |
| [`02_one_event.py`](examples/02_one_event.py) | Supply, cumulative shortfall and unserved water over one short bloom | instant |
| [`03_option_coverage.py`](examples/03_option_coverage.py) | Monte Carlo coverage of the fixed-size options A0–A7 in five hazards | about 10 s |
| [`04_custom_design.py`](examples/04_custom_design.py) | Coverage and cost of a complete design you choose on the command line | about 2 s |
| [`05_change_an_assumption.py`](examples/05_change_an_assumption.py) | How the output kept by DAF + UF in a picoplankton bloom changes coverage | about 5 s |

```bash
python examples/01_storage_and_surviving_production.py
python examples/04_custom_design.py --daf 16 --med 0 --uf-area 1.75 --uf-effect 1 --storage 8.1
```

## Using the package

```python
from resdesal import GCRP600, bridge_days, required_sigma
from resdesal.architectures import HAZARDS, build
from resdesal.montecarlo import evaluate, sample_inputs

P = GCRP600
print(bridge_days(P.storage, P.critical_demand))            # 2.5 days of critical demand
print(required_sigma(55, P.storage, P.critical_demand))     # 0.95 of critical demand must survive a 55-day outage

option = build("A4", 0.45)                                  # 45% of capacity as MED units on turbine steam
x = sample_inputs(HAZARDS["short_bloom"], 20_000, seed=1, dc_share=(0.4, 0.4))
print(evaluate(option, HAZARDS["short_bloom"], x).met.mean())   # share of sampled short blooms covered
```

[docs/model.md](docs/model.md) explains each part of the model and names the function that implements it.

## Changing the inputs

- **Plant and costs:** `resdesal/params.py` (`ReferencePlant`, `Costs`) and the constants at the top of
  `resdesal/economics.py`. Both are frozen dataclasses or module constants, so a case is a copy made with
  `dataclasses.replace`.
- **Hazards and survival factors:** `resdesal/architectures.py`, `HAZARDS`. Each range is a `Spread(low, base,
  high)`. Example 05 shows how to fix one.
- **Prices of the comparison:** `BASE` in `scripts/design_pricing.py` (2023 USD, extra UF area, steam connection).
- **Designs:** `option_for(daf_trains, subsurface_trains, med_units, steam, n=msf_units)` in `scripts/design_study.py`
  and `price(...)` in `scripts/design_pricing.py`. Example 04 uses them.

## Data

`data/` holds the inputs compiled from published sources.

- `events.csv`: documented outages and closures of seawater desalination plants in blooms and oil spills,
  1997–2026, with the reported duration, the evidence level and the source of each (Table 2 and Fig. 2 of the
  paper).
- `israel2026_plants.csv` and `israel2026_output.csv`: shutdown, restart and reported output of the Israeli plants
  in the 2026 bloom, from news reports (Section 2.7 and Section S16 of the paper).
- `bloom_exposure_daily.csv`: daily satellite chlorophyll at the plant sites (Section S20).

The data sheet of the GCRP-600 reference plant, with a source and status for every value, is Supplementary
Material S2 of the paper. Its values are the ones in `src/resdesal/params.py` and `src/resdesal/architectures.py`.

## Reproducing the results

`results/` holds every model output of the paper. The scripts below rewrite it, and the figure scripts write
`figures/`. Run them from the repository root, in this order, because later steps read the files of earlier
ones. On Windows, set `PYTHONPATH` with `set PYTHONPATH=src` first and leave it out of each line.

**1. Fixed options, event data and the first version of the comparison.** The revised comparison reuses the cases,
cost inputs and draws of these scripts, and the tests check it against their results.

```bash
PYTHONPATH=src python scripts/run_studies.py
PYTHONPATH=src python scripts/design_study.py
PYTHONPATH=src python scripts/holdout_check.py
PYTHONPATH=src python scripts/assumption_study.py
PYTHONPATH=src python scripts/cost_sensitivity.py
PYTHONPATH=src python scripts/msf_threshold.py
PYTHONPATH=src python scripts/israel2026_hindcast.py --compute-only
PYTHONPATH=src python scripts/bloom_exposure.py
PYTHONPATH=src python scripts/expected_shortage.py
PYTHONPATH=src python scripts/pair_study.py
PYTHONPATH=src python scripts/unit_states.py
PYTHONPATH=src python scripts/unit_states.py select
PYTHONPATH=src python scripts/economic_study.py
PYTHONPATH=src python scripts/regret_study.py
```

**2. The comparison of the revised paper.**

```bash
PYTHONPATH=src python scripts/uf_area_study.py
PYTHONPATH=src python scripts/design_pricing.py
PYTHONPATH=src python scripts/cost_basis_study.py
PYTHONPATH=src python scripts/uf_sites_study.py
PYTHONPATH=src python scripts/robust_selection_study.py
PYTHONPATH=src python scripts/main_comparison_study.py
PYTHONPATH=src python scripts/storage_unit_study.py
PYTHONPATH=src python scripts/event_cases_study.py
PYTHONPATH=src python scripts/knowledge_study.py
PYTHONPATH=src python scripts/frequency_adverse_study.py
PYTHONPATH=src python scripts/remaining_tables_study.py
```

**3. Figures.**

```bash
PYTHONPATH=src python scripts/make_figures.py
PYTHONPATH=src python scripts/make_figures_round2.py
PYTHONPATH=src python scripts/make_si_figures.py
```

| Script of part 2 | Writes to `results/` | Used in the paper |
|---|---|---|
| `uf_area_study.py` | `uf_area_needs`, `uf_area_best`, `uf_area_threshold` | UF area on the costs of the first version, a check |
| `design_pricing.py` | `design_needs` (storage that every design needs) | Input of the scripts below |
| `cost_basis_study.py` | `cost_basis_cases`, `cost_basis_switch`, `cost_basis_draws` | Effect of the price basis alone, Sections S11 and S26 |
| `uf_sites_study.py` | `uf_sites_best`, `uf_sites_map`, `uf_sites_draws` | The same with UF area and site conditions, in half-day storage steps |
| `robust_selection_study.py` | `robust_needs`, `robust_best`, `robust_check` | Whole-unit outages, Section S22 |
| `main_comparison_study.py` | `main_base`, `main_check`, `main_fronts`, `main_cases`, `main_map`, `main_ufmap`, `main_threshold`, `main_draws`, `main_regret`, `main_seeds` | Tables 5 and 6, Figs. 6, 7 and 9, Sections 3.3 to 3.5, Tables S14, S20, S21, S24, S25, S31 and S33 |
| `storage_unit_study.py` | `storage_steps_best`, `storage_steps_draws`, `med_units_best`, `msf_units_best` | Section S27, Table S32 |
| `event_cases_study.py` | `event_cases_best`, `event_cases_fixed`, `discharge_best`, `discharge_needs` | Sections 3.5 and 3.6, Section S28, Tables S34 and S35 |
| `knowledge_study.py` | `knowledge_sets`, `knowledge_fixed`, `knowledge_bands` | Section 3.4, Fig. 8, Section S29, Table S36 |
| `frequency_adverse_study.py` | `frequency_events`, `frequency_annual`, `frequency_designs`, `adverse_steps`, `adverse_best` | Section 3.3, Section S21, Tables S7, S17 and S18 |
| `remaining_tables_study.py` | `option_costs`, `cost_limits`, `cost_joint_round2`, `pairs_round2`, `stress_round2` | Table 4, Fig. 5, Tables S5, S7, S13, S15, S19 and S23 |

| Script of part 1 | Writes to `results/` | Used in the paper |
|---|---|---|
| `run_studies.py` | `table3_sigma`, `costs_breakeven`, `gas_sensitivity`, `mc_summary`, `mc_summary_dc_range`, `storage_sweep`, `dc_sweep`, `pretreatment_threshold`, `robust_sizing`, `a3_conditional`, `matched_thermal`, `oil_thermal_sensitivity`, `sobol_*` | Fixed options, Fig. 4, Fig. S2, Table S6, Section S19 |
| `israel2026_hindcast.py --compute-only` | `israel2026_hindcast`, `israel2026_fits`, `israel2026_shortfall` | Section 2.7, Section S16 |
| `bloom_exposure.py` | `exposure_seasons`, `exposure_ranking`, `exposure_pairs`, `exposure_ranking_saudi`, `exposure_pairs_saudi` (from `data/bloom_exposure_daily.csv`) | Section S20, Fig. S3 |
| `design_study.py`, `holdout_check.py`, `assumption_study.py`, `cost_sensitivity.py`, `msf_threshold.py`, `expected_shortage.py`, `pair_study.py`, `unit_states.py`, `economic_study.py`, `regret_study.py` | `design_*` (not `design_needs`), `refill_selected`, `holdout_check`, `survival_map`, `response_grid`, `assumption_sensitivity`, `seed_spread`, `stress_cases`, `cost_sensitivity`, `cost_switching`, `cost_joint`, `boiler_only`, `cost_pairs`, `msf_threshold`, `expected_shortage*`, `pair_cases`, `unit_states*`, `economic_*`, `regret_*` | First version of the comparison (12.5% subsurface intake, normal UF area). Replaced in the revised paper by part 2 |

| Figure | File in `figures/` |
|---|---|
| 1, 4 and S2 | `fig1_framework`, `fig4_design_map`, `fig6_monte_carlo` (`make_figures.py`) |
| 2, 3 and 5 | `round2/fig2_events`, `round2/fig3_event`, `round2/fig5_breakeven` (`make_figures_round2.py`) |
| 6, 7, 8 and 9 | `round2/fig7_cost_fronts`, `round2/fig8_response_map`, `round2/fig_response_sets`, `round2/fig_uf_map` (`make_figures_round2.py`) |
| S1 and S3 | `figS1_*`, `figS3_*` (`make_si_figures.py`) |

The other files that `make_figures.py` writes belong to the first version of the paper.

The random seed (20261102) is fixed in `scripts/run_studies.py`. On 12 cores, the base case of
`main_comparison_study.py` (`python scripts/main_comparison_study.py base`, Table 5) takes about 2 minutes. It writes files
that are identical, byte for byte, to those in this repository with the versions in `requirements-lock.txt` (Python 3.14,
Windows 11). The scripts that score every design from the start (`design_study.py`, `assumption_study.py`, `design_pricing.py`,
`uf_area_study.py`, and `robust_selection_study.py`) are the slow ones. On other platforms or package versions,
floating-point details may change the last digits of some values.

Many scripts take the parts to run as arguments (see the first lines of each), and any script can be run on its own once
the files it reads exist.

`results/israel2026_forecast.json` is not an output. It is a forecast of when two Israeli plants would return to
full output, frozen on 3 November 2026 before later plant reports were read. With `--compute-only` the hindcast
never rewrites it.

Some names in the code and results need a word. `round2` marks the files of the revised comparison. `submitted` and
`SUBMITTED` mean the costs and rules of the first version of the paper. In the hindcast files, "P1" (for example
`p1_low`) means the model of the paper.

The labels of Fig. 2 carry the reference numbers of the paper only when the paper is built with it, so the
figure drawn here has the same events without the numbers.

## Repository layout

```
src/resdesal/        the package
  params.py            reference plant and costs (GCRP-600)
  screening.py         closed-form relations: storage, surviving production needed, break-even event length
  architectures.py     design options A0-A7, dependency paths and the six hazards
  montecarlo.py        sampling of the hazards and the exact peak shortfall of many events at once
  waterbalance.py      time-stepping water-balance simulator used for verification
  economics.py         cost of surviving capacity, energy premiums and lifecycle cost
scripts/             the studies, the design comparison and the figures of the paper
  design_pricing.py    storage needs and prices of every design, with UF area
  round2_model.py      fast coverage code of the revised comparison
data/                documented outage events and the 2026 Israeli plant reports
results/             every model output of the paper
examples/            five worked examples
tests/               unit tests (pytest)
docs/                the model and where the code implements it
```

## Citation

If you use this code, please cite the paper:

> Siddiqui, M. U., & Zubair, S. M. (2026). Screening the resilience of large seawater desalination plants to algal
> blooms and oil spills: a least-cost comparison of storage, reverse osmosis, and thermal diversity. Manuscript
> submitted to *Desalination*.

```bibtex
@unpublished{siddiqui2026resilience,
  author = {Siddiqui, M. Usama and Zubair, Syed M.},
  title  = {Screening the resilience of large seawater desalination plants to algal blooms and oil spills: a
            least-cost comparison of storage, reverse osmosis, and thermal diversity},
  note   = {Manuscript submitted to Desalination},
  year   = {2026}
}
```

The same reference is in [CITATION.cff](CITATION.cff), which GitHub shows as "Cite this repository".

## Licence

- Code (`src/`, `scripts/`, `examples/`, `tests/`): [MIT licence](LICENSE). You may use, modify and
  redistribute it, including commercially, provided the copyright notice is kept.
- Data and results (`data/`, `results/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA.md).
  You may share and adapt them for any purpose, provided you give credit and cite the paper.

The reports, papers and news articles compiled in `data/` remain under their own terms.

Copyright © 2026 M. Usama Siddiqui and Syed M. Zubair.

## Contact

Syed M. Zubair (corresponding author), King Fahd University of Petroleum & Minerals, smzubair@kfupm.edu.sa.
M. Usama Siddiqui, DHA Suffa University.
