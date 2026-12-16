# When should daily mountain rainfall be corrected for elevation?

Code, pre-registered criteria and derived results supporting the manuscript
*"When should daily mountain rainfall be corrected for elevation? Elevation coverage and distance to the nearest higher-elevation gauge in the Beinan River basin, Taiwan"*
(Chung and Yu, manuscript under review).

[![DOI](https://zenodo.org/badge/github/1498896128.svg)](https://doi.org/10.5281/zenodo.25276959)

## What the study does

The study asks when daily rainfall at an ungauged mountain site in the Beinan River basin (eastern Taiwan) should be corrected for elevation, and derives three rules that can be checked before estimation:

| Rule | Check | Action |
|---|---|---|
| 1. Elevation coverage | Is the target within the elevation range of the retained gauges? | If not, do not use an elevation multiplier or KED |
| 2. Higher-gauge distance | Distance *D* to the nearest gauge at or above the target elevation | Use a multiplier only when covered and *D* ≤ 12 km; 12–20 km transitional; > 20 km or none: do not correct |
| 3. Ridge top | TPI5 ≥ 400 m | Field verification required (exploratory flag) |

The rules are derived from 95 cases, tested at 10 independent gauges with criteria locked by SHA-256 before scoring, explained by weather-regime elevation gradients, and mapped over the basin to show where new gauges are most needed.

## Repository layout

```
experiments/                    analysis scripts (one script per experiment)
  run_*.py, check_*.py          experiments; see docs/EXPERIMENTS.md for the manuscript item each one supports
  terrain.py                    terrain parameters (TWI, ridge profiles, TPI, Sx) shared by several scripts
  plot_paper2_figures.py        draws Figs. 1–6 of the manuscript (Chinese and English versions)
  make_graphical_abstract.py    draws the graphical abstract
  requirements.txt              Python packages
  README_zh_history.md          original (Chinese) notes of the first experiment rounds
  runs/<date>-<name>/           derived outputs of each experiment (scores, summaries, protocols)
docs/
  EXPERIMENTS.md                manuscript table/figure -> script -> output folder
  DATA_ACCESS.md                how to obtain the third-party inputs that are not redistributed
```

File and folder names, station names inside the result tables, and code comments are partly in Chinese (Traditional). Station name equivalents are listed in `docs/EXPERIMENTS.md`.

## Pre-registration

The independent-gauge test of the distance hypothesis was locked before scoring:
`experiments/runs/20261208-upper-gauge-test-v1/protocol.json` with its SHA-256 in `protocol.sha256`, and an amendment registered before scoring in `protocol_amendment.json`. Other backtests store their fixed settings in `protocol.json` within each run folder.

## Data that are not redistributed

Daily rainfall (WRA, CWA CODiS), the 20 m DEM and TCCIP TReAD fields are third-party data and are not included; files containing observed or gridded daily series were also excluded. See `docs/DATA_ACCESS.md`. All statistics reported in the manuscript and Supplementary Material can be checked against the included derived tables without the restricted inputs.

## Reproducing the analyses

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r experiments/requirements.txt
# with the restricted inputs placed as described in docs/DATA_ACCESS.md, e.g.
python experiments/check_rule_switch_application.py      # Table S4 (rules as a switch before estimation)
python experiments/check_regime_orography_v2.py          # Table 2, Fig. 4, Table S5
python experiments/plot_paper2_figures.py en             # English figures
```

Several scripts read inputs from the neighbouring project of the earlier study (`../1-1測站不足_第一篇/RawData`, archived at https://doi.org/10.5281/zenodo.24917649) and from a local `原始資料/` folder of raw downloads. Paths are relative to the original project layout.

## Software

Python 3.11–3.12 with NumPy, pandas, SciPy, rasterio, pyproj, pyshp, shapely, numba, openpyxl and matplotlib (versions in `experiments/requirements.txt`).

## Use of generative AI

Analysis scripts and checks were developed with the assistance of generative AI tools (Anthropic Claude, OpenAI Codex, Google Gemini) under the authors' direction. All results were verified by the authors against the experiment outputs.

## Licence

Code: MIT (see `LICENSE`). Derived results: CC BY 4.0 (see `LICENSE-data.md`), except third-party data noted in `docs/DATA_ACCESS.md`.

## Citation

See `CITATION.cff`. Archived in Zenodo (all versions): https://doi.org/10.5281/zenodo.25276959. Please cite the article once published. Related dataset of the earlier study: Chung and Liao (2026), https://doi.org/10.5281/zenodo.24917649.

## Funding

National Science and Technology Council, Taiwan (NSTC 115-2221-E-143-009).
