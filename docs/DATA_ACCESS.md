# Access to third-party inputs

| Input | Provider | Used for | How to obtain |
|---|---|---|---|
| Daily rainfall of the nine WRA gauges (2008–2024) | Water Resources Agency, *Hydrological Year Book of Taiwan* (Part 1, rainfall) | Source gauges, mountain backtests | WRA hydrological data services / year books; 168 QC-flagged gauge-days are listed in `experiments/runs/20261123-exploratory-v2/rain_qc_flags.csv` |
| Daily rainfall and daily maximum gusts of CWA gauges | Central Weather Administration, CODiS (https://codis.cwa.gov.tw/) | 23 original CODiS gauges, 10 independent gauges, 35 expanded gauges, gust analysis | Download per station; station lists are in `external_station_inventory.csv` and `station_terrain_features_all.csv` |
| Sea-warning periods and track classes of typhoons (2005–2026) | CWA typhoon database (https://rdc28.cwa.gov.tw/) | Weather-regime classification | "Typhoons with warnings" list |
| 20 m DEM (2020) | Ministry of the Interior, Taiwan (Open Government Data) | Elevation, slope, aspect, relief, TPI, Sx, distance to coast, TWI, ridge profiles | https://data.gov.tw/ |
| TReAD daily precipitation V1.0 (2 km, 1980–2024 files) | TCCIP (https://tccip.ncdr.nat.gov.tw/) | Gridded-data comparison and regime-specific correction | Request from TCCIP; redistribution not permitted |

Inputs of the earlier study (nine-gauge network, QC, configurations) are documented in Chung and Liao (2026), https://doi.org/10.5281/zenodo.24917649.
