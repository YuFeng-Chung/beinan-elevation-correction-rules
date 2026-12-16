# Manuscript items, scripts and outputs

Paths are relative to `experiments/`. "Main" refers to the main text, "S" to the Supplementary Material.

| Manuscript item | Question | Script(s) | Output folder(s) in `runs/` |
|---|---|---|---|
| Sect. 3.1; Table S2 (terrain terms in the weights, 46 configurations) | RQ1 start | `run_factor_exploration.py`, `check_twi_matched_lambda.py`, `check_network_reselection.py`, `run_terrain_geometry.py` | `20261124-factor-exploration-v1/`, `20261124-terrain-geometry-v1/` |
| Table 3 (95-case synthesis: coverage and higher-gauge distance) | RQ1 | `check_elevation_support_synthesis.py` | `20261208-elevation-support-synthesis-v1/` (`support_cases_with_upper_gauge.csv` lists every case) |
| Sect. 3.1; Table S3 (KED benchmark and variogram sensitivity) | RQ1 | `check_ked_benchmark.py`, `check_ked_sensitivity.py` | `20261208-ked-benchmark-v1/` |
| Sect. 3.2; Fig. 2 (pre-registered independent-gauge test) | RQ1 | `check_upper_gauge_hypothesis.py` | `20261208-upper-gauge-test-v1/` (`protocol.json`, `protocol.sha256`, `protocol_amendment.json`) |
| Sect. 3.2 (AUC: higher-gauge distance vs distance to the nearest gauge) | RQ1 | `check_upper_vs_nearest.py` | reads the two folders above |
| Sect. 3.3; Fig. 3 (whole-network multiplier vs R0; coverage guard) | RQ1 | `run_r1_history_and_transfer.py`, `check_local_r1.py`, `check_event_robustness.py`, `check_r1_event_scales.py` | `20261124-local-r1-v1/`, `20261124-coverage-r1-v1/`, `20261124-coverage-2008-2009-holdout-v1/`, `20261124-event-robustness-v1/` |
| Sect. 3.3; Table S4 (rules as a switch, 120 cases) | RQ1 | `check_rule_switch_application.py` | `20261209-rule-switch-v1/` |
| Table 2; Sect. 3.4; Fig. 4; Table S5 (regime elevation gradients) | RQ2 | `check_regime_orography_v2.py` (earlier proxy version: `check_regime_orography.py`) | `20261208-regime-orography-v2/` |
| Sect. 3.5; Table 4; Table S6a (nested cross-validation of terrain factors) | RQ2 | `check_exposure_parameters.py`, `check_exposure_nested_cv.py`, `check_exposure_mechanism.py` | `20261208-exposure-parameters-v1/`, `20261208-exposure-mechanism-v1/` |
| Table 4; Tables S6b–S6d (three periods, five checks, expanded gauges) | RQ2 | `check_cross_period_stability.py`, `check_robustness_five.py`, `check_expanded_features.py`, `check_expanded_stations_test.py` | `20261208-cross-period-stability-v1/`, `20261208-robustness-five-v1/`, `20261208-expanded-stations-v1/` |
| Sect. 4.3; Tables S6e–S6f (wind sectors, gusts and gauge catch) | Discussion | `check_exposure_mechanism.py`, `check_wind_undercatch.py` | `20261208-exposure-mechanism-v1/` |
| Sect. 3.6; Fig. 5; Table S7 (regime-specific multiplier backtest) | RQ2 | `check_regime_multiplier_backtest.py` | `20261208-regime-multiplier-backtest-v1/` |
| Sect. 3.7; Table S8 (TReAD comparison and correction) | RQ3 | `check_tread_station_validation.py`, `check_tread_regime_calibration.py`, `check_tread_regime_calibration_terrain.py`, `check_tread_vs_idw.py` | `20261208-grid-station-validation-v1/`, `20261208-tread-regime-calibration-v1/`, `20261208-tread-calibration-terrain-v1/`, `20261215-tread-vs-idw-v1/` |
| Sect. 3.8; Fig. 6; Table S9 (risk zoning and threshold sensitivity) | RQ3 | `plot_paper2_figures.py` (fig13), `check_failure_map_sensitivity.py` | `20261208-failure-map-v1/`, `20261211-failure-map-disk-v1/` |
| Sect. 3.8; Table 5; Table S10 (gauge addition: area and observed error) | RQ3 | `check_station_placement.py`, `check_gauge_addition_error.py` | `20261209-station-placement-v1/`, `20261211-gauge-addition-error-v1/` |
| Fig. 1; Graphical abstract | – | `plot_paper2_figures.py`, `make_graphical_abstract.py` | – |
| Base network, QC flags, day-boundary check | – | `run_rainfall.py`, `check_alignment.py`, `run_1208_qc_aligned_integration.py`, `extract_wra_yearbook.py` | `20261123-exploratory-v2/` (derived tables only) |

Other `run_*.py` and `check_*.py` scripts belong to earlier exploratory rounds documented in `README_zh_history.md`; their results inform the derivation sample but are not reported separately in the manuscript.

## Station names

| Chinese | English (manuscript) | Chinese | English (manuscript) |
|---|---|---|---|
| 摩天 | Motian | 鹿野 | Luye |
| 紅石 | Hongshi | 下馬 | Xiama |
| 紅葉山 | Hongyeshan | 瑞和 | Ruihe |
| 霧鹿 | Wulu | 池上 | Chishang |
| 向陽(2) / 向陽 | Xiangyang(2) / Xiangyang | 關山 | Guanshan |
| 南天池 | Nantianchi | 七塊厝 | Qikuaicuo |
| 新武(3) | Xinwu(3) | 豐南 | Fengnan |
| 臺東 / 台東(7) | Taitung / Taitung(7) | 賓朗 | Binlang |
| 利嘉林道 | Lijia Forest Road | 檳榔四格山 | Binlangsige |
| 利嘉 | Lijia | 鹿鳴橋 | Luming Bridge |
