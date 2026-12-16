"""Spatial out-of-sample test of the regime terrain factors on 35 expanded CODiS stations.
Pre-specified (written before the expanded-station aggregates were inspected):
  Models fixed from the 2015-2023 original-station selection:
    NE_monsoon z+dcoast_km | Meiyu z+slope5 | Summer_heavy z+slope5 | Typhoon z+Sx_E   (Summer_light z+slope5 reported)
  For each block (P1 2008-2014, P2 2015-2019, P3 2020-2024):
    (a) fit on ORIGINAL stations, predict EXPANDED stations; RMSE of log ratio vs the z-only model fitted the same way
    (b) fit on EXPANDED stations alone: factor coefficient sign and t
    (c) pooled fit: factor t
  Inclusion: >= 730 valid days in the block and regime days covered >= max(10, 50%).
  Features: recomputed for all stations on one DEM window (runs/20261208-expanded-stations-v1/station_terrain_features_all.csv).
Inputs: browser aggregates expanded_aggregates.csv (station,block,valid_days,regime,sum_station,sum_basin,days)
        original ratios runs/20261208-cross-period-stability-v1/cross_period_station_ratios.csv
Usage: python3 check_expanded_stations_test.py runs/20261208-expanded-stations-v1"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
run = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent
F = pd.read_csv(run / 'station_terrain_features_all.csv').set_index('station')
idmap = {s.split('(')[-1].rstrip(')'): s for s in F.index if '(' in s}
agg = pd.read_csv(run / 'expanded_aggregates.csv')
regdays = pd.read_csv(run / 'regime_days_per_block.csv')
agg = agg.merge(regdays, on=['block', 'regime'], how='left')
agg = agg[(agg.valid_days >= 730) & (agg.days >= np.maximum(10, 0.5 * agg.regime_days)) & (agg.sum_basin > 0)]
agg['ratio'] = agg.sum_station / agg.sum_basin
agg['station'] = agg.station.map(idmap)
orig = pd.read_csv(HERE / 'runs/20261208-cross-period-stability-v1/cross_period_station_ratios.csv')
orig['block'] = orig.block.str[:2]
MODEL = {'NE_monsoon': 'dcoast_km', 'Meiyu': 'slope5', 'Summer_light': 'slope5', 'Summer_heavy': 'slope5', 'Typhoon': 'Sx_E'}
def X(g, cols):
    M = np.c_[np.ones(len(g)), g[cols].to_numpy(float)]; M[:, 1] /= 1000; return M
def fit_t(g, cols):
    y = np.log(g.ratio.to_numpy()); M = X(g, cols); b = np.linalg.lstsq(M, y, rcond=None)[0]; r = y - M @ b
    se = np.sqrt(np.diag(np.linalg.inv(M.T @ M)) * (r @ r) / max(len(y) - M.shape[1], 1)); return b, b / se
rows = []
for blk in ['P1', 'P2', 'P3']:
    for reg, fac in MODEL.items():
        o = orig[(orig.block == blk) & (orig.regime == reg)].set_index('station')[['ratio']].join(F)
        e = agg[(agg.block == blk) & (agg.regime == reg)].set_index('station')[['ratio']].join(F)
        if len(e) < 5: rows.append(dict(block=blk, regime=reg, n_orig=len(o), n_new=len(e))); continue
        ye = np.log(e.ratio.to_numpy())
        b0 = np.linalg.lstsq(X(o, ['z']), np.log(o.ratio), rcond=None)[0]; b1 = np.linalg.lstsq(X(o, ['z', fac]), np.log(o.ratio), rcond=None)[0]
        r0 = np.sqrt(np.mean((X(e, ['z']) @ b0 - ye) ** 2)); r1 = np.sqrt(np.mean((X(e, ['z', fac]) @ b1 - ye) ** 2))
        be, te = fit_t(e, ['z', fac]); bp, tp = fit_t(pd.concat([o, e]), ['z', fac])
        rows.append(dict(block=blk, regime=reg, factor=fac, n_orig=len(o), n_new=len(e),
                         transfer_rmse_z=r0, transfer_rmse_zf=r1, transfer_gain_pct=100 * (1 - r1 / r0),
                         orig_b_factor=b1[2], new_b_factor=be[2], new_t_factor=te[2], new_b_z=be[1], new_t_z=te[1],
                         pooled_b_factor=bp[2], pooled_t_factor=tp[2]))
R = pd.DataFrame(rows); R.to_csv(run / 'expanded_test.csv', index=False)
agg.to_csv(run / 'expanded_station_ratios.csv', index=False)
pd.set_option('display.width', 250); print(R.round(3).to_string(index=False))
