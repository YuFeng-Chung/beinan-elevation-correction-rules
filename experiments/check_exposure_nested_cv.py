"""Nested grouped CV for check_exposure_parameters: model choice is made inside each outer fold,
so the outer error includes the selection step. Compares against elevation-only M0.
Usage: python3 check_exposure_nested_cv.py runs/20261208-exposure-parameters-v1"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
run = Path(sys.argv[1])
F = pd.read_csv(run / 'station_terrain_features.csv').set_index('station')
rr = pd.read_csv(Path(__file__).resolve().parent / 'runs/20261208-regime-orography-v2/regime_station_ratios.csv')
DIRS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
models = {'M0_z': ['z'], 'Masp': ['z', 'east5', 'north5'], 'Mslope': ['z', 'slope5']}
models.update({f'Msx_{d}': ['z', f'Sx_{d}'] for d in DIRS})
def design(g, cols):
    X = np.c_[np.ones(len(g)), g[cols].to_numpy(float)]; X[:, 1] /= 1000; return X
def cv(g, y, cols, locs):
    X = design(g, cols); p = np.full(len(g), np.nan)
    for l in np.unique(locs):
        te = locs == l; b = np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]; p[te] = X[te] @ b
    return p
rows, picks = [], []
for reg in ['NE_monsoon', 'Meiyu', 'Summer_light', 'Summer_heavy', 'Typhoon', 'Typhoon_invading', 'Typhoon_noninvading', 'all']:
    g = rr[rr.regime == reg].set_index('station').join(F); y = np.log(g.ratio.to_numpy()); locs = g['loc'].to_numpy()
    p_sel, p0 = np.full(len(g), np.nan), cv(g, y, ['z'], locs)
    for l in np.unique(locs):
        te = locs == l; gi, yi, li = g[~te], y[~te], locs[~te]
        scores = {m: np.sqrt(np.mean((cv(gi, yi, c, li) - yi) ** 2)) for m, c in models.items()}
        best = min(scores, key=scores.get); picks.append(dict(regime=reg, held=l, pick=best))
        X = design(g, models[best]); b = np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]; p_sel[te] = X[te] @ b
    r0, r1 = np.sqrt(np.mean((p0 - y) ** 2)), np.sqrt(np.mean((p_sel - y) ** 2))
    pk = pd.DataFrame(picks); pk = pk[pk.regime == reg].pick.value_counts()
    rows.append(dict(regime=reg, n=len(g), M0_cv=r0, nested_cv=r1, gain_pct=100 * (1 - r1 / r0), top_pick=pk.index[0], top_share=pk.iloc[0] / pk.sum()))
R = pd.DataFrame(rows); R.to_csv(run / 'nested_cv.csv', index=False)
pd.DataFrame(picks).to_csv(run / 'nested_cv_picks.csv', index=False)
print(R.round(3).to_string(index=False))
