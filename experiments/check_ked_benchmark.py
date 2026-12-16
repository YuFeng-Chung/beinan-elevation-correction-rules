"""Kriging with external drift (KED, DEM elevation as drift) benchmark for TSWRT.

Adds the standard terrain-aided geostatistical baseline under exactly the same
station configurations, scoring days and metrics already used in the paper:

  A. 2015-2024 source LOSOCV (9 folds) + two low-elevation controls
     (unified 168-flag QC; reference: runs/20261208-qc-aligned-integration-v1).
  B. 2008-2014 high-mountain backtests, networks no_wulu / no_xiangyang
     (reference: runs/20261124-coverage-r1-v1 and -coverage-2008-2009-holdout-v1).
  C. 2015-2016 locked holdout, networks without 霧鹿 / 向陽(2) / all nine
     (reference: runs/20261124-ridge-holdout-v1).

KED: daily rain = m0 + b*z + residual; residual variogram (exponential, same
fitting routine/bounds as OK) is fitted from the climatological mean of daily
OLS residual semivariances over the calibration days of the retained gauges.
Daily weights solve the universal-kriging system with drift [1, z]; negative
predictions are set to 0. Days with <4 reporting gauges fall back to the
paper's OK prediction (so paired days are identical).

KED_guarded: KED when the target DEM elevation lies within the retained
gauges' elevation range, otherwise the OK (R0) prediction -- the same
elevation-support test used by the paper's guarded local multiplier.

Usage: python3 check_ked_benchmark.py <new_output_dir>
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_1208_qc_aligned_integration as R  # noqa: E402  (helpers only)

RUNS = HERE / 'runs'
V2 = RUNS / '20261123-exploratory-v2'
QC = RUNS / '20261208-qc-aligned-integration-v1'
CALIB = ('2017-01-01', '2023-06-30')
KIND = 'exponential'
MIN_KED = 4
LOW_TWI = {'82S580': 7.7318, '72S200': 5.8019}  # unused by KED; kept for provenance


# ----------------------------------------------------------------------------- core
def fit_resid_variogram(vals, z, xy, kind=KIND):
    """vals: days x gauges. Mean OLS-residual semivariance per pair, then same fit as OK."""
    n = vals.shape[1]
    num = np.zeros((n, n)); cnt = np.zeros((n, n))
    for row in vals:
        m = np.isfinite(row)
        if m.sum() < MIN_KED:
            continue
        X = np.c_[np.ones(m.sum()), z[m]]
        coef = np.linalg.lstsq(X, row[m], rcond=None)[0]
        e = np.full(n, np.nan); e[m] = row[m] - X @ coef
        d = e[:, None] - e[None, :]
        ok = np.isfinite(d)
        num[ok] += 0.5 * d[ok] ** 2; cnt[ok] += 1
    h, g = [], []
    for i, j in combinations(range(n), 2):
        if cnt[i, j] >= 365:
            h.append(float(np.linalg.norm(xy[i] - xy[j]))); g.append(num[i, j] / cnt[i, j])
    h, g = np.asarray(h), np.asarray(g)
    maxh, maxg = max(h.max(), 1.0), max(g.max(), 1e-5)
    fit = least_squares(lambda x: (R.variogram(h, *x, kind) - g) / maxg,
                        [maxg * 0.05, maxg * 0.95, maxh * 0.5],
                        bounds=([0, 0, maxh / 100], [maxg * 2, maxg * 5, maxh * 10]), max_nfev=300)
    return tuple(float(v) for v in fit.x)


def ked_weights(xy, z, xy0, z0, model, kind=KIND):
    n = len(z)
    G = R.variogram(cdist(xy, xy), *model, kind); np.fill_diagonal(G, 0.0)
    A = np.zeros((n + 2, n + 2))
    A[:n, :n] = G; A[:n, n] = A[n, :n] = 1.0; A[:n, n + 1] = A[n + 1, :n] = z
    b = np.r_[R.variogram(cdist(xy, xy0[None, :]).ravel(), *model, kind), 1.0, z0]
    return np.linalg.solve(A, b)[:n]


def ked_predict(daily, xy, z, xy0, z0, model, fallback):
    """daily: days x gauges; fallback: per-day prediction used when <MIN_KED gauges report."""
    out = np.asarray(fallback, float).copy()
    fin = np.isfinite(daily)
    masks, inv = np.unique(fin, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for k, m in enumerate(masks):
        if m.sum() < MIN_KED or np.ptp(z[m]) <= 0:
            continue
        w = ked_weights(xy[m], z[m], xy0, z0, model)
        rows = inv == k
        out[rows] = np.maximum(daily[rows][:, m] @ w, 0.0)
    return out


def abs_bias(obs, pred):
    return float(abs(100 * (pred - obs).sum() / obs.sum())) if obs.sum() > 0 else np.nan


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ----------------------------------------------------------------------------- part A
def part_a(out):
    st = pd.read_csv(V2 / 'source_station_inventory.csv')
    rain = pd.read_csv(V2 / 'rain_analysis_mm.csv', parse_dates=['date']).set_index('date')
    xl_st = R.read_xlsx_sheet(R.XLSX_PATH, 2)
    xl_rain = R.read_xlsx_sheet(R.XLSX_PATH, 3)
    wra = {f'WRA_0{i+1}': n for i, n in enumerate(['武陵', '霧鹿', '新武(3)', '向陽(2)', '上里', '台東(7)', '電光', '鹿鳴橋', '利吉國小'])}
    vals = pd.DataFrame(index=rain.index)
    xy, z = {}, {}
    for sid, name in wra.items():
        vals[sid] = rain[name].to_numpy(float)
        r = st[st.station == name].iloc[0]; xy[sid] = np.array([r.x, r.y]); z[sid] = float(r.dem_elevation_m)
    for sid, col in [('82S580', '82S580_茶改東部分場'), ('72S200', '72S200_東改班鳩分場')]:
        arr = pd.to_numeric(xl_rain[col], errors='coerce').to_numpy(float)
        arr = np.where(arr < 0, np.nan, arr)
        arr = np.where(np.r_[False, ~np.isfinite(arr[:-1])], np.nan, arr)
        vals[sid] = arr
        r = xl_st[xl_st.Station_ID.astype(str) == sid].iloc[0]
        xy[sid] = np.array([float(r.X_3826_m), float(r.Y_3826_m)]); z[sid] = float(r.DEM_m)
    coords = pd.DataFrame({k: v for k, v in xy.items()}, index=['X', 'Y']).T
    sources = list(wra)
    ref = pd.read_csv(QC / 'exp1_exp4_station_metrics_qc.csv')
    ref = ref[(ref.Version == 'R0') & (ref.Method == 'OK')].set_index('Station_ID')
    rows, fits = [], []
    targets = [(s, [x for x in sources if x != s], 'Source_LOSOCV') for s in sources] + \
              [(t, sources, 'LowElev_Independent') for t in ('82S580', '72S200')]
    for tgt, train, stage in targets:
        sample = vals[train].to_numpy(float); obs = vals[tgt].to_numpy(float)
        elig = np.isfinite(obs) & (np.isfinite(sample).sum(axis=1) >= R.MIN_SOURCE_DAYS_OK)
        ok_model = R.fit_variogram(train, vals, coords, KIND)
        p_ok = R.ok_predict(tgt, train, vals, coords, ok_model, KIND)
        zt = np.array([z[s] for s in train]); xyt = np.array([xy[s] for s in train])
        ked_model = fit_resid_variogram(sample, zt, xyt)
        p_ked = ked_predict(sample, xyt, zt, xy[tgt], z[tgt], ked_model, p_ok)
        inside = zt.min() <= z[tgt] <= zt.max()
        p_guard = p_ked if inside else p_ok
        fits.append(dict(stage=stage, target=tgt, target_elev=z[tgt], src_min=zt.min(), src_max=zt.max(),
                         inside_range=inside, ok_model=ok_model, ked_resid_model=ked_model))
        for name, p in [('OK', p_ok), ('KED', p_ked), ('KED_guarded', p_guard)]:
            m = R.calc_full_metrics(obs[elig], p[elig])
            rows.append(dict(stage=stage, target=tgt, method=name, **m))
        ok_ref = float(ref.loc[tgt if tgt in ref.index else tgt, 'RMSE'])
        rows[-3]['RMSE_ref_qc_run'] = ok_ref
    df = pd.DataFrame(rows); df.to_csv(out / 'A_2015_2024_station_metrics.csv', index=False)
    pd.DataFrame(fits).to_csv(out / 'A_variogram_fits.csv', index=False)
    summ = df.groupby(['stage', 'method'])[['RMSE', 'MAE', 'KGE', 'CSI']].mean()
    summ['mean_abs_RB_pct'] = df.assign(a=df.RB_pct.abs()).groupby(['stage', 'method']).a.mean()
    summ.to_csv(out / 'A_2015_2024_summary.csv')
    return df, summ


# ----------------------------------------------------------------------------- shared for B/C
def mountain_setup():
    st = pd.read_csv(V2 / 'source_station_inventory.csv').set_index('station')
    ext = pd.read_csv(RUNS / '20261124-ridge-holdout-v1' / 'target_inventory.csv').set_index('station')
    coef = pd.read_csv(RUNS / '20261124-coverage-r1-v1' / 'coefficients.csv')
    tz = coef.drop_duplicates('target').set_index('target').target_elevation_m.to_dict()
    calib = pd.read_csv(V2 / 'rain_analysis_mm.csv', parse_dates=['date']).set_index('date').loc[CALIB[0]:CALIB[1], st.index]
    return st, ext, tz, calib


def models_for(st, calib, keep):
    xy = st.loc[keep, ['x', 'y']].to_numpy(float); z = st.loc[keep, 'dem_elevation_m'].to_numpy(float)
    return xy, z, fit_resid_variogram(calib[keep].to_numpy(float), z, xy)


# ----------------------------------------------------------------------------- part B
YEAR_INPUT = {
    2008: RUNS / '20261124-coverage-2008-2009-holdout-v1/wra_2008_daily.csv',
    2009: RUNS / '20261124-coverage-2008-2009-holdout-v1/wra_2009_daily.csv',
    2010: RUNS / '20261124-r1-history-and-transfer-v1/wra_2010_daily.csv',
    2011: RUNS / '20261124-r1-history-and-transfer-v1/wra_2011_daily.csv',
    2012: RUNS / '20261124-yearbook-cross-year-v1/2012/wra_2012_daily.csv',
    2013: RUNS / '20261124-yearbook-cross-year-v1/2013/wra_2013_daily.csv',
    2014: RUNS / '20261124-yearbook-2014-holdout-v1/wra_2014_daily.csv',
}
NETWORK_DROP = {'no_xiangyang': ['向陽(2)'], 'no_wulu': ['霧鹿']}


def part_b(out, st, ext, tz, calib):
    sets = [(RUNS / '20261124-coverage-r1-v1', RUNS / '20261124-r1-event-scales-v1/source_event_windows.csv', True),
            (RUNS / '20261124-coverage-2008-2009-holdout-v1', RUNS / '20261124-coverage-2008-2009-holdout-v1/source_event_windows.csv', False)]
    inputs = {y: pd.read_csv(p, index_col='date', parse_dates=True)[st.index] for y, p in YEAR_INPUT.items()}
    daily_all, score_rows, fit_rows, check = [], [], [], []
    for run, wpath, has_def in sets:
        pdy = pd.read_csv(run / 'paired_daily.csv.gz', parse_dates=['date'])
        ref_scores = pd.read_csv(run / 'scores.csv')
        win = pd.read_csv(wpath)
        if has_def:
            win = win[win.definition.eq('primary')]
        dur = win.set_index('event').duration
        kr = pdy[pdy.method.eq('kriging')].copy()
        for (net, tgt), g in kr.groupby(['network', 'target']):
            keep = [s for s in st.index if s not in NETWORK_DROP[net]]
            xy, z, model = models_for(st, calib, keep)
            xy0 = ext.loc[tgt, ['x', 'y']].to_numpy(float); z0 = float(tz[tgt])
            inside = z.min() <= z0 <= z.max()
            fit_rows.append(dict(network=net, target=tgt, target_elev=z0, src_min=z.min(), src_max=z.max(),
                                 inside_range=inside, ked_resid_model=model))
            parts = []
            for y, gy in g.groupby('year'):
                tab = inputs[y]
                idx = tab.index.get_indexer(gy.date); assert (idx >= 0).all()
                daily = tab[keep].to_numpy(float)[idx]
                gy = gy.copy()
                gy['ked'] = ked_predict(daily, xy, z, xy0, z0, model, gy.r0.to_numpy())
                gy['ked_guarded'] = gy.ked if inside else gy.r0
                parts.append(gy)
            g2 = pd.concat(parts)
            daily_all.append(g2)
            variants = ['r0', 'r1', 'coverage_r0', 'ked', 'ked_guarded']
            for y, gy in g2.groupby('year'):
                cnt = gy.event.value_counts()
                kept = [e for e in cnt.index if cnt[e] == dur.get(e, -1)]
                ev = gy[gy.event.isin(kept)].groupby('event')[['observed', *variants]].sum()
                for v in variants:
                    score_rows.append(dict(year=y, network=net, target=tgt, variant=v,
                                           daily_rmse=rmse(gy.observed, gy[v]),
                                           event_rmse=rmse(ev.observed, ev[v]) if len(ev) else np.nan,
                                           n_events=len(ev), annual_abs_bias=abs_bias(gy.observed, gy[v])))
                # reproduction check against stored kriging scores
                for v, scale, val in [('r0', 'annual_daily', score_rows[-5]['daily_rmse']),
                                      ('r0', 'event_total', score_rows[-5]['event_rmse'])]:
                    r = ref_scores.query('year==@y and network==@net and target==@tgt and method=="kriging" and variant==@v and scale==@scale')
                    check.append(dict(year=y, network=net, target=tgt, scale=scale, mine=val, stored=float(r.rmse.iloc[0])))
    d = pd.concat(daily_all); d.to_csv(out / 'B_2008_2014_paired_daily.csv.gz', index=False)
    s = pd.DataFrame(score_rows); s.to_csv(out / 'B_2008_2014_scores.csv', index=False)
    pd.DataFrame(fit_rows).to_csv(out / 'B_variogram_fits.csv', index=False)
    c = pd.DataFrame(check); c['abs_diff'] = (c.mine - c.stored).abs(); c.to_csv(out / 'B_reproduction_check.csv', index=False)
    return s, c


# ----------------------------------------------------------------------------- part C
def part_c(out, st, ext, tz, calib):
    p = pd.read_csv(RUNS / '20261124-ridge-holdout-v1/daily_holdout_predictions.csv.gz', parse_dates=['date'])
    p = p[p.network.isin(['全九站', '霧鹿', '向陽(2)']) & p.matched.astype(bool)].copy()
    rain = pd.read_csv(V2 / 'rain_analysis_mm.csv', parse_dates=['date']).set_index('date')[st.index]
    rows, parts = [], []
    for (net, tgt), g in p.groupby(['network', 'target']):
        keep = list(st.index) if net == '全九站' else [s for s in st.index if s != net]
        xy, z, model = models_for(st, calib, keep)
        xy0 = ext.loc[tgt, ['x', 'y']].to_numpy(float); z0 = float(tz[tgt])
        inside = z.min() <= z0 <= z.max()
        daily = rain.loc[g.date, keep].to_numpy(float)
        g = g.copy()
        g['KED'] = ked_predict(daily, xy, z, xy0, z0, model, g.Kriging_R0.to_numpy())
        g['KED_guarded'] = g.KED if inside else g.Kriging_R0
        parts.append(g)
        for v in ['Kriging_R0', 'Kriging_R1', 'distance_R0', 'distance_R1', 'KED', 'KED_guarded']:
            rows.append(dict(network=net, target=tgt, variant=v, inside_range=inside, days=len(g),
                             daily_rmse=rmse(g.observed, g[v]), abs_bias=abs_bias(g.observed, g[v])))
    pd.concat(parts).to_csv(out / 'C_2015_2016_daily.csv.gz', index=False)
    s = pd.DataFrame(rows); s.to_csv(out / 'C_2015_2016_scores.csv', index=False)
    return s


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    a_df, a_sum = part_a(out)
    st, ext, tz, calib = mountain_setup()
    b, chk = part_b(out, st, ext, tz, calib)
    c = part_c(out, st, ext, tz, calib)
    (out / 'manifest.json').write_text(json.dumps(dict(
        script='experiments/check_ked_benchmark.py', variogram=KIND, min_gauges_ked=MIN_KED,
        calibration=CALIB, reproduction_max_abs_diff_B=float(chk.abs_diff.max()),
        partA_ok_vs_qc_run_max_abs_diff=float((a_df.dropna(subset=['RMSE_ref_qc_run']).eval('RMSE-RMSE_ref_qc_run')).abs().max()),
    ), ensure_ascii=False, indent=2))
    pd.set_option('display.width', 250)
    print(a_sum.round(3).to_string())
    print('B repro max diff', chk.abs_diff.max())
    prim = b[b.target.isin(['紅葉山', '紅石', '摩天'])]
    print(prim.groupby(['network', 'target', 'variant'])[['daily_rmse', 'event_rmse', 'annual_abs_bias']].mean().round(2).to_string())
    print(c.round(2).to_string())


if __name__ == '__main__':
    main()
