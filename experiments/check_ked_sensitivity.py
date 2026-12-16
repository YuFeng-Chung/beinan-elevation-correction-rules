"""Variogram sensitivity for the KED benchmark (runs/20261208-ked-benchmark-v1).

Variants (all KED with DEM-elevation drift, same days/fallback as the benchmark):
  ked_resid_exp  : residual variogram, exponential (benchmark default)
  ked_resid_sph  : residual variogram, spherical
  ked_raw_exp    : variogram of raw daily rain (the OK variogram), exponential
Parts B (2008-2014) and C (2015-2016) as in the benchmark; A (2015-2024) too.
Usage: python3 check_ked_sensitivity.py <benchmark_run_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_ked_benchmark as K  # noqa: E402
import run_1208_qc_aligned_integration as R  # noqa: E402

VARIANTS = ('ked_resid_exp', 'ked_resid_sph', 'ked_raw_exp')


def model_for(variant, vals, z, xy, names):
    if variant == 'ked_resid_exp':
        return K.fit_resid_variogram(vals, z, xy, 'exponential'), 'exponential'
    if variant == 'ked_resid_sph':
        return K.fit_resid_variogram(vals, z, xy, 'spherical'), 'spherical'
    df = pd.DataFrame(vals, columns=names)
    co = pd.DataFrame(xy, index=names, columns=['X', 'Y'])
    return R.fit_variogram(names, df, co, 'exponential'), 'exponential'


def predict(daily, xy, z, xy0, z0, model, kind, fallback):
    out = np.asarray(fallback, float).copy()
    fin = np.isfinite(daily)
    masks, inv = np.unique(fin, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for k, m in enumerate(masks):
        if m.sum() < K.MIN_KED or np.ptp(z[m]) <= 0:
            continue
        w = K.ked_weights(xy[m], z[m], xy0, z0, model, kind)
        out[inv == k] = np.maximum(daily[inv == k][:, m] @ w, 0.0)
    return out


def main():
    run = Path(sys.argv[1])
    st, ext, tz, calib = K.mountain_setup()
    rows = []
    # Part B
    b = pd.read_csv(run / 'B_2008_2014_paired_daily.csv.gz', parse_dates=['date'])
    wins = {
        'early': pd.read_csv(K.RUNS / '20261124-coverage-2008-2009-holdout-v1/source_event_windows.csv').set_index('event').duration,
        'late': pd.read_csv(K.RUNS / '20261124-r1-event-scales-v1/source_event_windows.csv').query('definition=="primary"').set_index('event').duration,
    }
    inputs = {y: pd.read_csv(p, index_col='date', parse_dates=True)[st.index] for y, p in K.YEAR_INPUT.items()}
    for (net, tgt), g in b.groupby(['network', 'target']):
        keep = [s for s in st.index if s not in K.NETWORK_DROP[net]]
        xy = st.loc[keep, ['x', 'y']].to_numpy(float); z = st.loc[keep, 'dem_elevation_m'].to_numpy(float)
        cv = calib[keep].to_numpy(float)
        xy0 = ext.loc[tgt, ['x', 'y']].to_numpy(float); z0 = float(tz[tgt])
        for v in VARIANTS:
            model, kind = model_for(v, cv, z, xy, keep)
            for y, gy in g.groupby('year'):
                idx = inputs[y].index.get_indexer(gy.date)
                p = predict(inputs[y][keep].to_numpy(float)[idx], xy, z, xy0, z0, model, kind, gy.r0.to_numpy())
                gy = gy.assign(pred=p)
                dur = wins['early' if y <= 2009 else 'late']
                cnt = gy.event.value_counts()
                kept = [e for e in cnt.index if cnt[e] == dur.get(e, -1)]
                ev = gy[gy.event.isin(kept)].groupby('event')[['observed', 'pred']].sum()
                rows.append(dict(part='B', year=y, network=net, target=tgt, variant=v,
                                 daily_rmse=K.rmse(gy.observed, gy.pred), event_rmse=K.rmse(ev.observed, ev.pred),
                                 abs_bias=K.abs_bias(gy.observed, gy.pred)))
    # Part C
    c = pd.read_csv(run / 'C_2015_2016_daily.csv.gz', parse_dates=['date'])
    rain = pd.read_csv(K.V2 / 'rain_analysis_mm.csv', parse_dates=['date']).set_index('date')[st.index]
    for (net, tgt), g in c.groupby(['network', 'target']):
        keep = list(st.index) if net == '全九站' else [s for s in st.index if s != net]
        xy = st.loc[keep, ['x', 'y']].to_numpy(float); z = st.loc[keep, 'dem_elevation_m'].to_numpy(float)
        xy0 = ext.loc[tgt, ['x', 'y']].to_numpy(float); z0 = float(tz[tgt])
        daily = rain.loc[g.date, keep].to_numpy(float)
        for v in VARIANTS:
            model, kind = model_for(v, calib[keep].to_numpy(float), z, xy, keep)
            p = predict(daily, xy, z, xy0, z0, model, kind, g.Kriging_R0.to_numpy())
            if v == 'ked_resid_exp':
                np.testing.assert_allclose(p, g.KED.to_numpy())
            rows.append(dict(part='C', year=2015, network=net, target=tgt, variant=v,
                             daily_rmse=K.rmse(g.observed, p), event_rmse=np.nan, abs_bias=K.abs_bias(g.observed, p)))
    df = pd.DataFrame(rows)
    # consistency with the benchmark for the default variant (Part B)
    bs = pd.read_csv(run / 'B_2008_2014_scores.csv').query('variant=="ked"')
    m = df.query('part=="B" and variant=="ked_resid_exp"').merge(bs, on=['year', 'network', 'target'])
    assert np.allclose(m.daily_rmse_x, m.daily_rmse_y) and np.allclose(m.event_rmse_x, m.event_rmse_y, equal_nan=True)
    df.to_csv(run / 'sensitivity_variogram_scores.csv', index=False)
    pd.set_option('display.width', 250)
    prim = df[df.target.isin(['紅葉山', '紅石', '摩天'])]
    print(prim.groupby(['part', 'network', 'target', 'variant'])[['daily_rmse', 'event_rmse', 'abs_bias']].mean().round(2).to_string())


if __name__ == '__main__':
    main()
