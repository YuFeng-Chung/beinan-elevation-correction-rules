"""Step 3: regime-specific elevation multiplier in the 2008-2014 high-mountain backtests.
Interpolators: OK (exponential, variogram fitted on retained gauges 2017-2023/6) and IDW (p=2.5).
Multiplier per source gauge s for target t: exp(b * (z_t - z_s)/1000), b = slope of log(regime mean rain)
on elevation across retained gauges over the calibration period.
  R0            no multiplier
  R1_global     one slope from all calibration days
  R1_regime     slope per regime (official typhoon warnings, NE monsoon, Meiyu, Summer light/heavy, other)
  R1_regime_guard  R1_regime but R0 when the target elevation is outside the retained gauges' range
Day regimes in 2008-2014 use the same rules; 'heavy' uses the retained WRA gauges' daily mean.
Scores: annual daily RMSE, event-total RMSE (complete source events, as in the paper), annual |bias|.
Usage: python3 check_regime_multiplier_backtest.py <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import check_ked_benchmark as K
import run_1208_qc_aligned_integration as R
from check_regime_orography_v2 import typhoon_days
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
st, ext, tz, calib = K.mountain_setup()
TY, TY1 = typhoon_days(), typhoon_days(1)
def regimes(dates, daily_mean):
    m = dates.month; r = pd.Series('Other', index=dates)
    r[(m >= 10) | (m <= 3)] = 'NE_monsoon'; r[(m >= 5) & (m <= 6)] = 'Meiyu'
    r[(m >= 7) & (m <= 9) & (daily_mean < 30)] = 'Summer_light'; r[(m >= 7) & (m <= 9) & (daily_mean >= 30)] = 'Summer_heavy'
    r[dates.isin(TY1) & ~dates.isin(TY)] = 'Typhoon_after'; r[dates.isin(TY)] = 'Typhoon'
    return r
def slope(vals, z, mask):
    mu = vals[mask].mean(axis=0).to_numpy(float)
    ok = np.isfinite(mu) & (mu > 0)
    return float(np.polyfit(z[ok] / 1000, np.log(mu[ok]), 1)[0])
inputs = {y: pd.read_csv(p, index_col='date', parse_dates=True)[st.index] for y, p in K.YEAR_INPUT.items()}
src = pd.concat(inputs.values()).sort_index()
pdy = pd.concat([pd.read_csv(K.RUNS / '20261124-coverage-r1-v1/paired_daily.csv.gz', parse_dates=['date']).assign(per='late'),
                 pd.read_csv(K.RUNS / '20261124-coverage-2008-2009-holdout-v1/paired_daily.csv.gz', parse_dates=['date']).assign(per='early')])
pdy = pdy[pdy.method.eq('kriging')]
dur = {'late': pd.read_csv(K.RUNS / '20261124-r1-event-scales-v1/source_event_windows.csv').query('definition=="primary"').set_index('event').duration,
       'early': pd.read_csv(K.RUNS / '20261124-coverage-2008-2009-holdout-v1/source_event_windows.csv').set_index('event').duration}
scores, coefs, daily = [], [], []
for net in ['no_wulu', 'no_xiangyang']:
    keep = [s for s in st.index if s not in K.NETWORK_DROP[net]]
    z = st.loc[keep, 'dem_elevation_m'].to_numpy(float); xy = st.loc[keep, ['x', 'y']].to_numpy(float)
    cal = calib[keep]; cal_reg = regimes(cal.index, cal.mean(axis=1))
    b_all = slope(cal, z, pd.Series(True, index=cal.index))
    b_reg = {r: slope(cal, z, cal_reg == r) for r in cal_reg.unique()}
    coefs.append(dict(network=net, regime='global', b_per_km=b_all)); coefs += [dict(network=net, regime=r, b_per_km=v) for r, v in b_reg.items()]
    days_reg = regimes(src.index, src[keep].mean(axis=1))
    okm = R.fit_variogram(keep, cal, pd.DataFrame(xy, index=keep, columns=['X', 'Y']), 'exponential')
    for tgt in ['紅葉山', '紅石', '摩天', '南天池']:
        g = pdy[(pdy.network == net) & (pdy.target == tgt)].copy()
        z0 = float(tz[tgt]); xy0 = ext.loc[tgt, ['x', 'y']].to_numpy(float)
        inside = z.min() <= z0 <= z.max()
        coords = pd.DataFrame(np.vstack([xy, xy0]), index=keep + [tgt], columns=['X', 'Y'])
        vals = src.loc[g.date, keep]; vals.index = range(len(vals))
        dreg = days_reg.reindex(g.date).to_numpy()
        w_idw = R.distance_weight(np.hypot(*(xy - xy0).T), 2.5)
        preds = {}
        for meth in ['OK', 'IDW']:
            def run(adj_fn):
                p = np.full(len(g), np.nan)
                for r in np.unique(dreg):
                    rows = np.flatnonzero(dreg == r); adj = adj_fn(r)
                    if meth == 'OK':
                        p[rows] = R.ok_predict(tgt, keep, vals.iloc[rows].reset_index(drop=True), coords, okm, 'exponential', adj)
                    else:
                        p[rows] = R.weighted_predict(vals.iloc[rows].to_numpy(float), w_idw, adj)
                return p
            mult = lambda b: np.exp(b * (z0 - z) / 1000)
            preds[f'{meth}_R0'] = run(lambda r: np.ones(len(keep)))
            preds[f'{meth}_R1_global'] = run(lambda r: mult(b_all))
            preds[f'{meth}_R1_regime'] = run(lambda r: mult(b_reg.get(r, b_all)))
            preds[f'{meth}_R1_regime_guard'] = preds[f'{meth}_R1_regime'] if inside else preds[f'{meth}_R0']
        for k, v in preds.items():
            g[k] = np.nan_to_num(v, nan=0.0) if False else v
        g['regime'] = dreg; daily.append(g)
        for (yr, per), gy in g.groupby(['year', 'per']):
            gy = gy.dropna(subset=list(preds))
            cnt = gy.event.value_counts(); kept = [e for e in cnt.index if cnt[e] == dur[per].get(e, -1)]
            ev = gy[gy.event.isin(kept)].groupby('event')[['observed', *preds, 'r0', 'r1']].sum()
            for k in list(preds) + ['r0', 'r1']:
                scores.append(dict(year=yr, network=net, target=tgt, inside=inside, variant=k,
                                   daily_rmse=K.rmse(gy.observed, gy[k]), event_rmse=K.rmse(ev.observed, ev[k]),
                                   abs_bias=K.abs_bias(gy.observed, gy[k])))
S = pd.DataFrame(scores); S.to_csv(out / 'scores.csv', index=False)
pd.DataFrame(coefs).to_csv(out / 'regime_slopes.csv', index=False)
pd.concat(daily).to_csv(out / 'paired_daily.csv.gz', index=False)
pd.set_option('display.width', 250)
print(pd.DataFrame(coefs).pivot(index='regime', columns='network', values='b_per_km').round(3).to_string())
prim = S[S.target != '南天池']
print(prim.groupby(['network', 'target', 'variant'])[['daily_rmse', 'event_rmse', 'abs_bias']].mean().round(2).to_string())
