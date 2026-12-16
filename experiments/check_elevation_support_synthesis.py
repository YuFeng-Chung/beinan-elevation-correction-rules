"""Elevation-support synthesis across all existing comparisons (no model refits).

Each case = (period, network, target, method family) comparing a terrain-magnitude
variant against its own no-terrain baseline:
  * elevation multiplier R1 vs R0 (distance/adaptive, IDW, OK)
  * KED (elevation drift) vs OK
Elevation support = target DEM elevation within [min, max] of the gauges retained
for that case. Extrapolation distance = metres outside that range (0 if inside).

Sources (all previously verified runs):
  A  2015-2024 source LOSOCV + low-elev controls: 20261208-qc-aligned-integration-v1,
     20261208-ked-benchmark-v1/A_*
  B  2008-2014 high-mountain backtests: 20261124-coverage-r1-v1, -coverage-2008-2009-holdout-v1,
     20261208-ked-benchmark-v1/B_*
  C  2015-2016 locked holdout: 20261208-ked-benchmark-v1/C_* (incl. Kriging/distance R0/R1)
Usage: python3 check_elevation_support_synthesis.py <new_output_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs'
KED = RUNS / '20261208-ked-benchmark-v1'
QC = RUNS / '20261208-qc-aligned-integration-v1'
V2 = RUNS / '20261123-exploratory-v2'


def extrap(z0, lo, hi):
    return float(max(lo - z0, z0 - hi, 0.0))


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    rows = []
    # ---------------- A: 2015-2024
    fits = pd.read_csv(KED / 'A_variogram_fits.csv').set_index('target')
    st = pd.read_csv(QC / 'exp1_exp4_station_metrics_qc.csv')
    st['absRB'] = st.RB_pct.abs()
    for tgt, f in fits.iterrows():
        sup = dict(support=bool(f.inside_range), extrap_m=extrap(f.target_elev, f.src_min, f.src_max),
                   target_elev=f.target_elev, src_min=f.src_min, src_max=f.src_max)
        stage = f.stage
        s = st[(st.Station_ID == tgt) & (st.Stage == stage)]
        for m, fam in [('OK', 'OK'), ('IDW', 'IDW'), ('AdaptiveDist', 'distance')]:
            r0 = s[(s.Method == m) & (s.Version == 'R0')].iloc[0]; r1 = s[(s.Method == m) & (s.Version == 'R1')].iloc[0]
            rows.append(dict(period='A_2015-2024', network=stage, target=tgt, family=f'R1_{fam}', **sup,
                             d_daily=r1.RMSE - r0.RMSE, base_daily=r0.RMSE, d_event=np.nan, base_event=np.nan,
                             d_bias=r1.absRB - r0.absRB, base_bias=r0.absRB))
    a = pd.read_csv(KED / 'A_2015_2024_station_metrics.csv')
    for tgt, g in a.groupby('target'):
        f = fits.loc[tgt]; ok = g[g.method == 'OK'].iloc[0]; kd = g[g.method == 'KED'].iloc[0]
        rows.append(dict(period='A_2015-2024', network=f.stage, target=tgt, family='KED_vs_OK',
                         support=bool(f.inside_range), extrap_m=extrap(f.target_elev, f.src_min, f.src_max),
                         target_elev=f.target_elev, src_min=f.src_min, src_max=f.src_max,
                         d_daily=kd.RMSE - ok.RMSE, base_daily=ok.RMSE, d_event=np.nan, base_event=np.nan,
                         d_bias=abs(kd.RB_pct) - abs(ok.RB_pct), base_bias=abs(ok.RB_pct)))
    # ---------------- B: 2008-2014 (mean over the 7 years per case; per-year kept separately)
    bf = pd.read_csv(KED / 'B_variogram_fits.csv').drop_duplicates(['network', 'target']).set_index(['network', 'target'])
    sc = pd.concat([pd.read_csv(RUNS / '20261124-coverage-r1-v1/scores.csv'),
                    pd.read_csv(RUNS / '20261124-coverage-2008-2009-holdout-v1/scores.csv')])
    sc['absRB'] = sc.rb.abs()
    piv = sc[sc.variant.isin(['r0', 'r1'])].pivot_table(index=['year', 'network', 'target', 'method', 'scale'],
                                                      columns='variant', values=['rmse', 'absRB']).reset_index()
    piv.columns = ['_'.join(c).strip('_') for c in piv.columns]
    yearly = []
    for _, r in piv.iterrows():
        yearly.append(dict(year=r.year, network=r.network, target=r.target, family=f'R1_{r.method}', scale=r.scale,
                           d_rmse=r.rmse_r1 - r.rmse_r0, base_rmse=r.rmse_r0, d_bias=r.absRB_r1 - r.absRB_r0, base_bias=r.absRB_r0))
    kb = pd.read_csv(KED / 'B_2008_2014_scores.csv')
    kp = kb[kb.variant.isin(['r0', 'ked'])].pivot_table(index=['year', 'network', 'target'], columns='variant',
                                                         values=['daily_rmse', 'event_rmse', 'annual_abs_bias']).reset_index()
    kp.columns = ['_'.join(c).strip('_') for c in kp.columns]
    for _, r in kp.iterrows():
        yearly.append(dict(year=r.year, network=r.network, target=r.target, family='KED_vs_OK', scale='annual_daily',
                           d_rmse=r.daily_rmse_ked - r.daily_rmse_r0, base_rmse=r.daily_rmse_r0,
                           d_bias=r.annual_abs_bias_ked - r.annual_abs_bias_r0, base_bias=r.annual_abs_bias_r0))
        yearly.append(dict(year=r.year, network=r.network, target=r.target, family='KED_vs_OK', scale='event_total',
                           d_rmse=r.event_rmse_ked - r.event_rmse_r0, base_rmse=r.event_rmse_r0, d_bias=np.nan, base_bias=np.nan))
    y = pd.DataFrame(yearly)
    y['family'] = y.family.replace({'R1_kriging': 'R1_OK', 'R1_idw': 'R1_IDW'})
    y = y.join(bf[['target_elev', 'src_min', 'src_max', 'inside_range']], on=['network', 'target'])
    y['support'] = y.inside_range.astype(bool)
    y['extrap_m'] = [extrap(a, b, c) for a, b, c in zip(y.target_elev, y.src_min, y.src_max)]
    y.drop(columns='inside_range').to_csv(out / 'B_yearly_cases.csv', index=False)
    for (net, tgt, fam), g in y.groupby(['network', 'target', 'family']):
        d = g[g.scale == 'annual_daily']; e = g[g.scale == 'event_total']
        rows.append(dict(period='B_2008-2014', network=net, target=tgt, family=fam, support=bool(d.support.iloc[0]),
                         extrap_m=d.extrap_m.iloc[0], target_elev=d.target_elev.iloc[0], src_min=d.src_min.iloc[0], src_max=d.src_max.iloc[0],
                         d_daily=d.d_rmse.mean(), base_daily=d.base_rmse.mean(), d_event=e.d_rmse.mean(), base_event=e.base_rmse.mean(),
                         d_bias=d.d_bias.mean(), base_bias=d.base_bias.mean(),
                         years_daily_improved=int((d.d_rmse < 0).sum()), years_event_improved=int((e.d_rmse < 0).sum()),
                         years_bias_improved=int((d.d_bias < 0).sum()), n_years=len(d)))
    # ---------------- C: 2015-2016
    cs = pd.read_csv(KED / 'C_2015_2016_scores.csv')
    tz = pd.read_csv(RUNS / '20261124-coverage-r1-v1/coefficients.csv').drop_duplicates('target').set_index('target').target_elevation_m
    src = pd.read_csv(V2 / 'source_station_inventory.csv').set_index('station').dem_elevation_m
    for (net, tgt), g in cs.groupby(['network', 'target']):
        keep = src.index if net == '全九站' else src.index.drop(net)
        lo, hi, z0 = src[keep].min(), src[keep].max(), tz[tgt]
        v = g.set_index('variant')
        for fam, var, base in [('R1_OK', 'Kriging_R1', 'Kriging_R0'), ('R1_distance', 'distance_R1', 'distance_R0'),
                               ('KED_vs_OK', 'KED', 'Kriging_R0')]:
            rows.append(dict(period='C_2015-2016', network=net, target=tgt, family=fam, support=bool(lo <= z0 <= hi),
                             extrap_m=extrap(z0, lo, hi), target_elev=z0, src_min=lo, src_max=hi,
                             d_daily=v.loc[var, 'daily_rmse'] - v.loc[base, 'daily_rmse'], base_daily=v.loc[base, 'daily_rmse'],
                             d_event=np.nan, base_event=np.nan,
                             d_bias=v.loc[var, 'abs_bias'] - v.loc[base, 'abs_bias'], base_bias=v.loc[base, 'abs_bias']))
    cases = pd.DataFrame(rows)
    cases['primary_target'] = ~cases.target.isin(['南天池'])
    for k in ('daily', 'event', 'bias'):
        cases[f'pct_{k}'] = 100 * cases[f'd_{k}'] / cases[f'base_{k}']
    cases.to_csv(out / 'support_cases.csv', index=False)

    # ---------------- summaries
    def summarize(df, by):
        res = []
        for key, g in df.groupby(by):
            key = key if isinstance(key, tuple) else (key,)
            r = dict(zip(by, key)); r['n_cases'] = len(g)
            for k in ('daily', 'event', 'bias'):
                x = g[f'd_{k}'].dropna(); p = g[f'pct_{k}'].dropna()
                r[f'{k}_n'] = len(x); r[f'{k}_improved'] = int((x < 0).sum())
                r[f'{k}_median_pct'] = float(p.median()) if len(p) else np.nan
                r[f'{k}_worst_pct'] = float(p.max()) if len(p) else np.nan
            r['all_three_or_available_improved'] = int(((g.d_daily < 0) & (g.d_bias < 0) & ((g.d_event < 0) | g.d_event.isna())).sum())
            res.append(r)
        return pd.DataFrame(res)

    prim = cases[cases.primary_target]
    s1 = summarize(prim, ['support']); s1.to_csv(out / 'summary_by_support.csv', index=False)
    s2 = summarize(prim, ['support', 'family']); s2.to_csv(out / 'summary_by_support_family.csv', index=False)
    s3 = summarize(prim, ['period', 'support']); s3.to_csv(out / 'summary_by_period_support.csv', index=False)
    s4 = summarize(cases, ['support']); s4.to_csv(out / 'summary_by_support_incl_nantianchi.csv', index=False)
    # extrapolation-distance relation (unsupported cases)
    un = prim[~prim.support]
    corr = {k: float(un[['extrap_m', f'pct_{k}']].dropna().corr(method='spearman').iloc[0, 1]) for k in ('daily', 'bias')}
    (out / 'manifest.json').write_text(json.dumps(dict(
        script='experiments/check_elevation_support_synthesis.py', n_cases=len(cases), n_primary=len(prim),
        support_rule='target DEM elevation within [min,max] of retained gauges for that case',
        spearman_extrap_vs_pct_unsupported=corr), ensure_ascii=False, indent=2))
    pd.set_option('display.width', 250)
    cols = ['n_cases', 'daily_n', 'daily_improved', 'daily_median_pct', 'event_n', 'event_improved', 'event_median_pct',
            'bias_n', 'bias_improved', 'bias_median_pct', 'all_three_or_available_improved']
    print(s1[['support'] + cols].round(1).to_string(index=False))
    print(s2[['support', 'family'] + cols].round(1).to_string(index=False))
    print(s3[['period', 'support'] + cols].round(1).to_string(index=False))
    print(s4[['support'] + cols].round(1).to_string(index=False))
    print('spearman (unsupported, extrap vs %change):', corr)
    print(cases[['period', 'network', 'target', 'family', 'support', 'extrap_m', 'pct_daily', 'pct_event', 'pct_bias']].round(1).to_string(index=False))


if __name__ == '__main__':
    main()
