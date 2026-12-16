"""D2 (2026-12-11): does adding the 3 key gauges (紅葉山, 南天池, 紅石) match adding all gauges in MEASURED error,
as it does in unsafe (failure) area?
Period 2015-01..2016-12 (the only window in which all three key gauges report; 7 of the 23 CWA gauges start in 2019+,
so 'all' = the 16 CWA gauges with data). Sources: WRA 9 (QC'd, runs/20261123-exploratory-v2) + CWA daily (CODiS, P_mm<0 -> NaN).
Networks: base9 | key3 | all16 | random3 (500 draws, seed 20261211). Leave-one-out: a target never uses itself or a gauge
within 1 km (co-located pairs 向陽(2)/向陽, 台東(7)/臺東). Methods: IDW p=3; IDW + elevation multiplier only where the rule
allows (covered and nearest upper gauge <=12 km in that network), b = slope of ln(mean daily rain) on elevation (km) over the
sources, 2015-16. Scores on the base9 valid days: daily RMSE, event-total RMSE (paper's source events), |cumulative bias|.
Zone = 9-gauge failure-map class of the target (upper gauge >20 km or none = unsafe). Fair summary excludes the 3 key gauges
as targets and merges co-located pairs. Unsafe area: 200 m basin cells, nearest gauge at/above cell elevation >20 km.
Usage: python3 check_gauge_addition_error.py <out_dir>   (run from the 00Call4Paper mount; first run in the Claude Science VM)"""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; R = HERE / 'runs'; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
CD = HERE.parent.parent / '1-1測站不足_第一篇' / 'RawData' / '外部資料_氣象署CODiS_20261121'
cfg = json.loads((R / '20261124-r1-event-scales-v1/protocol.json').read_text())
days = pd.date_range('2015-01-01', '2016-12-31')
src = pd.read_csv(R / '20261123-exploratory-v2/source_station_inventory.csv')
wra = pd.read_csv(R / '20261123-exploratory-v2/rain_analysis_mm.csv', parse_dates=['date']).set_index('date').reindex(days)
tf = pd.read_csv(R / '20261208-expanded-stations-v1/station_terrain_features_all.csv'); tf = tf[tf.set == 'original']
st, rain = {}, {}
for r in src.itertuples(): st[r.station] = dict(x=r.x, y=r.y, z=r.dem_elevation_m, agency='WRA'); rain[r.station] = wra[r.station]
for r in tf.itertuples():
    if '(' not in r.station: continue
    code = r.station.split('(')[1].rstrip(')'); fs = glob.glob(str(CD / '逐日_主要要素' / f'{code}_*_逐日_主要要素.csv'))
    if not fs: continue
    s = pd.read_csv(fs[0], parse_dates=['date'], index_col='date')['P_mm'].mask(lambda x: x < 0).reindex(days)
    if s.notna().sum() < 300: continue
    st[r.station] = dict(x=r.x, y=r.y, z=r.z, agency='CWA'); rain[r.station] = s
for k, v in st.items():
    m = tf[tf.station.str.startswith(k.split('(')[0])]; v['tpi5'] = float(m.TPI5.iloc[0]) if len(m) else np.nan
RAIN = pd.DataFrame(rain); valid = RAIN.notna().sum()
WRA9 = src.station.tolist(); CWA = [k for k in st if st[k]['agency'] == 'CWA']; KEY = ['紅葉山(C0S680)', '南天池(C1V190)', '紅石(C0S760)']
XY = {k: (v['x'], v['y']) for k, v in st.items()}; Z = {k: v['z'] for k, v in st.items()}; TARGETS = [k for k in st if valid[k] >= 500]
core = wra.drop(columns=cfg['core_excluded']); d = cfg['events']['primary']
good = core.notna().sum(axis=1).ge(cfg['minimum_reporting_core_gauges']).to_numpy()
wet = core.ge(d['threshold_mm']).sum(axis=1).ge(cfg['wet_gauge_count']).to_numpy() & good
hits = np.flatnonzero(wet); cuts = [i for i, (a, b) in enumerate(zip(hits[:-1], hits[1:]), 1) if b - a > d['max_bridge_days'] + 1 or not good[a:b + 1].all()]
ev = pd.Series(-1, index=days); dur = {}
for h in np.split(hits, cuts):
    s0, s1 = h[[0, -1]]
    if s0 == 0 or s1 == len(days) - 1 or days[s0].year != days[s1].year: continue
    e = len(dur); ev.iloc[s0:s1 + 1] = e; dur[e] = s1 - s0 + 1
km = lambda a, b: np.hypot(XY[a][0] - XY[b][0], XY[a][1] - XY[b][1]) / 1000
srcs_for = lambda t, pool: [s for s in pool if s != t and km(t, s) >= 1.0]
def geometry(t, S):
    zs = np.array([Z[s] for s in S]); up = [s for s in S if Z[s] >= Z[t]]
    return bool(zs.min() <= Z[t] <= zs.max()), (min(km(t, s) for s in up) if up else np.inf)
def predict(t, S):
    X = RAIN[S].to_numpy(float); w = np.array([km(t, s) for s in S]) ** -3.0; ok = np.isfinite(X); ww = np.where(ok, w, 0); n = ok.sum(1); den = ww.sum(1)
    f = lambda adj: np.where(n >= 2, (np.where(ok, X, 0) * ww * adj).sum(1) / np.where(den > 0, den, np.nan), np.nan)
    r0 = f(1.0); cov, upk = geometry(t, S); use = cov and upk <= 12
    if use:
        b = np.polyfit(np.array([Z[s] for s in S]) / 1000, np.log(RAIN[S].mean().values), 1)[0]
        r1 = f(np.exp(b * (Z[t] - np.array([Z[s] for s in S])) / 1000))
    else: r1 = r0
    return r0, r1, cov, upk, use
def score(t, p, mask):
    o = RAIN[t].to_numpy(float); m = mask & np.isfinite(p); rm = float(np.sqrt(np.mean((p[m] - o[m]) ** 2))); bias = abs(p[m].sum() - o[m].sum()) / o[m].sum() * 100
    E = pd.DataFrame({'o': o, 'p': p, 'e': ev.values, 'm': m})[lambda x: x.e >= 0]
    full = [e for e, g in E.groupby('e') if g.m.all() and len(g) == dur[e]]; Ee = E[E.e.isin(full)].groupby('e')[['o', 'p']].sum()
    return rm, (float(np.sqrt(np.mean((Ee.p - Ee.o) ** 2))) if len(Ee) else np.nan), bias, len(Ee)
base_mask = {t: np.isfinite(RAIN[t].to_numpy(float)) & np.isfinite(predict(t, srcs_for(t, WRA9))[0]) for t in TARGETS}
cls = {}
for t in TARGETS:
    _, upk = geometry(t, srcs_for(t, WRA9)); cls[t] = 'unsafe' if (not np.isfinite(upk) or upk > 20) else ('caution' if upk > 12 else 'safe')
def run(name, added):
    rows = []
    for t in TARGETS:
        r0, r1, cov, upk, use = predict(t, srcs_for(t, WRA9 + added))
        for meth, p in (('IDW', r0), ('IDW+rule', r1)):
            rm, erm, bias, ne = score(t, p, base_mask[t])
            rows.append(dict(scenario=name, target=t, method=meth, zone9=cls[t], ridge=bool(st[t]['tpi5'] >= 400), covered=cov, upper_km=round(upk, 2),
                             multiplier_used=bool(use and meth != 'IDW'), daily_rmse=rm, event_rmse=erm, abs_bias_pct=bias, n_events=ne, n_days=int(base_mask[t].sum())))
    return rows
S = pd.DataFrame(sum([run(n, a) for n, a in [('base9', []), ('key3', KEY), ('all16', CWA)]], []))
rng = np.random.default_rng(20261211); draws = [list(rng.choice(CWA, 3, replace=False)) for _ in range(500)]
Rn = pd.DataFrame(sum([[dict(r, draw=i) for r in run('random3', dr)] for i, dr in enumerate(draws)], []))
B = S[S.scenario == 'base9'].set_index(['target', 'method'])
for D in (S, Rn):
    for c in ['daily_rmse', 'event_rmse']: D['d_' + c] = [(r[c] - B.loc[(r.target, r.method), c]) / B.loc[(r.target, r.method), c] * 100 for _, r in D.iterrows()]
    D['d_abs_bias_pct'] = [r.abs_bias_pct - B.loc[(r.target, r.method), 'abs_bias_pct'] for _, r in D.iterrows()]
S.to_csv(out / 'D2_scenario_scores.csv', index=False)
LOC = {'向陽(C0S750)': '向陽(2)', '臺東(467660)': '台東(7)'}; M = ['d_daily_rmse', 'd_event_rmse', 'd_abs_bias_pct']
def fair(D, keys, zone):
    D = D[~D.target.isin(KEY)].assign(loc=lambda d: d.target.map(lambda t: LOC.get(t, t)))
    if zone != 'all': D = D[D.zone9 == zone]
    return D.groupby(keys + ['loc'])[M].mean().groupby(keys).mean()
rows = []
for zone in ['unsafe', 'all']:
    for meth in ['IDW', 'IDW+rule']:
        fx = fair(S[S.method == meth], ['scenario'], zone); rx = fair(Rn[Rn.method == meth], ['draw'], zone)
        for sc in ['key3', 'all16']: rows.append(dict(targets=zone, method=meth, scenario=sc, **fx.loc[sc].round(2).to_dict()))
        rows.append(dict(targets=zone, method=meth, scenario='random3 median [5%, 95%]', **{k: f'{rx[k].median():.2f} [{rx[k].quantile(.05):.2f}, {rx[k].quantile(.95):.2f}]' for k in M}))
        rows.append(dict(targets=zone, method=meth, scenario='share of random draws worse than key3', **{k: round(float((rx[k] > fx.loc['key3', k]).mean()), 3) for k in M}))
pd.DataFrame(rows).to_csv(out / 'D2_summary_fair.csv', index=False); print(pd.DataFrame(rows).to_string(index=False))
