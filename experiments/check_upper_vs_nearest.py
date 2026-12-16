"""D1 (2026-12-11): does 'nearest upper gauge' distance discriminate R1/KED improvement better than 'nearest any gauge'?
No re-estimation: uses existing per-case outputs.
  A) 95-case synthesis (runs/20261208-elevation-support-synthesis-v1/support_cases_with_upper_gauge.csv), primary & supported cases
  B) 10 preregistered external stations (runs/20261208-upper-gauge-test-v1/scores.csv + cases.csv), primary cases
AUC = P(distance of an improved case < distance of a deteriorated case); Spearman with the % change.
Usage: python3 check_upper_vs_nearest.py <out_dir>   (first run in the Claude Science VM on 2026-12-11)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent / 'runs'; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
src = pd.read_csv(R / '20261123-exploratory-v2/source_station_inventory.csv')
ext = pd.read_csv(R / '20261123-exploratory-v2/external_station_inventory.csv')
tf = pd.read_csv(R / '20261208-expanded-stations-v1/station_terrain_features_all.csv'); tf = tf[tf.set == 'original']
syn = pd.read_csv(R / '20261208-elevation-support-synthesis-v1/support_cases_with_upper_gauge.csv')
SRC = src.station.tolist(); coord = {r.station: (r.x, r.y, r.dem_elevation_m) for _, r in src.iterrows()}
wra = {f'WRA_{k:02d}': s for k, s in enumerate(SRC, 1)}; coord.update({k: coord[v] for k, v in wra.items()})
coord.update({r.station: (r.x, r.y, np.nan) for _, r in ext.iterrows()})
coord['82S580'] = coord['茶改東部分場']; coord['72S200'] = coord['東改班鳩分場']
g = tf[tf.station.str.startswith('紅葉山')].iloc[0]; coord['紅葉山'] = (g.x, g.y, np.nan)
DROP = {'no_wulu': ['霧鹿'], 'no_xiangyang': ['向陽(2)'], '霧鹿': ['霧鹿'], '向陽(2)': ['向陽(2)'], 'all_9': [], 'without_wulu': ['霧鹿'], 'without_xiangyang': ['向陽(2)']}
def keep(net, tgt): return [s for s in SRC if s != wra.get(tgt)] if net == 'Source_LOSOCV' else [s for s in SRC if s not in DROP.get(net, [])]
def nearest(x, y, ks): return min(np.hypot(coord[s][0] - x, coord[s][1] - y) / 1000 for s in ks)
syn['nearest_km'] = [nearest(*coord[r.target][:2], keep(r.network, r.target)) for r in syn.itertuples()]
A = syn[syn.primary_target & syn.support]
sc = pd.read_csv(R / '20261208-upper-gauge-test-v1/scores.csv'); cs = pd.read_csv(R / '20261208-upper-gauge-test-v1/cases.csv')
cs['nearest_km'] = [nearest(r.x, r.y, keep(r.network, r.station)) for r in cs.itertuples()]
B = sc.merge(cs[['station', 'network', 'nearest_km']], on=['station', 'network'])
B = B[B.primary & B.support].rename(columns={'upper_km': 'upper_gauge_km', 'd_bias': 'pct_bias'})
def auc(s, y):
    a, b = s[y], s[~y]
    return np.nan if len(a) == 0 or len(b) == 0 else float(np.mean([(i < j) + 0.5 * (i == j) for i in a for j in b]))
rows = []
for lab, D, ms in [('95-case synthesis, supported', A, ['pct_daily', 'pct_event', 'pct_bias']), ('10 external stations', B, ['pct_daily', 'pct_event', 'pct_bias'])]:
    for m in ms:
        E = D.dropna(subset=[m, 'upper_gauge_km']); y = (E[m] < 0).to_numpy(); r = dict(set=lab, metric=m, n=len(E), n_improved=int(y.sum()))
        for c in ['upper_gauge_km', 'nearest_km']:
            r[f'AUC_{c}'] = round(auc(E[c].to_numpy(), y), 3); r[f'spearman_{c}'] = round(E[c].rank().corr(E[m].rank()), 3)
        rows.append(r)
pd.DataFrame(rows).to_csv(out / 'D1_upper_vs_nearest_discrimination.csv', index=False)
st = B.groupby('station').agg(upper=('upper_gauge_km', 'median'), nearest=('nearest_km', 'median'), daily=('pct_daily', 'median'))
st.round(3).to_csv(out / 'D1_external_station_level.csv')
print(pd.DataFrame(rows).to_string(index=False)); print(st.round(2))
print('station-level Spearman upper', round(st.upper.rank().corr(st.daily.rank()), 3), 'nearest', round(st.nearest.rank().corr(st.daily.rank()), 3))
