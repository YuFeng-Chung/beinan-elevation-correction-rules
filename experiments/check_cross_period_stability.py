"""Cross-period stability of the regime-dependent terrain findings (2008-2024, three blocks).
Blocks: P1 2008-2014 (WRA yearbooks), P2 2015-2019, P3 2020-2024 (WRA v2 QC'd series); CODiS stations
with >= 730 valid days inside the block. Normaliser: mean of the WRA gauges reporting that day (>= 7 of 9).
For each block and regime: (i) elevation gradient of log station ratio; (ii) the fixed factor model chosen
on 2015-2023 (NE_monsoon z+dcoast_km; Meiyu z+slope5; Summer_heavy z+slope5; Typhoon z+Sx_E): coefficient,
t value, and grouped leave-one-location-out CV gain vs z only. No reselection.
Usage: python3 check_cross_period_stability.py <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import check_tread_station_validation as T
import check_ked_benchmark as K
from check_regime_orography_v2 import typhoon_days
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
FULL = pd.date_range('2008-01-01', '2024-12-31')
inv = pd.read_csv(HERE / 'runs/20261123-exploratory-v2/source_station_inventory.csv')
v2 = pd.read_csv(HERE / 'runs/20261123-exploratory-v2/rain_analysis_mm.csv', parse_dates=['date']).set_index('date')[inv.station]
yb = pd.concat([pd.read_csv(p, index_col='date', parse_dates=True)[inv.station] for y, p in K.YEAR_INPUT.items()])
wra = pd.concat([yb, v2]).sort_index(); wra = wra[~wra.index.duplicated()].reindex(FULL)
series = {n: wra[n] for n in inv.station}
meta = pd.read_csv(T.CODIS / '測站清單_CODiS_流域內及5km.csv')
for _, m in meta.iterrows():
    f = list((T.CODIS / '逐日_主要要素').glob(f"{m['站號']}_*_逐日_主要要素.csv"))
    if len(f) != 1: continue
    s = pd.read_csv(f[0], parse_dates=['date'], index_col='date')['P_mm'].mask(lambda x: x < 0).reindex(FULL)
    series[f"{m['站名']}({m['站號']})"] = s.where(s.shift(1).notna())
F = pd.read_csv(HERE / 'runs/20261208-exposure-mechanism-v1/station_terrain_features_v2.csv').set_index('station')
cnt = wra.notna().sum(axis=1); basin = wra.mean(axis=1).where(cnt >= 7)
TY, TY1 = typhoon_days(), typhoon_days(1)
m = FULL.month; reg = pd.Series('Other', index=FULL)
reg[(m >= 10) | (m <= 3)] = 'NE_monsoon'; reg[(m >= 5) & (m <= 6)] = 'Meiyu'
reg[(m >= 7) & (m <= 9) & (basin < 30)] = 'Summer_light'; reg[(m >= 7) & (m <= 9) & (basin >= 30)] = 'Summer_heavy'
reg[FULL.isin(TY1) & ~FULL.isin(TY)] = 'Typhoon_after'; reg[FULL.isin(TY)] = 'Typhoon'
MODEL = {'NE_monsoon': 'dcoast_km', 'Meiyu': 'slope5', 'Summer_light': 'slope5', 'Summer_heavy': 'slope5', 'Typhoon': 'Sx_E'}
BLOCKS = {'P1_2008-2014': ('2008', '2014'), 'P2_2015-2019': ('2015', '2019'), 'P3_2020-2024': ('2020', '2024')}
rows, ratio_rows = [], []
for bname, (a, b) in BLOCKS.items():
    inb = (FULL >= f'{a}-01-01') & (FULL <= f'{b}-12-31')
    for rname, fac in MODEL.items():
        mask = pd.Series(inb, index=FULL) & (reg == rname) & basin.notna()
        rat = {}
        for k, s in series.items():
            if k not in F.index: continue
            if s[inb].notna().sum() < 730: continue
            mm = mask & s.notna()
            if mm.sum() >= max(10, 0.5 * mask.sum()) and basin[mm].sum() > 0:
                rat[k] = s[mm].sum() / basin[mm].sum()
        g = pd.DataFrame({'ratio': rat}).join(F); y = np.log(g.ratio.to_numpy()); locs = g['loc'].to_numpy()
        for k, v in rat.items(): ratio_rows.append(dict(block=bname, regime=rname, station=k, ratio=v))
        def X(cols):
            M = np.c_[np.ones(len(g)), g[cols].to_numpy(float)]; M[:, 1] /= 1000; return M
        def cvr(cols):
            M = X(cols); p = np.full(len(g), np.nan)
            for l in np.unique(locs):
                te = locs == l; p[te] = M[te] @ np.linalg.lstsq(M[~te], y[~te], rcond=None)[0]
            return float(np.sqrt(np.mean((p - y) ** 2)))
        M = X(['z', fac]); bb = np.linalg.lstsq(M, y, rcond=None)[0]; r = y - M @ bb
        se = np.sqrt(np.diag(np.linalg.inv(M.T @ M)) * (r @ r) / max(len(y) - 3, 1))
        bz = np.polyfit(g.z / 1000, y, 1)[0]
        rows.append(dict(block=bname, regime=rname, days=int(mask.sum()), stations=len(g), basin_share=float(basin[mask].sum() / basin[pd.Series(inb, index=FULL)].sum()),
                         z_only_grad=bz, factor=fac, b_z=bb[1], t_z=bb[1] / se[1], b_factor=bb[2], t_factor=bb[2] / se[2],
                         cv_z=cvr(['z']), cv_zf=cvr(['z', fac])))
Rr = pd.DataFrame(rows); Rr['gain_pct'] = 100 * (1 - Rr.cv_zf / Rr.cv_z)
Rr.to_csv(out / 'cross_period_stability.csv', index=False); pd.DataFrame(ratio_rows).to_csv(out / 'cross_period_station_ratios.csv', index=False)
pd.set_option('display.width', 250)
print(Rr.round(3).to_string(index=False))
