"""Five robustness checks for the regime terrain factors (2008-2024, blocks P1/P2/P3).
Factors: NE_monsoon dcoast_km | Meiyu slope5 | Summer_light slope5 | Summer_heavy slope5 | Typhoon Sx_E
Stations: original (daily series) + 35 expanded CODiS (block/regime aggregates) unless stated.
 (1) location control: z + factor + x + y (km trend surface); factor coefficient and t
 (2) spatial block CV (leave-one-20 km-cell-out): gain of z+factor over z, and of z+x+y+factor over z+x+y;
     Moran's I of residuals (inverse distance, <= 30 km) for z-only and z+factor
 (3) leave-one-typhoon-out (original stations, daily): Typhoon z+Sx_E coefficient range and t range
 (4) agency/instrument dummies (WRA, CWA auto, CWA manned/agricultural): factor coefficient and t
 (5) normaliser: WRA median, and mean of WRA gauges below 500 m (original stations, daily)
Usage: python3 check_robustness_five.py <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
sys.argv = ['x', str(out / '_tmp')]
src = open(HERE / 'check_cross_period_stability.py', encoding='utf-8').read().split('MODEL = ')[0]
exec(src)  # defines FULL, wra, series, basin, reg, typhoon days, inv, F(old)
from check_regime_orography_v2 import TY as TYFILE
F = pd.read_csv(HERE / 'runs/20261208-expanded-stations-v1/station_terrain_features_all.csv').set_index('station').drop(columns=['set'])
MODEL = {'NE_monsoon': 'dcoast_km', 'Meiyu': 'slope5', 'Summer_light': 'slope5', 'Summer_heavy': 'slope5', 'Typhoon': 'Sx_E'}
BLOCKS = {'P1': ('2008', '2014'), 'P2': ('2015', '2019'), 'P3': ('2020', '2024')}
def agency(name):
    if '(' not in name: return 'WRA'
    code = name.split('(')[-1].rstrip(')')
    if code.startswith(('C0', 'C1')): return 'CWA_auto'
    return 'CWA_other'
def ratios_from_daily(norm, mask_extra=None):
    rows = []
    for bn, (a, b) in BLOCKS.items():
        inb = (FULL >= f'{a}-01-01') & (FULL <= f'{b}-12-31')
        for rname in MODEL:
            mask = pd.Series(inb, index=FULL) & (reg == rname) & norm.notna()
            if mask_extra is not None: mask &= mask_extra
            for k, s in series.items():
                if k not in F.index or s[inb].notna().sum() < 730: continue
                mm = mask & s.notna()
                if mm.sum() >= max(10, 0.5 * mask.sum()) and norm[mm].sum() > 0:
                    rows.append(dict(block=bn, regime=rname, station=k, ratio=s[mm].sum() / norm[mm].sum()))
    return pd.DataFrame(rows)
orig = ratios_from_daily(basin); orig['set'] = 'original'
exp = pd.read_csv(HERE / 'runs/20261208-expanded-stations-v1/expanded_station_ratios.csv')
exp = exp[exp.block.isin(BLOCKS) & exp.regime.isin(MODEL)][['block', 'regime', 'station', 'ratio']]; exp['set'] = 'expanded'
pool = pd.concat([orig, exp]).join(F, on='station')
pool['xk'] = (pool.x - pool.x.mean()) / 1000; pool['yk'] = (pool.y - pool.y.mean()) / 1000
pool['cell'] = (pool.x // 20000).astype(int).astype(str) + '_' + (pool.y // 20000).astype(int).astype(str)
pool['agency'] = pool.station.map(agency)
def design(g, cols):
    M = [np.ones(len(g))]
    for c in cols:
        if c == 'z': M.append(g.z.to_numpy() / 1000)
        elif c.startswith('dum_'): M.append((g.agency == c[4:]).astype(float).to_numpy())
        else: M.append(g[c].to_numpy(float))
    return np.column_stack(M)
def fit(g, cols):
    y = np.log(g.ratio.to_numpy()); X = design(g, cols); b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ b
    dof = max(len(y) - X.shape[1], 1); cov = np.linalg.pinv(X.T @ X) * (r @ r) / dof
    return b, b / np.sqrt(np.diag(cov)), r
def cv(g, cols, key):
    y = np.log(g.ratio.to_numpy()); X = design(g, cols); p = np.full(len(g), np.nan)
    for c in g[key].unique():
        te = (g[key] == c).to_numpy(); p[te] = X[te] @ np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]
    return float(np.sqrt(np.nanmean((p - y) ** 2)))
def moran(g, r):
    xy = g[['x', 'y']].to_numpy(); d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)) / 1000
    W = np.where((d > 0) & (d <= 30), 1 / np.maximum(d, 0.5), 0.0); z = r - r.mean()
    return float(len(r) / W.sum() * (z @ W @ z) / (z @ z)) if W.sum() > 0 else np.nan
R1 = []
for (bn, rn), g in pool.groupby(['block', 'regime']):
    f = MODEL[rn]; g = g.dropna(subset=['z', f])
    b0, t0, r0 = fit(g, ['z', f]); b1, t1, _ = fit(g, ['z', f, 'xk', 'yk']); b4, t4, _ = fit(g, ['z', f, 'dum_CWA_auto', 'dum_CWA_other'])
    _, _, rz = fit(g, ['z'])
    R1.append(dict(block=bn, regime=rn, factor=f, n=len(g), b=b0[2], t=t0[2], b_xy=b1[2], t_xy=t1[2], b_agency=b4[2], t_agency=t4[2],
                   cvgain_block_pct=100 * (1 - cv(g, ['z', f], 'cell') / cv(g, ['z'], 'cell')),
                   cvgain_block_given_xy_pct=100 * (1 - cv(g, ['z', 'xk', 'yk', f], 'cell') / cv(g, ['z', 'xk', 'yk'], 'cell')),
                   moran_z=moran(g, rz), moran_zf=moran(g, r0)))
R1 = pd.DataFrame(R1); R1.to_csv(out / 'checks_1_2_4_pooled.csv', index=False)
# (3) leave-one-typhoon-out on original stations
ty = pd.read_csv(TYFILE, dtype={'official_path_category': str})
ty = ty[ty.id.astype(str).str[:4].astype(int).between(2008, 2024)]
R3 = []
for _, t in ty.iterrows():
    days = pd.date_range(pd.Timestamp(t.sea_start_datetime).normalize(), pd.Timestamp(t.sea_end_datetime).normalize())
    keep = pd.Series(~FULL.isin(days), index=FULL)
    rr = ratios_from_daily(basin, keep); rr = rr[rr.regime == 'Typhoon'].join(F, on='station')
    for bn, g in rr.groupby('block'):
        if not ((days >= f'{BLOCKS[bn][0]}-01-01') & (days <= f'{BLOCKS[bn][1]}-12-31')).any(): continue
        b, tv, _ = fit(g, ['z', 'Sx_E']); R3.append(dict(block=bn, dropped=f'{t.id}{t.cht_name}', b=b[2], t=tv[2], n=len(g)))
R3 = pd.DataFrame(R3); R3.to_csv(out / 'check_3_leave_one_typhoon.csv', index=False)
# (5) normalisers on original stations
low = [s for s in inv.station if inv.set_index('station').loc[s, 'dem_elevation_m'] < 500]
norms = {'mean_WRA': basin, 'median_WRA': wra.median(axis=1).where(wra.notna().sum(axis=1) >= 7),
         'mean_WRA_below500m': wra[low].mean(axis=1).where(wra[low].notna().sum(axis=1) >= len(low) - 1)}
R5 = []
for nn, nv in norms.items():
    rr = ratios_from_daily(nv).join(F, on='station')
    for (bn, rn), g in rr.groupby(['block', 'regime']):
        b, tv, _ = fit(g, ['z', MODEL[rn]]); R5.append(dict(normaliser=nn, block=bn, regime=rn, b=b[2], t=tv[2], n=len(g)))
R5 = pd.DataFrame(R5); R5.to_csv(out / 'check_5_normalisers.csv', index=False)
pd.set_option('display.width', 250)
print(R1.round(3).to_string(index=False))
print(R3.groupby('block').agg(n_typhoons=('b', 'size'), b_min=('b', 'min'), b_max=('b', 'max'), t_min=('t', 'min'), t_max=('t', 'max'), share_positive=('b', lambda x: (x > 0).mean())).round(3).to_string())
print(R5.pivot_table(index=['regime', 'block'], columns='normaliser', values='t').round(2).to_string())
