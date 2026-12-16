"""Step 2: regime-wise TReAD correction with elevation + the regime's terrain factor
(selected in runs/20261208-exposure-mechanism-v1, nested CV), vs elevation-only regime correction.
log(obs/TReAD) = a + b*z_km [+ c*factor], per regime, leave-one-location-out.
Factors: NE_monsoon dcoast_km; Meiyu, Summer_light, Summer_heavy slope5; Typhoon Sx_E; others z only.
Usage: python3 check_tread_regime_calibration_terrain.py <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import check_tread_regime_calibration as C
PERIOD = C.PERIOD
FACT = {'NE_monsoon': 'dcoast_km', 'Meiyu': 'slope5', 'Summer_light': 'slope5', 'Summer_heavy': 'slope5', 'Typhoon': 'Sx_E'}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
st, reg = C.load()
F = pd.read_csv(HERE / 'runs/20261208-exposure-mechanism-v1/station_terrain_features_v2.csv').set_index('station')
names = [n for n in st if n in F.index]
regs = sorted(reg.unique())
def fit(train, r, use_factor):
    X, y = [], []
    for n in train:
        lr, d = C.station_logratio(st[n], reg == r)
        if np.isfinite(lr) and d >= 20:
            row = [1.0, st[n]['elev'] / 1000] + ([F.loc[n, FACT[r]]] if use_factor else [])
            X.append(row); y.append(lr)
    X, y = np.array(X), np.array(y)
    return np.linalg.lstsq(X, y, rcond=None)[0] if len(y) >= 6 else np.zeros(2 + int(use_factor))
rows, rrows = [], []
for held in names:
    lh = F.loc[held, 'loc']; train = [n for n in names if F.loc[n, 'loc'] != lh]
    v = st[held]; ok = v['obs'].notna() & v['tread'].notna()
    preds = {'raw': v['tread']}
    for var, use in [('regime_z', False), ('regime_z_terrain', True)]:
        fac = pd.Series(1.0, index=PERIOD)
        for r in regs:
            u = use and r in FACT
            b = fit(train, r, u)
            x = np.r_[1.0, v['elev'] / 1000, ([F.loc[held, FACT[r]]] if u else [])]
            fac[reg == r] = np.exp(x @ b)
        preds[var] = v['tread'] * fac
    for var, p in preds.items():
        d = p[ok] - v['obs'][ok]
        rows.append(dict(station=held, elev=v['elev'], variant=var, daily_rmse=float(np.sqrt((d ** 2).mean())),
                         total_ratio=float(p[ok].sum() / v['obs'][ok].sum())))
        for r in regs:
            mm = ok & (reg == r)
            if mm.sum() >= 20 and v['obs'][mm].sum() > 0:
                rrows.append(dict(station=held, elev=v['elev'], variant=var, regime=r, ratio=float(p[mm].sum() / v['obs'][mm].sum())))
D, Rg = pd.DataFrame(rows), pd.DataFrame(rrows)
D['abs_log'] = np.log(D.total_ratio).abs(); Rg['abs_log'] = np.log(Rg.ratio).abs()
D.to_csv(out / 'loso_station_scores.csv', index=False); Rg.to_csv(out / 'loso_regime_ratios.csv', index=False)
pd.set_option('display.width', 250)
print(D.groupby('variant').agg(median_abs_log_total=('abs_log', 'median'), mean_abs_log_total=('abs_log', 'mean'), daily_rmse=('daily_rmse', 'mean')).round(3).to_string())
print(Rg.pivot_table(index='regime', columns='variant', values='abs_log', aggfunc='median').round(3).to_string())
print(D[D.elev >= 1200].pivot_table(index=['station', 'elev'], columns='variant', values='total_ratio').round(2).to_string())
print(Rg[(Rg.elev >= 1200)].pivot_table(index=['station', 'regime'], columns='variant', values='ratio').round(2).to_string())
