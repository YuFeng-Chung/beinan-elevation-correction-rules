"""3.7 head-to-head (2026-12-15, claude-chat): TReAD (raw / global / regime-corrected, LOSO as in
check_tread_regime_calibration.py) vs IDW (power 3) from all other stations, excluding co-located gauges (<1 km),
>= 2 valid sources per day, on the same station-days, 32 stations, 2015-2023.
Result (mean of station daily RMSE, mm/day): IDW 7.70; TReAD raw 14.77; global 16.14; regime 15.36.
>=1,500 m (6 stations): IDW 11.88; raw 16.81; global 20.52; regime 18.73. IDW lower at 32/32 stations.
Usage: python3 check_tread_vs_idw.py <out_dir>  (run from the 00Call4Paper mount)"""
import sys, numpy as np, pandas as pd
from pathlib import Path
import check_tread_regime_calibration as C
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
st, reg = C.load(); names = list(st)
lat = np.array([st[n]['lat'] for n in names]); lon = np.array([st[n]['lon'] for n in names]); la, lo = np.radians(lat), np.radians(lon)
D = 6371*2*np.arcsin(np.sqrt(np.sin((la[:,None]-la[None])/2)**2 + np.cos(la[:,None])*np.cos(la[None])*np.sin((lo[:,None]-lo[None])/2)**2))
OBS = pd.DataFrame({n: st[n]['obs'] for n in names}); rows = []
for k, held in enumerate(names):
    train = [n for n in names if n != held]
    g = C.fit(st, train, pd.Series(True, index=C.PERIOD)); rw = {r: C.fit(st, train, reg == r) for r in C.REGS + ['Typhoon_after']}
    v = st[held]; z = v['elev'] / 1000
    f_reg = reg.map({r: np.exp(a + b * z) for r, (a, b) in rw.items()}).astype(float)
    preds = {'TReAD_raw': v['tread'], 'TReAD_global': v['tread'] * np.exp(g[0] + g[1] * z), 'TReAD_regime': v['tread'] * f_reg}
    src = [j for j in range(len(names)) if j != k and D[k, j] >= 1.0]
    S = OBS.iloc[:, src].to_numpy(); w = 1 / D[k, src] ** 3; Wm = np.where(np.isfinite(S), w, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        preds['IDW'] = pd.Series(np.where(np.isfinite(S).sum(1) >= 2, (np.nan_to_num(S) * Wm).sum(1) / Wm.sum(1), np.nan), index=C.PERIOD)
    o = v['obs']; ok = o.notna() & v['tread'].notna() & preds['IDW'].notna()
    for nm, p in preds.items():
        d = p[ok] - o[ok]; rows.append(dict(station=held, elev=v['elev'], variant=nm, days=int(ok.sum()), daily_rmse=float(np.sqrt((d ** 2).mean()))))
R = pd.DataFrame(rows); R.to_csv(out / 'tread_vs_idw_station_daily_rmse.csv', index=False)
print(R.groupby('variant').daily_rmse.mean().round(2)); print(R[R.elev >= 1500].groupby('variant').daily_rmse.mean().round(2))
