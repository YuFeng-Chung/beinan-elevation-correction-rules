"""Is the typhoon deficit at exposed ridge-top gauges a wind-induced undercatch signature?
Daily log ratio of a gauge to a reference (WRA basin mean, or a co-located gauge) vs the
gauge's own daily mean wind speed (CODiS), on rain days (reference >= 10 mm), typhoon vs other days.
Usage: python3 check_wind_undercatch.py <out_dir>"""
import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import check_tread_station_validation as T
from check_regime_orography_v2 import typhoon_days
PERIOD = pd.date_range('2015-01-01', '2023-12-31')
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
def full(code, col='WindSpeed.Mean'):
    with zipfile.ZipFile(T.CODIS / '逐日_全要素_原始值_34站.zip') as zf:
        n = [x for x in zf.namelist() if x.startswith(code)][0]
        d = pd.read_csv(zf.open(n), low_memory=False)
    d.index = pd.to_datetime(d.iloc[:, 0], errors='coerce')
    ws = pd.to_numeric(d[col], errors='coerce').where(lambda x: (x >= 0) & (x < 80))
    return ws.reindex(PERIOD)
def rain(code):
    f = list((T.CODIS / '逐日_主要要素').glob(f'{code}_*_逐日_主要要素.csv'))[0]
    s = pd.read_csv(f, parse_dates=['date'], index_col='date')['P_mm'].mask(lambda x: x < 0).reindex(PERIOD)
    return s.where(s.shift(1).notna())
wra = pd.read_csv(HERE / 'runs/20261123-exploratory-v2/rain_analysis_mm.csv', parse_dates=['date']).set_index('date').reindex(PERIOD)
inv = pd.read_csv(HERE / 'runs/20261123-exploratory-v2/source_station_inventory.csv')
basin = wra[inv.station].mean(axis=1, skipna=False)
ty = pd.Series(PERIOD.isin(typhoon_days()), index=PERIOD)
rows = []
COL = sys.argv[2] if len(sys.argv) > 2 else 'WindSpeed.Mean'
cases = [('紅石 vs 流域平均', rain('C0S760'), basin, full('C0S760', COL)),
         ('紅石 vs 新武(3) 7 km', rain('C0S760'), wra['新武(3)'], full('C0S760', COL)),
         ('向陽 C0S750 vs 鄰站 向陽(2) 0.2 km', rain('C0S750'), wra['向陽(2)'], full('C0S750', COL)),
         ('鹿野 vs 流域平均', rain('C0S710'), basin, full('C0S710', COL)),
         ('臺東 vs 台東(7) 0.4 km', rain('467660'), wra['台東(7)'], full('467660', COL))]
for name, g, ref, ws in cases:
    ok = g.notna() & ref.notna() & ws.notna() & (ref >= 10) & (g > 0)
    for lab, m in [('typhoon', ok & ty), ('non_typhoon', ok & ~ty), ('all', ok)]:
        if m.sum() < 8: continue
        y = np.log(g[m] / ref[m]); x = ws[m]
        b = np.polyfit(x, y, 1)[0]; r = np.corrcoef(x, y)[0, 1]
        hi = m & (ws >= ws[ok].quantile(0.8)); lo = m & (ws <= ws[ok].quantile(0.5))
        rows.append(dict(case=name, days=lab, n=int(m.sum()), ws_median=float(x.median()), slope_dlog_per_ms=b, r=r,
                         ratio_low_wind=float(g[lo].sum() / ref[lo].sum()) if lo.any() else np.nan,
                         ratio_high_wind=float(g[hi].sum() / ref[hi].sum()) if hi.any() else np.nan))
R = pd.DataFrame(rows); R.to_csv(out / f'wind_undercatch_{COL}.csv', index=False)
pd.set_option('display.width', 250); print(R.round(3).to_string(index=False))
