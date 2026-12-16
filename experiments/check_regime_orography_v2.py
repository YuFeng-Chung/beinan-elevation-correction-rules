"""Regime-dependent elevation signal with the official CWA typhoon warning list,
plus regime-dependent TReAD bias at gauges.

Regimes (2015-2023):
  Typhoon      dates from sea-warning start to end (CWA TDB, Taiwan time), inclusive
               sensitivity: Typhoon_plus1 adds the day after warning end
  NE_monsoon   Oct-Mar, non-typhoon
  Meiyu        May-Jun, non-typhoon
  Summer       Jul-Sep, non-typhoon  (split: Summer_heavy basin>=30 mm / Summer_light)
Typhoon subsets: invading (official path category 1-10) vs non-invading ('---').
Station value = sum over regime days / WRA 9-gauge basin mean sum (common days).
TReAD: nearest grid point; ratio TReAD/obs per station and regime.
Usage: python3 check_regime_orography_v2.py <out_dir>   (run from the 00Call4Paper mount)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_tread_station_validation as T  # noqa: E402

PERIOD = pd.date_range('2015-01-01', '2023-12-31')
TY = HERE.parent / '原始資料' / '颱風' / 'CWA_TDB_有發警報颱風列表_2005-2026.csv'


def typhoon_days(extra=0, invading=None):
    t = pd.read_csv(TY, dtype={'official_path_category': str})
    if invading is True:
        t = t[t.official_path_category.notna()]
    elif invading is False:
        t = t[t.official_path_category.isna()]
    days = set()
    for _, r in t.iterrows():
        s = pd.Timestamp(r.sea_start_datetime).normalize(); e = pd.Timestamp(r.sea_end_datetime).normalize() + pd.Timedelta(days=extra)
        days.update(pd.date_range(s, e))
    return pd.DatetimeIndex(sorted(days))


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    T.PERIOD = PERIOD
    from pyproj import Transformer
    tr = Transformer.from_crs(3826, 4326, always_xy=True)
    v2 = HERE / 'runs' / '20261123-exploratory-v2'
    inv = pd.read_csv(v2 / 'source_station_inventory.csv')
    wra = pd.read_csv(v2 / 'rain_analysis_mm.csv', parse_dates=['date']).set_index('date').reindex(PERIOD)
    st = {}
    for _, r in inv.iterrows():
        lon, lat = tr.transform(r.x, r.y); st[r.station] = dict(elev=r.dem_elevation_m, lon=lon, lat=lat, s=wra[r.station])
    meta = pd.read_csv(T.CODIS / '測站清單_CODiS_流域內及5km.csv')
    for _, m in meta.iterrows():
        f = list((T.CODIS / '逐日_主要要素').glob(f"{m['站號']}_*_逐日_主要要素.csv"))
        if len(f) != 1:
            continue
        s = pd.read_csv(f[0], parse_dates=['date'], index_col='date')['P_mm'].mask(lambda x: x < 0).reindex(PERIOD)
        s = s.where(s.shift(1).notna())
        if s.notna().sum() >= 730:
            st[f"{m['站名']}({m['站號']})"] = dict(elev=m['海拔_m'], lon=m['經度'], lat=m['緯度'], s=s)
    pts, tread = T.load_grid(T.OFF / '04_TCCIP_TReAD_日雨量_1980-2024', 'TReAD_日資料_卑南溪_降雨量_')
    for k, v in st.items():
        v['tread'] = tread[T.nearest(pts, v['lon'], v['lat'])[0]]
    basin = wra[inv.station].mean(axis=1, skipna=False)
    ty, ty1 = typhoon_days().intersection(PERIOD), typhoon_days(1).intersection(PERIOD)
    tyi, tyn = typhoon_days(invading=True).intersection(PERIOD), typhoon_days(invading=False).intersection(PERIOD)
    m = PERIOD.month
    base = pd.Series('Other', index=PERIOD)
    base[(m >= 10) | (m <= 3)] = 'NE_monsoon'; base[(m >= 5) & (m <= 6)] = 'Meiyu'; base[(m >= 7) & (m <= 9)] = 'Summer'
    regimes = {}
    for name in ['NE_monsoon', 'Meiyu', 'Summer']:
        regimes[name] = (base == name) & ~PERIOD.isin(ty1)
    regimes['Summer_heavy'] = regimes['Summer'] & (basin >= 30)
    regimes['Summer_light'] = regimes['Summer'] & (basin < 30)
    regimes['Typhoon'] = pd.Series(PERIOD.isin(ty), index=PERIOD)
    regimes['Typhoon_plus1'] = pd.Series(PERIOD.isin(ty1), index=PERIOD)
    regimes['Typhoon_invading'] = pd.Series(PERIOD.isin(tyi), index=PERIOD)
    regimes['Typhoon_noninvading'] = pd.Series(PERIOD.isin(tyn), index=PERIOD)
    regimes['all'] = pd.Series(True, index=PERIOD)
    rows = []
    for k, v in st.items():
        for reg, mask in regimes.items():
            mm = mask & v['s'].notna() & basin.notna()
            if mm.sum() < 20 or basin[mm].sum() <= 0:
                continue
            rows.append(dict(station=k, elev=v['elev'], regime=reg, days=int(mm.sum()),
                             ratio=float(v['s'][mm].sum() / basin[mm].sum()),
                             tread_over_obs=float(v['tread'][mm].sum() / v['s'][mm].sum()) if v['s'][mm].sum() > 0 else np.nan))
    df = pd.DataFrame(rows); df.to_csv(out / 'regime_station_ratios.csv', index=False)
    grad = []
    for reg, g in df.groupby('regime'):
        b = np.polyfit(g.elev / 1000, np.log(g.ratio), 1)[0]
        gt = np.polyfit(g.elev / 1000, np.log(g.ratio * g.tread_over_obs), 1)[0]
        hi = g[g.elev >= 1500]
        grad.append(dict(regime=reg, n_stations=len(g), regime_days=int(regimes[reg].sum()),
                         basin_rain_share=float(basin[regimes[reg]].sum() / basin.sum()),
                         obs_dlog_per_km=b, obs_r=float(np.corrcoef(g.elev, np.log(g.ratio))[0, 1]),
                         tread_dlog_per_km=gt, tread_over_obs_median=float(g.tread_over_obs.median()),
                         tread_over_obs_high1500=float(hi.tread_over_obs.median()) if len(hi) else np.nan))
    gd = pd.DataFrame(grad); gd.to_csv(out / 'regime_elevation_gradient.csv', index=False)
    pd.set_option('display.width', 250)
    print(gd.round(3).to_string(index=False))
    print(df.pivot_table(index=['station', 'elev'], columns='regime', values='ratio').sort_index(level=1).round(2).to_string())
    print(df[df.elev >= 1500].pivot_table(index='station', columns='regime', values='tread_over_obs').round(2).to_string())


if __name__ == '__main__':
    main()
