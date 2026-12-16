"""Feasibility check: how well do TReAD (2 km) and the TCCIP 5 km observation grid
reproduce gauge rainfall in the Beinan basin, especially the elevation signal?

Read-only use of ../1-1測站不足_第一篇/RawData (no writes there).
Stations: 9 WRA source gauges (QC'd v2 series) + CWA CODiS stations with >= 2 years of data.
Grid value = nearest grid point (great-circle) to the station.
Usage: python3 check_tread_station_validation.py <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RGNS = ROOT.parent / '1-1測站不足_第一篇' / 'RawData'
OFF = RGNS / 'RawData(claude整理)' / '官方數據'
CODIS = RGNS / '外部資料_氣象署CODiS_20261121'
PERIOD = pd.date_range('2015-01-01', '2023-12-31')


def load_grid(folder, prefix):
    frames, pts = [], None
    for y in PERIOD.year.unique():
        t = pd.read_csv(folder / f'{prefix}{y}.csv'); t.columns = t.columns.str.strip()
        t = t[[c for c in t.columns if c in ('LON', 'LAT') or c.isdigit()]]
        if pts is None:
            pts = t[['LON', 'LAT']].to_numpy(float)
        v = t.iloc[:, 2:].to_numpy(float).T
        frames.append(pd.DataFrame(np.where(v < 0, np.nan, v), index=pd.to_datetime(t.columns[2:], format='%Y%m%d')))
    return pts, pd.concat(frames).reindex(PERIOD)


def nearest(pts, lon, lat):
    la1, la2 = np.radians(lat), np.radians(pts[:, 1])
    d = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(np.radians(pts[:, 0] - lon) / 2) ** 2
    i = int(np.argmin(d)); return i, float(6371 * 2 * np.arcsin(np.sqrt(d[i])))


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    tr = Transformer.from_crs(3826, 4326, always_xy=True)
    v2 = HERE / 'runs' / '20261123-exploratory-v2'
    inv = pd.read_csv(v2 / 'source_station_inventory.csv')
    rain = pd.read_csv(v2 / 'rain_analysis_mm.csv', parse_dates=['date']).set_index('date')
    stations = []
    for _, r in inv.iterrows():
        lon, lat = tr.transform(r.x, r.y)
        stations.append(dict(name=r.station, agency='WRA', elev=r.dem_elevation_m, lon=lon, lat=lat, series=rain[r.station].reindex(PERIOD)))
    meta = pd.read_csv(CODIS / '測站清單_CODiS_流域內及5km.csv')
    for _, m in meta.iterrows():
        f = list((CODIS / '逐日_主要要素').glob(f"{m['站號']}_*_逐日_主要要素.csv"))
        if len(f) != 1:
            continue
        s = pd.read_csv(f[0], parse_dates=['date'], index_col='date')['P_mm']
        s = s.mask(s < 0).reindex(PERIOD)
        s = s.where(s.shift(1).notna())
        if s.notna().sum() < 730:
            continue
        stations.append(dict(name=f"{m['站名']}({m['站號']})", agency='CWA', elev=m['海拔_m'], lon=m['經度'], lat=m['緯度'], series=s))
    grids = {'TReAD': load_grid(OFF / '04_TCCIP_TReAD_日雨量_1980-2024', 'TReAD_日資料_卑南溪_降雨量_'),
             'TCCIP_obs5km': load_grid(OFF / '05_TCCIP_觀測網格_日雨量_1960-2024', '觀測_日資料_卑南溪_降雨量_')}
    rows = []
    for st in stations:
        o = st['series']
        row = dict(station=st['name'], agency=st['agency'], elev=st['elev'], days=int(o.notna().sum()),
                   obs_mm_yr=float(o.mean() * 365.25))
        for g, (pts, tab) in grids.items():
            i, km = nearest(pts, st['lon'], st['lat'])
            p = tab[i]; m = o.notna() & p.notna()
            row.update({f'{g}_km': km, f'{g}_ratio': float(p[m].sum() / o[m].sum()),
                        f'{g}_r_daily': float(np.corrcoef(o[m], p[m])[0, 1]),
                        f'{g}_heavy_ratio': float(p[m & (o >= 50)].sum() / o[m & (o >= 50)].sum()) if (m & (o >= 50)).any() else np.nan})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values('elev'); df.to_csv(out / 'grid_station_validation.csv', index=False)
    # elevation signal: slope of log(annual rain) vs elevation, gauges vs grids at the same stations
    sig = {}
    for col in ['obs_mm_yr'] + [f'{g}_ratio' for g in grids]:
        y = df.obs_mm_yr if col == 'obs_mm_yr' else df.obs_mm_yr * df[col]
        sig[col.replace('_ratio', '_mm_yr')] = float(np.polyfit(df.elev / 1000, np.log(y), 1)[0])
    pd.Series(sig, name='dlog_rain_per_km').to_csv(out / 'elevation_signal.csv')
    pd.set_option('display.width', 250)
    print(df.round(2).to_string(index=False)); print(pd.Series(sig).round(3))


if __name__ == '__main__':
    main()
