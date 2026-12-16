"""Exploratory feasibility: does the terrain (elevation) signal in gauge rainfall change with
weather regime, and do the three high-mountain targets swap ranks across regimes?

Regimes (provisional, calendar/intensity proxies -- to be replaced by an official typhoon list):
  NE_monsoon  Oct-Mar
  Meiyu       May-Jun
  Summer_conv Jul-Sep days with WRA basin mean < 30 mm
  Tropical    Jul-Oct days with WRA basin mean >= 30 mm (typhoon proxy)
Common period 2015-2023. Station value = mean daily rain / WRA 9-gauge mean on the same days.
Usage: python3 check_regime_orography.py <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RGNS = HERE.parent.parent / '1-1測站不足_第一篇' / 'RawData'
CODIS = RGNS / '外部資料_氣象署CODiS_20261121'
PERIOD = pd.date_range('2015-01-01', '2023-12-31')


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    v2 = HERE / 'runs' / '20261123-exploratory-v2'
    inv = pd.read_csv(v2 / 'source_station_inventory.csv').set_index('station')
    wra = pd.read_csv(v2 / 'rain_analysis_mm.csv', parse_dates=['date']).set_index('date').reindex(PERIOD)[inv.index]
    series, elev = {n: wra[n] for n in inv.index}, inv.dem_elevation_m.to_dict()
    meta = pd.read_csv(CODIS / '測站清單_CODiS_流域內及5km.csv')
    for _, m in meta.iterrows():
        f = list((CODIS / '逐日_主要要素').glob(f"{m['站號']}_*_逐日_主要要素.csv"))
        if len(f) != 1:
            continue
        s = pd.read_csv(f[0], parse_dates=['date'], index_col='date')['P_mm']
        s = s.mask(s < 0).reindex(PERIOD); s = s.where(s.shift(1).notna())
        if s.notna().sum() < 730:
            continue
        k = f"{m['站名']}({m['站號']})"; series[k] = s; elev[k] = m['海拔_m']
    basin = wra.mean(axis=1, skipna=False)
    mon = PERIOD.month
    regime = pd.Series('other', index=PERIOD)
    regime[(mon >= 10) | (mon <= 3)] = 'NE_monsoon'
    regime[(mon >= 5) & (mon <= 6)] = 'Meiyu'
    regime[(mon >= 7) & (mon <= 9) & (basin < 30)] = 'Summer_conv'
    regime[(mon >= 7) & (mon <= 10) & (basin >= 30)] = 'Tropical'
    rows = []
    for k, s in series.items():
        for reg in ['NE_monsoon', 'Meiyu', 'Summer_conv', 'Tropical', 'all']:
            m = s.notna() & basin.notna() & ((regime == reg) if reg != 'all' else True)
            if m.sum() < 60 or basin[m].sum() <= 0:
                continue
            rows.append(dict(station=k, elev=elev[k], regime=reg, days=int(m.sum()),
                             ratio=float(s[m].sum() / basin[m].sum()), mm_per_day=float(s[m].mean())))
    df = pd.DataFrame(rows); df.to_csv(out / 'regime_station_ratios.csv', index=False)
    tab = df.pivot_table(index=['station', 'elev'], columns='regime', values='ratio').sort_index(level=1)
    grad = {}
    for reg, g in df.groupby('regime'):
        grad[reg] = dict(dlog_per_km=float(np.polyfit(g.elev / 1000, np.log(g.ratio), 1)[0]),
                         r_elev=float(np.corrcoef(g.elev, np.log(g.ratio))[0, 1]), n=len(g),
                         basin_mm_share=float(basin[(regime == reg) if reg != 'all' else basin.notna()].sum() / basin.sum()))
    pd.DataFrame(grad).T.to_csv(out / 'regime_elevation_gradient.csv')
    pd.set_option('display.width', 250)
    print(tab.round(2).to_string()); print(pd.DataFrame(grad).T.round(3).to_string())
    print(regime.value_counts())


if __name__ == '__main__':
    main()
