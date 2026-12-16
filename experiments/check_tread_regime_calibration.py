"""Regime-wise bias correction of TReAD daily rainfall, validated by leave-one-station-out.

Correction: corrected_day = TReAD_day * exp(a_reg + b_reg * z_km), z = station elevation;
a_reg, b_reg fitted by OLS of log(sum obs / sum TReAD) on z over the training stations,
separately per regime (regime-wise) or once for all days (global).
Regimes as in check_regime_orography_v2 (official CWA typhoon warnings + calendar):
  Typhoon, NE_monsoon, Meiyu, Summer_light, Summer_heavy (basin >= 30 mm), Other (April)
Evaluation per held-out station: |log ratio| of corrected/obs totals per regime and overall,
daily RMSE, and reproduction of the gauge elevation gradient.
Usage: python3 check_tread_regime_calibration.py <out_dir>   (run from the 00Call4Paper mount)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_tread_station_validation as T  # noqa: E402
from check_regime_orography_v2 import typhoon_days  # noqa: E402

PERIOD = pd.date_range('2015-01-01', '2023-12-31')
REGS = ['Typhoon', 'NE_monsoon', 'Meiyu', 'Summer_light', 'Summer_heavy', 'Other']


def load():
    T.PERIOD = PERIOD
    from pyproj import Transformer
    tr = Transformer.from_crs(3826, 4326, always_xy=True)
    v2 = HERE / 'runs' / '20261123-exploratory-v2'
    inv = pd.read_csv(v2 / 'source_station_inventory.csv')
    wra = pd.read_csv(v2 / 'rain_analysis_mm.csv', parse_dates=['date']).set_index('date').reindex(PERIOD)
    st = {}
    for _, r in inv.iterrows():
        lon, lat = tr.transform(r.x, r.y)
        st[r.station] = dict(elev=r.dem_elevation_m, lon=lon, lat=lat, obs=wra[r.station], agency='WRA')
    meta = pd.read_csv(T.CODIS / '測站清單_CODiS_流域內及5km.csv')
    for _, m in meta.iterrows():
        f = list((T.CODIS / '逐日_主要要素').glob(f"{m['站號']}_*_逐日_主要要素.csv"))
        if len(f) != 1:
            continue
        s = pd.read_csv(f[0], parse_dates=['date'], index_col='date')['P_mm'].mask(lambda x: x < 0).reindex(PERIOD)
        s = s.where(s.shift(1).notna())
        if s.notna().sum() >= 730:
            st[f"{m['站名']}({m['站號']})"] = dict(elev=m['海拔_m'], lon=m['經度'], lat=m['緯度'], obs=s, agency='CWA')
    pts, tread = T.load_grid(T.OFF / '04_TCCIP_TReAD_日雨量_1980-2024', 'TReAD_日資料_卑南溪_降雨量_')
    for v in st.values():
        v['tread'] = tread[T.nearest(pts, v['lon'], v['lat'])[0]]
    basin = wra[inv.station].mean(axis=1, skipna=False)
    ty1 = typhoon_days(1)
    m = PERIOD.month
    reg = pd.Series('Other', index=PERIOD)
    reg[(m >= 10) | (m <= 3)] = 'NE_monsoon'; reg[(m >= 5) & (m <= 6)] = 'Meiyu'
    reg[(m >= 7) & (m <= 9) & (basin < 30)] = 'Summer_light'; reg[(m >= 7) & (m <= 9) & (basin >= 30)] = 'Summer_heavy'
    reg[PERIOD.isin(typhoon_days())] = 'Typhoon'
    reg[PERIOD.isin(ty1) & ~PERIOD.isin(typhoon_days())] = 'Typhoon_after'  # day after warning end: own class
    return st, reg


def station_logratio(v, mask):
    mm = mask & v['obs'].notna() & v['tread'].notna()
    o, t = v['obs'][mm].sum(), v['tread'][mm].sum()
    return (np.log(o / t) if o > 0 and t > 0 else np.nan), int(mm.sum())


def fit(st, names, mask):
    z, y = [], []
    for n in names:
        lr, d = station_logratio(st[n], mask)
        if np.isfinite(lr) and d >= 20:
            z.append(st[n]['elev'] / 1000); y.append(lr)
    if len(z) < 5:
        return 0.0, 0.0
    b, a = np.polyfit(z, y, 1)
    return a, b


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    st, reg = load()
    regs = REGS + ['Typhoon_after']
    names = list(st)
    rows, daily_rows, coefs = [], [], []
    for held in names + ['__all__']:
        train = [n for n in names if n != held]
        g = fit(st, train, pd.Series(True, index=PERIOD))
        rw = {r: fit(st, train, reg == r) for r in regs}
        if held == '__all__':
            coefs = [dict(regime='global', a=g[0], b_per_km=g[1])] + [dict(regime=r, a=v[0], b_per_km=v[1]) for r, v in rw.items()]
            continue
        v = st[held]; z = v['elev'] / 1000
        f_reg = reg.map({r: np.exp(a + b * z) for r, (a, b) in rw.items()}).astype(float)
        preds = {'raw': v['tread'], 'global': v['tread'] * np.exp(g[0] + g[1] * z), 'regime': v['tread'] * f_reg}
        ok = v['obs'].notna() & v['tread'].notna()
        for name, p in preds.items():
            d = (p[ok] - v['obs'][ok])
            daily_rows.append(dict(station=held, elev=v['elev'], agency=v['agency'], variant=name, days=int(ok.sum()),
                                   daily_rmse=float(np.sqrt((d ** 2).mean())), total_ratio=float(p[ok].sum() / v['obs'][ok].sum()),
                                   heavy_ratio=float(p[ok & (v['obs'] >= 50)].sum() / v['obs'][ok & (v['obs'] >= 50)].sum())
                                   if (ok & (v['obs'] >= 50)).any() else np.nan))
            for r in regs:
                mm = ok & (reg == r)
                if mm.sum() >= 20 and v['obs'][mm].sum() > 0:
                    rows.append(dict(station=held, elev=v['elev'], variant=name, regime=r, days=int(mm.sum()),
                                     ratio=float(p[mm].sum() / v['obs'][mm].sum())))
    d = pd.DataFrame(daily_rows); r = pd.DataFrame(rows)
    d.to_csv(out / 'loso_station_scores.csv', index=False); r.to_csv(out / 'loso_regime_ratios.csv', index=False)
    pd.DataFrame(coefs).to_csv(out / 'coefficients_all_stations.csv', index=False)
    r['abs_log'] = np.log(r.ratio).abs(); d['abs_log_total'] = np.log(d.total_ratio).abs()
    summ = d.groupby('variant').agg(median_abs_log_total=('abs_log_total', 'median'), mean_daily_rmse=('daily_rmse', 'mean'),
                                    median_heavy_ratio=('heavy_ratio', 'median'))
    summ_hi = d[d.elev >= 1500].groupby('variant').agg(high_total_ratio_median=('total_ratio', 'median'), high_daily_rmse=('daily_rmse', 'mean'))
    by_reg = r.pivot_table(index='regime', columns='variant', values='abs_log', aggfunc='median')
    pd.set_option('display.width', 250)
    print(pd.DataFrame(coefs).round(3).to_string(index=False))
    print(summ.join(summ_hi).round(3).to_string())
    print('median |log(corrected/obs)| by regime (LOSO):'); print(by_reg.round(3).to_string())
    print(d[d.elev >= 1200].pivot_table(index=['station', 'elev'], columns='variant', values=['total_ratio', 'daily_rmse']).round(2).to_string())
    summ.join(summ_hi).to_csv(out / 'summary.csv'); by_reg.to_csv(out / 'summary_by_regime.csv')


if __name__ == '__main__':
    main()
