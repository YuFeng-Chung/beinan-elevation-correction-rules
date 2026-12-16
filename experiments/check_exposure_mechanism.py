"""Step 1: (a) more candidate terrain parameters, nested CV per regime;
(b) mechanism of the typhoon east-terrain effect using daily wind direction.

New station features (100 m DEM, sea = z <= 0):
  TPI1, TPI5     topographic position: z minus mean z within 1 km / 5 km radius (ridge > 0, valley < 0)
  relief5        max - min z within 5 km
  dcoast_km      distance to nearest sea pixel
plus existing z, slope5, east5, north5, Sx_<8 dirs> (runs/20261208-exposure-parameters-v1).
(a) Nested grouped leave-one-location-out CV, candidate models = z + one parameter.
(b) Typhoon (and summer heavy) days split by daily prevailing wind at 向陽 C0S750 (sensitivity: 臺東 467660)
    into four sectors (wind FROM N/E/S/W, 90 deg each). For each sector: log station ratio ~ z + Sx_from + Sx_to,
    Sx_from = upwind terrain angle (shelter), Sx_to = terrain angle downwind (windward slope ahead).
Usage: python3 check_exposure_mechanism.py <out_dir>  (run from the 00Call4Paper mount)
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt, uniform_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_tread_station_validation as T  # noqa: E402
from check_regime_orography_v2 import typhoon_days  # noqa: E402

RES = 100.0
PERIOD = pd.date_range('2015-01-01', '2023-12-31')
DIRS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
SECT = {'N': 0, 'E': 90, 'S': 180, 'W': 270}
OPP = {'N': 'S', 'E': 'W', 'S': 'N', 'W': 'E'}


def disk_mean(a, rad_cells):
    yy, xx = np.mgrid[-rad_cells:rad_cells + 1, -rad_cells:rad_cells + 1]
    k = (xx ** 2 + yy ** 2 <= rad_cells ** 2).astype(float)
    from scipy.signal import fftconvolve
    return fftconvolve(a, k / k.sum(), mode='same')


def extra_features(F):
    pad = 25000
    x0, x1, y0, y1 = F.x.min() - pad, F.x.max() + pad, F.y.min() - pad, F.y.max() + pad
    dem = glob.glob(str(HERE.parent / '原始資料' / '不分幅*' / '*.tif'))[0]
    with rasterio.open(dem) as ds:
        win = from_bounds(x0, y0, x1, y1, ds.transform)
        h, w = int(round(win.height * ds.res[1] / RES)), int(round(win.width * ds.res[0] / RES))
        z = ds.read(1, window=win, out_shape=(h, w), resampling=Resampling.average, masked=True).astype(float).filled(np.nan)
        t = ds.window_transform(win); left, top = t.c, t.f
    z = np.where((z < -100) | ~np.isfinite(z), 0.0, z)
    sea = z <= 0
    dco = distance_transform_edt(~sea) * RES / 1000
    m1, m5 = disk_mean(z, 10), disk_mean(z, 50)
    from scipy.ndimage import maximum_filter, minimum_filter
    rel5 = maximum_filter(z, size=101) - minimum_filter(z, size=101)
    out = []
    for name, s in F.iterrows():
        r, c = int((top - s.y) / RES), int((s.x - left) / RES)
        out.append(dict(station=name, TPI1=z[r, c] - m1[r, c], TPI5=z[r, c] - m5[r, c], relief5=rel5[r, c], dcoast_km=dco[r, c]))
    return F.join(pd.DataFrame(out).set_index('station'))


def wind_sector(code):
    f = T.CODIS / '逐日_全要素_原始值_34站.zip'
    import zipfile
    with zipfile.ZipFile(f) as zf:
        name = [n for n in zf.namelist() if n.startswith(code)][0]
        d = pd.read_csv(zf.open(name), low_memory=False)
    dt = pd.to_datetime(d.iloc[:, 0], errors='coerce')
    v = pd.to_numeric(d['WindDirection.Prevailing'], errors='coerce')
    v = pd.Series(v.where((v >= 0) & (v <= 360)).to_numpy(), index=dt).reindex(PERIOD)
    return v.map(lambda a: np.nan if pd.isna(a) else ['N', 'E', 'S', 'W'][int(((a + 45) % 360) // 90)])


def design(g, cols):
    X = np.c_[np.ones(len(g)), g[cols].to_numpy(float)]
    if 'z' in cols:
        X[:, 1 + cols.index('z')] /= 1000
    return X


def cv_pred(g, y, cols, locs):
    X = design(g, cols); p = np.full(len(g), np.nan)
    for l in np.unique(locs):
        te = locs == l
        p[te] = X[te] @ np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]
    return p


def fit_t(g, y, cols):
    X = design(g, cols); b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ b
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (r @ r) / max(len(y) - X.shape[1], 1))
    return b, b / se


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    F = pd.read_csv(HERE / 'runs/20261208-exposure-parameters-v1/station_terrain_features.csv').set_index('station')
    F = extra_features(F); F.to_csv(out / 'station_terrain_features_v2.csv')
    rr = pd.read_csv(HERE / 'runs/20261208-regime-orography-v2/regime_station_ratios.csv')
    cand = ['slope5', 'east5', 'north5', 'TPI1', 'TPI5', 'relief5', 'dcoast_km'] + [f'Sx_{d}' for d in DIRS]
    models = {'M0_z': ['z']}; models.update({f'z+{c}': ['z', c] for c in cand})
    rows, picks = [], []
    for reg in ['NE_monsoon', 'Meiyu', 'Summer_light', 'Summer_heavy', 'Typhoon', 'Typhoon_invading', 'Typhoon_noninvading', 'all']:
        g = rr[rr.regime == reg].set_index('station').join(F); y = np.log(g.ratio.to_numpy()); locs = g['loc'].to_numpy()
        single = {m: float(np.sqrt(np.mean((cv_pred(g, y, c, locs) - y) ** 2))) for m, c in models.items()}
        p_sel = np.full(len(g), np.nan)
        for l in np.unique(locs):
            te = locs == l
            sc = {m: np.sqrt(np.mean((cv_pred(g[~te], y[~te], c, locs[~te]) - y[~te]) ** 2)) for m, c in models.items()}
            best = min(sc, key=sc.get); picks.append(dict(regime=reg, held=l, pick=best))
            X = design(g, models[best]); p_sel[te] = X[te] @ np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]
        pk = pd.DataFrame(picks).query('regime==@reg').pick.value_counts()
        top = pk.index[0]; b, t = fit_t(g, y, models[top])
        rows.append(dict(regime=reg, n=len(g), M0_cv=single['M0_z'], nested_cv=float(np.sqrt(np.mean((p_sel - y) ** 2))),
                         top_pick=top, top_share=pk.iloc[0] / pk.sum(), coef=dict(zip(['const'] + models[top], np.round(b, 3))),
                         t=dict(zip(['const'] + models[top], np.round(t, 2))),
                         **{f'cv_{m}': v for m, v in single.items()}))
    R = pd.DataFrame(rows); R['gain_pct'] = 100 * (1 - R.nested_cv / R.M0_cv)
    R.to_csv(out / 'nested_cv_v2.csv', index=False); pd.DataFrame(picks).to_csv(out / 'nested_cv_v2_picks.csv', index=False)

    # (b) wind-sector mechanism
    v2 = HERE / 'runs/20261208-regime-orography-v2'
    sub = rr.station.unique()
    inv = pd.read_csv(HERE / 'runs/20261123-exploratory-v2/source_station_inventory.csv')
    wra = pd.read_csv(HERE / 'runs/20261123-exploratory-v2/rain_analysis_mm.csv', parse_dates=['date']).set_index('date').reindex(PERIOD)
    basin = wra[inv.station].mean(axis=1, skipna=False)
    series = {n: wra[n] for n in inv.station}
    meta = pd.read_csv(T.CODIS / '測站清單_CODiS_流域內及5km.csv')
    for _, m in meta.iterrows():
        k = f"{m['站名']}({m['站號']})"
        if k not in sub:
            continue
        f = list((T.CODIS / '逐日_主要要素').glob(f"{m['站號']}_*_逐日_主要要素.csv"))
        s = pd.read_csv(f[0], parse_dates=['date'], index_col='date')['P_mm'].mask(lambda x: x < 0).reindex(PERIOD)
        series[k] = s.where(s.shift(1).notna())
    ty = pd.Series(PERIOD.isin(typhoon_days()), index=PERIOD)
    m_ = PERIOD.month
    sh = pd.Series(((m_ >= 7) & (m_ <= 9)) & ~PERIOD.isin(typhoon_days(1)), index=PERIOD) & (basin >= 30)
    mech = []
    for wcode, wname in [('C0S750', 'wind_向陽'), ('467660', 'wind_臺東')]:
        sect = wind_sector(wcode)
        for regname, regmask in [('Typhoon', ty), ('Summer_heavy', sh)]:
            for sname in SECT:
                mask = regmask & (sect == sname) & basin.notna()
                if mask.sum() < 5:
                    mech.append(dict(wind=wname, regime=regname, sector=sname, days=int(mask.sum()))); continue
                ratios = {}
                for k, s in series.items():
                    mm = mask & s.notna()
                    if mm.sum() >= 0.6 * mask.sum() and basin[mm].sum() > 0 and k in F.index:
                        ratios[k] = s[mm].sum() / basin[mm].sum()
                g = pd.DataFrame({'ratio': ratios}).join(F)
                g['Sx_from'] = g[f'Sx_{sname}']; g['Sx_to'] = g[f'Sx_{OPP[sname]}']
                y = np.log(g.ratio.to_numpy())
                b, t = fit_t(g, y, ['z', 'Sx_from', 'Sx_to'])
                b2, t2 = fit_t(g, y, ['z', 'Sx_E'])
                mech.append(dict(wind=wname, regime=regname, sector=sname, days=int(mask.sum()), stations=len(g),
                                 basin_mm=float(basin[mask].sum()), b_z=b[1], t_z=t[1], b_Sx_from=b[2], t_Sx_from=t[2],
                                 b_Sx_to=b[3], t_Sx_to=t[3], b_Sx_E_only=b2[2], t_Sx_E_only=t2[2],
                                 hongshi=float(g.ratio.get('紅石(C0S760)', np.nan)), motian=float(g.ratio.get('摩天(C1S670)', np.nan)),
                                 xiangyang=float(g.ratio.get('向陽(2)', np.nan))))
    M = pd.DataFrame(mech); M.to_csv(out / 'wind_sector_mechanism.csv', index=False)
    pd.set_option('display.width', 260)
    print(F[['z', 'TPI1', 'TPI5', 'relief5', 'dcoast_km']].round(1).sort_values('z').to_string())
    print(R[['regime', 'n', 'M0_cv', 'nested_cv', 'gain_pct', 'top_pick', 'top_share', 'coef', 't']].round(3).to_string(index=False))
    print(M.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
