"""Which terrain parameters beyond elevation explain regime-specific gauge rainfall?

Station terrain features from the 20 m DEM (aggregated to 100 m):
  z            station DEM elevation (100 m)
  slope5, east5, north5   slope / aspect eastness / northness of the 5 km-smoothed surface
  Sx_<dir>     Winstral upwind shelter index: max over 0.2-20 km upwind along wind-from
               direction <dir> of atan((z_up - z0)/distance) in degrees (+ sheltered, - exposed)
Response: log(station regime ratio) from runs/20261208-regime-orography-v2 (relative to WRA basin mean).
Models per regime, grouped leave-one-location-out CV (co-located stations held out together):
  M0 z ; Masp z+east5+north5 ; Mslope z+slope5 ; Msx_<dir> z+Sx_<dir> (8 directions)
Usage: python3 check_exposure_parameters.py <out_dir>  (run from the 00Call4Paper mount)
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_tread_station_validation as T  # noqa: E402

RES = 100.0
DIRS = {'N': 0, 'NE': 45, 'E': 90, 'SE': 135, 'S': 180, 'SW': 225, 'W': 270, 'NW': 315}
REGS = ['NE_monsoon', 'Meiyu', 'Summer_light', 'Summer_heavy', 'Typhoon', 'Typhoon_invading', 'Typhoon_noninvading', 'all']


def stations():
    tr = Transformer.from_crs(4326, 3826, always_xy=True)
    inv = pd.read_csv(HERE / 'runs/20261123-exploratory-v2/source_station_inventory.csv')
    rows = [dict(station=r.station, x=r.x, y=r.y) for _, r in inv.iterrows()]
    meta = pd.read_csv(T.CODIS / '測站清單_CODiS_流域內及5km.csv')
    for _, m in meta.iterrows():
        x, y = tr.transform(m['經度'], m['緯度'])
        rows.append(dict(station=f"{m['站名']}({m['站號']})", x=x, y=y))
    return pd.DataFrame(rows).drop_duplicates('station').set_index('station')


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    rr = pd.read_csv(HERE / 'runs/20261208-regime-orography-v2/regime_station_ratios.csv')
    st = stations().loc[rr.station.unique()]
    pad = 25000
    x0, x1, y0, y1 = st.x.min() - pad, st.x.max() + pad, st.y.min() - pad, st.y.max() + pad
    dem_path = glob.glob(str(HERE.parent / '原始資料' / '不分幅*' / '*.tif'))[0]
    with rasterio.open(dem_path) as ds:
        win = from_bounds(x0, y0, x1, y1, ds.transform)
        h, w = int(round(win.height * ds.res[1] / RES)), int(round(win.width * ds.res[0] / RES))
        z = ds.read(1, window=win, out_shape=(h, w), resampling=Resampling.average, masked=True).astype(float).filled(np.nan)
        left, top = ds.window_transform(win).c, ds.window_transform(win).f
    z = np.where(z < -100, np.nan, z)
    zf = np.where(np.isfinite(z), z, 0.0)  # sea / nodata -> 0 m
    k = int(5000 / RES)
    zs = uniform_filter(zf, size=k, mode='nearest')
    gy, gx = np.gradient(zs, RES)  # rows increase southward
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.arctan2(-gx, gy)  # downslope direction measured from north, clockwise (0=N, pi/2=E)
    east, north = np.sin(aspect), np.cos(aspect)

    def rc(x, y):
        return int((top - y) / RES), int((x - left) / RES)

    rows = []
    for name, s in st.iterrows():
        r, c = rc(s.x, s.y)
        z0 = zf[r, c]
        feat = dict(station=name, x=s.x, y=s.y, z=z0, slope5=slope[r, c], east5=east[r, c], north5=north[r, c])
        dist = np.arange(200, 20001, RES)
        for dn, deg in DIRS.items():
            th = np.radians(deg)
            xs, ys = s.x + dist * np.sin(th), s.y + dist * np.cos(th)
            rr_, cc_ = ((top - ys) / RES).astype(int), ((xs - left) / RES).astype(int)
            ok = (rr_ >= 0) & (rr_ < zf.shape[0]) & (cc_ >= 0) & (cc_ < zf.shape[1])
            ang = np.degrees(np.arctan((zf[rr_[ok], cc_[ok]] - z0) / dist[ok]))
            feat[f'Sx_{dn}'] = float(ang.max())
        rows.append(feat)
    F = pd.DataFrame(rows).set_index('station')
    F['loc'] = (F.x / 1000).round().astype(int).astype(str) + '_' + (F.y / 1000).round().astype(int).astype(str)
    F.to_csv(out / 'station_terrain_features.csv')

    models = {'M0_z': ['z'], 'Masp': ['z', 'east5', 'north5'], 'Mslope': ['z', 'slope5']}
    models.update({f'Msx_{d}': ['z', f'Sx_{d}'] for d in DIRS})
    res, coefs = [], []
    for reg in REGS:
        g = rr[rr.regime == reg].set_index('station').join(F)
        y = np.log(g.ratio.to_numpy())
        for mname, cols in models.items():
            X = np.c_[np.ones(len(g)), g[cols].to_numpy(float)]
            X[:, 1] /= 1000  # z in km
            pred = np.full(len(g), np.nan)
            for loc in g['loc'].unique():
                te = (g['loc'] == loc).to_numpy()
                b = np.linalg.lstsq(X[~te], y[~te], rcond=None)[0]
                pred[te] = X[te] @ b
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            resid = y - X @ b
            se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (resid @ resid) / max(len(y) - X.shape[1], 1))
            res.append(dict(regime=reg, model=mname, n=len(g), cv_rmse=float(np.sqrt(np.mean((pred - y) ** 2))),
                            r2_in=float(1 - resid @ resid / ((y - y.mean()) @ (y - y.mean())))))
            coefs.append(dict(regime=reg, model=mname, **{f'b_{c}': v for c, v in zip(['const'] + cols, b)},
                              **{f't_{c}': v / s for c, v, s in zip(['const'] + cols, b, se)}))
    R = pd.DataFrame(res); C = pd.DataFrame(coefs)
    R.to_csv(out / 'cv_scores.csv', index=False); C.to_csv(out / 'coefficients.csv', index=False)
    piv = R.pivot_table(index='regime', columns='model', values='cv_rmse')
    best = piv.drop(columns='M0_z').idxmin(axis=1)
    summ = pd.DataFrame({'M0_cv': piv['M0_z'], 'best_model': best, 'best_cv': piv.min(axis=1),
                         'gain_pct': 100 * (1 - piv.min(axis=1) / piv['M0_z'])})
    summ.to_csv(out / 'summary.csv')
    pd.set_option('display.width', 250)
    print(F.drop(columns=['x', 'y', 'loc']).round(1).sort_values('z').to_string())
    print(piv.round(3).to_string()); print(summ.round(3).to_string())
    for reg, mname in best.items():
        c = C[(C.regime == reg) & (C.model == mname)].dropna(axis=1).round(3)
        print(reg, c.to_dict('records'))


if __name__ == '__main__':
    main()
