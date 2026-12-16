"""Terrain features for the 35 expanded CODiS stations, with the exact definitions of
check_exposure_parameters.py (+ extras of check_exposure_mechanism.py), computed on one DEM window
covering old and new stations; old-station features are recomputed and compared as a consistency check.
Usage: python3 check_expanded_features.py <out_dir>"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter, distance_transform_edt, maximum_filter, minimum_filter
from scipy.signal import fftconvolve
from pyproj import Transformer
HERE = Path(__file__).resolve().parent
RES = 100.0; DIRS = {'N': 0, 'NE': 45, 'E': 90, 'SE': 135, 'S': 180, 'SW': 225, 'W': 270, 'NW': 315}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
old = pd.read_csv(HERE / 'runs/20261208-exposure-mechanism-v1/station_terrain_features_v2.csv').set_index('station')
new = pd.read_csv(HERE.parent / '原始資料/氣象署_擴充測站/測站清單_東側擴充35站.csv')
tr = Transformer.from_crs(4326, 3826, always_xy=True)
new['x'], new['y'] = tr.transform(new['經度'].values, new['緯度'].values)
new['station'] = new['站名'] + '(' + new['站號'] + ')'
allst = pd.concat([old[['x', 'y']], new.set_index('station')[['x', 'y']]])
def features(pts, pad=25000):
    x0, x1, y0, y1 = pts.x.min() - pad, pts.x.max() + pad, pts.y.min() - pad, pts.y.max() + pad
    with rasterio.open(glob.glob(str(HERE.parent / '原始資料' / '不分幅*' / '*.tif'))[0]) as ds:
        win = from_bounds(x0, y0, x1, y1, ds.transform)
        h, w = int(round(win.height * ds.res[1] / RES)), int(round(win.width * ds.res[0] / RES))
        z = ds.read(1, window=win, out_shape=(h, w), resampling=Resampling.average, masked=True).astype(float).filled(np.nan)
        t = ds.window_transform(win); left, top = t.c, t.f
    z = np.where(z < -100, np.nan, z); zf = np.where(np.isfinite(z), z, 0.0)
    zs = uniform_filter(zf, size=int(5000 / RES), mode='nearest'); gy, gx = np.gradient(zs, RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))); asp = np.arctan2(-gx, gy)
    zc = np.where(zf < -100, 0.0, zf); sea = zc <= 0; dco = distance_transform_edt(~sea) * RES / 1000
    def disk(a, r):
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; k = (xx ** 2 + yy ** 2 <= r ** 2).astype(float); return fftconvolve(a, k / k.sum(), mode='same')
    m1, m5 = disk(zc, 10), disk(zc, 50); rel5 = maximum_filter(zc, size=101) - minimum_filter(zc, size=101)
    rows = []
    for name, s in pts.iterrows():
        r, c = int((top - s.y) / RES), int((s.x - left) / RES); z0 = zf[r, c]
        f = dict(station=name, x=s.x, y=s.y, z=z0, slope5=slope[r, c], east5=np.sin(asp[r, c]), north5=np.cos(asp[r, c]),
                 TPI1=zc[r, c] - m1[r, c], TPI5=zc[r, c] - m5[r, c], relief5=rel5[r, c], dcoast_km=dco[r, c])
        dist = np.arange(200, 20001, RES)
        for dn, deg in DIRS.items():
            th = np.radians(deg); xs, ys = s.x + dist * np.sin(th), s.y + dist * np.cos(th)
            rr, cc = ((top - ys) / RES).astype(int), ((xs - left) / RES).astype(int)
            ok = (rr >= 0) & (rr < zf.shape[0]) & (cc >= 0) & (cc < zf.shape[1])
            f[f'Sx_{dn}'] = float(np.degrees(np.arctan((zf[rr[ok], cc[ok]] - z0) / dist[ok])).max())
        rows.append(f)
    return pd.DataFrame(rows).set_index('station')
F = features(allst)
F['loc'] = (F.x / 1000).round().astype(int).astype(str) + '_' + (F.y / 1000).round().astype(int).astype(str)
F['set'] = np.where(F.index.isin(old.index), 'original', 'expanded')
F.to_csv(out / 'station_terrain_features_all.csv')
cols = ['z', 'slope5', 'dcoast_km', 'Sx_E', 'TPI1']
d = (F.loc[old.index, cols] - old[cols]).abs()
print('max |diff| vs original features:'); print(d.max().round(3).to_string())
print(F[F.set == 'expanded'][['z', 'slope5', 'dcoast_km', 'Sx_E', 'TPI1']].round(1).sort_values('z').to_string())
