"""Sensitivity of the terrain-estimation failure map (Fig13) to its thresholds.
Distance cut-offs (safe/caution, caution/unsafe) and ridge TPI5 threshold are varied; area shares are
reported for the WRA 9-gauge source network and all 32 original gauges. Grid and rules as in
plot_paper2_figures.py fig13 (200 m cells inside the basin, nearest gauge at or above the cell elevation).
Output: runs/20261211-failure-map-disk-v1/threshold_sensitivity.csv (circular 5 km TPI; the 2026-12-08 square-window run is kept in runs/20261208-failure-map-v1)"""
import glob
from pathlib import Path
import numpy as np, pandas as pd, rasterio, shapefile
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent; RUNS = HERE / 'runs'
WRA9 = ['武陵', '霧鹿', '新武(3)', '向陽(2)', '上里', '台東(7)', '電光', '鹿鳴橋', '利吉國小']
F = pd.read_csv(RUNS / '20261208-expanded-stations-v1/station_terrain_features_all.csv'); F = F[F.set == 'original']
shp = HERE.parent.parent / '1-1測站不足_第一篇' / 'RawData' / 'RawData(claude整理)' / 'gis' / 'Shapes' / 'subs1.shp'
with shapefile.Reader(str(shp)) as r: shapes = r.shapes()
allp = np.vstack([np.array(s.points) for s in shapes])
x0, y0 = allp.min(0) - 3000; x1, y1 = allp.max(0) + 3000; res = 200
with rasterio.open(glob.glob(str(HERE.parent / '原始資料' / '不分幅*' / '*.tif'))[0]) as ds:
    win = from_bounds(x0 - 5000, y0 - 5000, x1 + 5000, y1 + 5000, ds.transform)
    z = ds.read(1, window=win, out_shape=(int(round(win.height * 20 / res)), int(round(win.width * 20 / res))),
                resampling=Resampling.average, masked=True).astype(float).filled(np.nan)
z = np.where(z < -100, np.nan, z)
ny, nx = z.shape; xs = (x0 - 5000) + (np.arange(nx) + 0.5) * res; ys = (y1 + 5000) - (np.arange(ny) + 0.5) * res
def disk_tpi(z, res, radius_m=5000.0):
    """TPI with a circular window of radius 5 km (same definition as the station TPI5, 2026-12-11; was a 25x25 square)."""
    from scipy.signal import fftconvolve
    r = int(round(radius_m / res)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; k = (xx ** 2 + yy ** 2 <= r ** 2).astype(float)
    ok = np.isfinite(z).astype(float); zf = np.nan_to_num(z, nan=0.0)
    num = fftconvolve(zf, k, mode='same'); den = fftconvolve(ok, k, mode='same')
    return z - num / np.where(den > 0.5, den, np.nan)
tpi5 = disk_tpi(z, res)
XX, YY = np.meshgrid(xs, ys); pts = np.c_[XX.ravel(), YY.ravel()]
inside = np.zeros(pts.shape[0], bool)
for s in shapes:
    P = np.array(s.points); parts = list(s.parts) + [len(P)]
    for a, b in zip(parts[:-1], parts[1:]): inside |= MPath(P[a:b]).contains_points(pts)
inside = inside.reshape(ny, nx) & np.isfinite(z)
zi, xi, yi, ti = z[inside], XX[inside], YY[inside], tpi5[inside]
rows = []
for net, G in [('wra9', F[F.station.isin(WRA9)]), ('all32', F)]:
    d = np.full(zi.shape, np.inf)
    for gx, gy, gz in zip(G.x, G.y, G.z):
        dk = np.hypot(xi - gx, yi - gy) / 1000; d = np.where((gz >= zi) & (dk < d), dk, d)
    for near in (10, 12, 15):
        for far in (15, 20, 25):
            if far <= near: continue
            for tp in (300, 400, 500):
                ridge = ti >= tp
                rows.append(dict(network=net, near_km=near, far_km=far, ridge_tpi_m=tp,
                                 safe_pct=np.mean(d <= near) * 100, caution_pct=np.mean((d > near) & (d <= far)) * 100,
                                 unsafe_pct=np.mean(d > far) * 100, ridge_pct=ridge.mean() * 100,
                                 unsafe_or_ridge_pct=np.mean((d > far) | ridge) * 100,
                                 no_higher_gauge_pct=np.mean(~np.isfinite(d)) * 100, cells=int(zi.size)))
out = RUNS / '20261211-failure-map-disk-v1'; out.mkdir(exist_ok=True)
D = pd.DataFrame(rows).round(1); D.to_csv(out / 'threshold_sensitivity.csv', index=False)
print(D[(D.ridge_tpi_m == 400)].to_string(index=False))
print(D[(D.near_km == 12) & (D.far_km == 20)][['network', 'ridge_tpi_m', 'ridge_pct', 'unsafe_or_ridge_pct']].to_string(index=False))

# grid TPI5 at the four mountain gauges vs station TPI5
chk = []
for name in ['紅石', '紅葉山', '摩天', '南天池']:
    g = F[F.station.str.startswith(name)].iloc[0]; r_, c_ = int((ys[0] - g.y) / res + 0.5), int((g.x - xs[0]) / res + 0.5)
    chk.append(dict(station=name, grid_tpi5_disk=round(float(tpi5[r_, c_]), 1), station_tpi5=round(float(g.TPI5), 1) if 'TPI5' in F else None))
pd.DataFrame(chk).to_csv(out / 'gauge_cell_tpi5.csv', index=False); print(pd.DataFrame(chk).to_string(index=False))
