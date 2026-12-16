"""Placement vs. number of gauges for the terrain-estimation failure map (2026-12-09; part of E13).
Question: when the 9-gauge WRA source network grows to all 32 gauges, does the shrinking failure area come from
the number of added gauges or from where (how high) they are?
Grid and rules exactly as check_failure_map_sensitivity.py / plot_paper2_figures.py fig13: 200 m cells inside
the basin; a cell's distance = nearest gauge at or above the cell elevation; 'unsafe' = distance > far cut-off
(or no such gauge). Main cut-offs 12/20 km; far cut-off 15 and 25 km as sensitivity.
Analyses: (1) single-gauge contribution: add each of the added gauges alone to the 9-gauge network;
(2) greedy order (largest reduction first) vs. 2,000 random orders vs. highest-first / lowest-first.
Output: runs/20261209-station-placement-v1/"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd, rasterio, shapefile
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent; RUNS = HERE / 'runs'
OUT = RUNS / '20261209-station-placement-v1'; OUT.mkdir(parents=True, exist_ok=True)
WRA9 = ['武陵', '霧鹿', '新武(3)', '向陽(2)', '上里', '台東(7)', '電光', '鹿鳴橋', '利吉國小']
F = pd.read_csv(RUNS / '20261208-expanded-stations-v1/station_terrain_features_all.csv'); F = F[F.set == 'original'].reset_index(drop=True)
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
XX, YY = np.meshgrid(xs, ys); pts = np.c_[XX.ravel(), YY.ravel()]
inside = np.zeros(pts.shape[0], bool)
for s in shapes:
    P = np.array(s.points); parts = list(s.parts) + [len(P)]
    for a, b in zip(parts[:-1], parts[1:]): inside |= MPath(P[a:b]).contains_points(pts)
inside = inside.reshape(ny, nx) & np.isfinite(z)
zi, xi, yi = z[inside], XX[inside], YY[inside]
# distance matrix: gauge k -> cell, inf where gauge lower than cell
D = np.full((len(F), zi.size), np.inf)
for k, g in F.iterrows():
    dk = np.hypot(xi - g.x, yi - g.y) / 1000; D[k] = np.where(g.z >= zi, dk, np.inf)
base_idx = list(F.index[F.station.isin(WRA9)]); add_idx = [k for k in F.index if k not in base_idx]
def unsafe(idx, far): return float(np.mean(D[idx].min(0) > far) * 100)
def above_all(idx): return float(np.mean(~np.isfinite(D[idx].min(0))) * 100)
res_rows, curves, summ = [], [], {}
rng = np.random.default_rng(1)
for far in (15, 20, 25):
    b = unsafe(base_idx, far); full = unsafe(base_idx + add_idx, far)
    for k in add_idx:
        res_rows.append(dict(far_km=far, station=F.station[k], elev_m=float(F.z[k]),
                             unsafe_with_pct=unsafe(base_idx + [k], far), reduction_pts=b - unsafe(base_idx + [k], far)))
    # greedy
    cur, left, g_curve = list(base_idx), list(add_idx), [b]
    while left:
        best = min(left, key=lambda k: unsafe(cur + [k], far)); cur.append(best); left.remove(best); g_curve.append(unsafe(cur, far))
    order_g = [F.station[k] for k in cur[len(base_idx):]]
    def curve(order): return [b] + [unsafe(base_idx + order[:i + 1], far) for i in range(len(order))]
    hi = curve(sorted(add_idx, key=lambda k: -F.z[k])); lo = curve(sorted(add_idx, key=lambda k: F.z[k]))
    R = np.array([curve(list(rng.permutation(add_idx))) for _ in range(2000 if far == 20 else 300)])
    for i in range(len(add_idx) + 1):
        curves.append(dict(far_km=far, n_added=i, greedy=g_curve[i], highest_first=hi[i], lowest_first=lo[i],
                           random_median=float(np.median(R[:, i])), random_p05=float(np.percentile(R[:, i], 5)),
                           random_p95=float(np.percentile(R[:, i], 95))))
    tot = b - full
    k80 = next(i for i, v in enumerate(g_curve) if b - v >= 0.8 * tot)
    summ[f'far{far}'] = dict(base9_unsafe=b, all32_unsafe=full, total_reduction=tot, greedy_order=order_g,
                             greedy_gauges_for_80pct=k80, random_median_gauges_for_80pct=int(np.argmax(np.median(R, 0) <= b - 0.8 * tot)),
                             top3_greedy_share=(b - g_curve[3]) / tot)
summ['above_all_gauges_pct'] = dict(base9=above_all(base_idx), all32=above_all(base_idx + add_idx))
summ['n_added'] = len(add_idx); summ['added_elev_m'] = sorted(F.z[add_idx].round(0).tolist())
pd.DataFrame(res_rows).sort_values(['far_km', 'reduction_pts'], ascending=[True, False]).round(2).to_csv(OUT / 'single_gauge_contribution.csv', index=False)
pd.DataFrame(curves).round(2).to_csv(OUT / 'addition_curves.csv', index=False)
(OUT / 'summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=2))
S = pd.DataFrame(res_rows); print(S[S.far_km == 20].sort_values('reduction_pts', ascending=False).round(2).to_string(index=False))
C = pd.DataFrame(curves); print(C[C.far_km == 20].round(1).to_string(index=False))
print(json.dumps(summ, ensure_ascii=False, indent=1))
