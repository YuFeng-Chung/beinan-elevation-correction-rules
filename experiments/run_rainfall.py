"""Reproduce exploratory TSWRT station experiments and optional basin application."""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
from openpyxl import load_workbook
from pyproj import Transformer
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from shapely.geometry import box, shape
from shapely.ops import unary_union

from terrain import Terrain

ROOT = Path(__file__).resolve().parents[1]
RGNS = ROOT.parent / '1-1測站不足_第一篇'
RAW = RGNS / 'RawData' / 'RawData(claude整理)'
BOOK = ROOT / '原始資料/降雨/卑南溪2015-2024降雨.xlsx'
COORDS = ROOT / '原始資料/測站點位/降雨水利署.csv'
DEM = next((ROOT / '原始資料').glob('不分幅*/*.tif'))
BASIN = RAW / 'gis/Shapes/subs1.shp'
VALIDATION = RGNS / 'analysis/validation/V0_驗證站清單.csv'
CODIS = RGNS / 'RawData/外部資料_氣象署CODiS_20261121/逐日_主要要素'
DATES = pd.date_range('2015-01-01', '2024-12-31')
LAMBDAS = (0.5, 1.0, 1.5, 2.0)
COEFFICIENTS = [tuple(v / 4 for v in q) for q in product(range(5), repeat=4) if sum(q) == 4]
EQUAL = (0.25,) * 4
METHODS = ('IDW', 'OK', 'TSWRT')
VERSIONS = ('R0', 'R1', 'R2', 'R3')


def read_rain():
    workbook = load_workbook(BOOK, read_only=True, data_only=True)
    sheet = workbook['日雨量']
    sheet.reset_dimensions()
    observations, ids = {}, {}
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if len(row) < 6 or not row[4]:
            continue
        _, station, _, code, year, month, *values = row
        station, code = station.strip(), code.strip()
        if ids.setdefault(station, code) != code:
            raise ValueError(f'Inconsistent station ID: {station}')
        values = values[:calendar.monthrange(int(year), int(month))[1]]
        for day, value in enumerate(values, 1):
            if value is None:
                continue
            key = (pd.Timestamp(int(year), int(month), day), station)
            if key in observations:
                raise ValueError(f'Duplicate observation: {key}')
            observations[key] = 0.0 if isinstance(value, str) and value.strip() == '無雨' else float(value)
    workbook.close()
    series = pd.Series(observations)
    data = series.unstack().reindex(DATES)
    return data.mask(data < 0), ids


def read_validation():
    meta = pd.read_csv(VALIDATION, encoding='utf-8-sig').rename(columns={'Unnamed: 0': 'station'}).set_index('station')
    rain = {}
    sources = []
    for station, row in meta.iterrows():
        code = row['站號']
        candidates = sorted(CODIS.glob(f'{code}_{station}_逐日_主要要素.csv'))
        if station == '下馬':
            candidates = sorted(CODIS.glob('下馬_*合併*雨量.csv'))
        if len(candidates) != 1:
            raise ValueError(f'Missing or ambiguous validation data: {station}: {candidates}')
        sources.extend(candidates)
        s = pd.read_csv(candidates[0], parse_dates=['date'], index_col='date')['P_mm']
        s = s.mask(s < 0)
        # RGNS station-level validation treats a first record following a gap as potentially accumulated.
        s = s.reindex(DATES)
        rain[station] = s.where(s.shift(1).notna())
    transformer = Transformer.from_crs(4326, 3826, always_xy=True)
    meta['x'], meta['y'] = transformer.transform(meta['經度'].values, meta['緯度'].values)
    return meta, pd.DataFrame(rain), sources


def spatial_data(terrain, targets, gauges, *, point=False, ridge_limit=100):
    g = terrain.features(gauges)
    t = terrain.features(targets)
    dg = cdist(gauges, gauges)
    d = cdist(targets, gauges)
    z = t[:, None, 0] - g[None, :, 0]
    twi_index = 2 if point else 1
    w = t[:, None, twi_index] - g[None, :, twi_index]
    ridge = terrain.ridge(targets, gauges, t[:, 0], g[:, 0])
    return dg, d, g, t, z, w, (ridge >= ridge_limit).astype(float)


def positive_median(vals):
    values = np.asarray(vals)
    return np.median(values[values > 0]) if np.any(values > 0) else np.nan


def fit_variogram(distances, rain, form):
    ds, gamma = [], []
    for i, j in zip(*np.triu_indices(rain.shape[1], 1)):
        keep = np.isfinite(rain[:, i]) & np.isfinite(rain[:, j])
        if keep.sum() >= 365:
            ds.append(distances[i, j])
            gamma.append(np.mean((rain[keep, i] - rain[keep, j]) ** 2) / 2)
    if len(ds) < 3 or max(gamma) <= 0:
        return None
    ds, gamma = np.array(ds), np.array(gamma)
    scale = np.mean(gamma)
    guess = [0.05, 0.95, np.median(ds)]
    out = least_squares(
        lambda p: variogram(ds, form, p) - gamma / scale,
        guess, bounds=([0, 0.001, 20], [20, 20, 500000]),
    )
    return out.x if out.success else None


def variogram(d, form, p):
    nugget, sill, span = p
    x = d / span
    u = np.minimum(x, 1)
    kernel = 1.5 * u - 0.5 * u ** 3 if form == 'sphere' else -np.expm1(-x)
    return np.where(d > 0, nugget + sill * kernel, 0.0)


class Fold:
    """Fit all fold-specific quantities exclusively from the retained source stations."""

    def __init__(self, rain, geo, source, targets, *, point=False):
        self.rain = rain[:, source]
        dg, d, g, t, z, w, ridge = geo
        self.dg, self.d = dg[np.ix_(source, source)], d[np.ix_(targets, source)]
        self.g, self.t = g[source], t[targets]
        col = 2 if point else 1
        pair = np.triu_indices(len(source), 1)
        h = self.g[:, None, 0] - self.g[None, :, 0]
        tw = self.g[:, None, col] - self.g[None, :, col]
        self.h0 = positive_median(abs(h[pair]))
        self.t0 = positive_median(abs(tw[pair]))
        self.d0 = positive_median(self.dg[pair])
        z, w = z[np.ix_(targets, source)], w[np.ix_(targets, source)]
        shape_ = z.shape
        self.design = np.stack((self.d / self.d0, abs(z) / self.h0, ridge[np.ix_(targets, source)], abs(w) / self.t0), axis=-1)
        self.background = {'R0': (np.ones(len(source)), np.ones(len(targets)))}
        self.mask = np.isfinite(self.rain)
        patterns, groups = np.unique(self.mask, axis=0, return_inverse=True)
        self.patterns = [(keep, np.flatnonzero(groups == i)) for i, keep in enumerate(patterns) if keep.sum() >= 2]
        self.variograms = {}
        response, predictors = [], []
        for i, j in zip(*pair):
            both = self.mask[:, i] & self.mask[:, j]
            if both.sum() < 365:
                continue
            a, b = self.rain[both][:, [i, j]].mean(axis=0)
            if min(a, b) > 0:
                response.append(np.log(a / b))
                predictors.append([h[i, j] / self.h0, tw[i, j] / self.t0])
        if predictors:
            x = np.asarray(predictors)
            for version, n in [('R1', 1), ('R2', 2)]:
                if not np.isfinite(x[:, :n]).all():
                    continue
                beta, _, rank, _ = np.linalg.lstsq(x[:, :n], response, rcond=None)
                if rank == n:
                    g_factor = beta[0] * self.g[:, 0] / self.h0
                    t_factor = beta[0] * self.t[:, 0] / self.h0
                    if n == 2:
                        g_factor += beta[1] * self.g[:, col] / self.t0
                        t_factor += beta[1] * self.t[:, col] / self.t0
                    self.background[version] = (np.exp(g_factor), np.exp(t_factor))
        avg = np.nanmean(self.rain, axis=0)
        if np.all(avg > 0) and np.ptp(self.g[:, 0]) > 0:
            fit = np.polyfit(self.g[:, 0] / 1000, np.log(avg), 1)
            self.background['R3'] = (avg, np.exp(np.polyval(fit, self.t[:, 0] / 1000)))
        # RGNS CAI comparator evaluated using common station/target DEM elevations.
        self.background['CAI'] = (1460.4 + 0.7147 * self.g[:, 0], 1460.4 + 0.7147 * self.t[:, 0])
        self.shape = (len(rain), shape_[0])

    def weights(self, method, param, keep, weight_version):
        d = self.d[:, keep]
        if method == 'OK':
            k = (param, weight_version)
            if k not in self.variograms:
                self.variograms[k] = fit_variogram(self.dg, self.rain / self.background[weight_version][0], param)
            fit = self.variograms[k]
            if fit is None:
                return None
            m = int(keep.sum())
            a = np.ones((m + 1, m + 1))
            a[:m, :m] = variogram(self.dg[np.ix_(keep, keep)], param, fit)
            a[-1, -1] = 0
            rhs = np.column_stack((variogram(d, param, fit), np.ones(len(d))))
            try:
                weights = np.linalg.solve(a, rhs.T)[:-1].T
            except np.linalg.LinAlgError:
                return None
            return weights
        if method == 'TSWRT':
            lam, coefficients = param
            selected = np.asarray(coefficients) != 0
            logits = -lam * (self.design[:, keep][:, :, selected] @ np.array(coefficients)[selected])
        else:
            logits = -param * np.log(np.maximum(d, 0.001))
        unscaled = np.exp(logits - logits.max(axis=1, keepdims=True))
        if method == 'IDW':
            exact = d < 0.001
            hits = exact.any(axis=1)
            unscaled[hits] = exact[hits]
        return unscaled / unscaled.sum(axis=1, keepdims=True)

    def predict(self, method, param, version='R0', fixed=False, return_weights=False, daily_inputs=None):
        # Separate the same-day predictors from the rainfall used for fitting.
        rain = self.rain if daily_inputs is None else np.asarray(daily_inputs, dtype=float)
        if rain.ndim != 2 or rain.shape[1] != self.rain.shape[1]:
            raise ValueError('Daily inputs must match the fitted source columns')
        patterns = self.patterns
        if daily_inputs is not None:
            active, groups = np.unique(np.isfinite(rain), axis=0, return_inverse=True)
            patterns = [(keep, np.flatnonzero(groups == i)) for i, keep in enumerate(active) if keep.sum() >= 2]
        shape = (len(rain), self.shape[1])
        output = np.full(shape, np.nan)
        history = np.full((*shape, rain.shape[1]), np.nan) if return_weights else None
        if version not in self.background:
            return (output, history) if return_weights else output
        base_g, base_t = self.background[version]
        for keep, rows in patterns:
            weights = self.weights(method, param, keep, 'R0' if fixed else version)
            if weights is None or not np.isfinite(weights).all():
                continue
            prediction = ((rain[np.ix_(rows, keep)] / base_g[keep]) @ weights.T) * base_t
            output[rows] = np.maximum(prediction, 0)
            if return_weights:
                history[rows] = 0
                history[np.ix_(rows, np.arange(shape[1]), keep)] = weights
        return (output, history) if return_weights else output


def metrics(obs, pred, eligible):
    common = eligible & np.isfinite(obs) & np.isfinite(pred)
    observed = eligible & np.isfinite(obs)
    a, b = obs[common], pred[common]
    n = len(a)
    result = dict(days=n, observed=int(observed.sum()), coverage=n / observed.sum() if observed.any() else np.nan)
    if not n:
        return dict(result, rmse=np.nan, mae=np.nan, rb=np.nan, kge=np.nan, pod=np.nan, far=np.nan, csi=np.nan)
    delta = b - a
    ratio = b.mean() / a.mean() if a.mean() else np.nan
    kge = 1 - np.linalg.norm([np.corrcoef(a, b)[0, 1] - 1, b.std() / a.std() - 1, ratio - 1]) if min(a.std(), b.std()) > 0 else np.nan
    hit = np.sum((a >= 1) & (b >= 1))
    miss = np.sum((a >= 1) & (b < 1))
    false = np.sum((a < 1) & (b >= 1))
    return dict(result, rmse=np.sqrt(np.mean(delta ** 2)), mae=np.mean(abs(delta)), rb=100 * (ratio - 1),
                kge=kge, pod=hit / (hit + miss) if hit + miss else np.nan,
                far=false / (hit + false) if hit + false else np.nan,
                csi=hit / (hit + miss + false) if hit + miss + false else np.nan)


def score(obs, preds, folds):
    results = [metrics(obs[:, i], p, fold.mask.sum(axis=1) >= 2) for i, (p, fold) in enumerate(zip(preds, folds))]
    coverage = min(r['coverage'] for r in results)
    rank = tuple(float(np.mean([abs(r[k]) if k == 'rb' else r[k] for r in results])) for k in ('rmse', 'mae', 'rb'))
    return rank, coverage, results


def encode(value):
    return json.dumps(value, ensure_ascii=False)


def compare(rain, folds):
    candidates = {'IDW': (1, 2, 3), 'OK': ('sphere', 'exponential'),
                  'TSWRT': tuple(product(LAMBDAS, COEFFICIENTS))}
    rows, chosen, eligible = [], {}, {}
    for method, params in candidates.items():
        for version in VERSIONS:
            pool = []
            for param in params:
                estimates = [fold.predict(method, param, version)[:, 0] for fold in folds]
                rank, coverage, _ = score(rain, estimates, folds)
                rows.append(dict(method=method, version=version, parameters=encode(param), 
                                 srmse=rank[0], smae=rank[1], sarb=rank[2], min_coverage=coverage))
                if coverage == 1 and np.isfinite(rank[0]):
                    pool.append((rank, param))
            if not pool:
                raise RuntimeError(f'No full-coverage configuration: {method} {version}')
            pool.sort(key=lambda item: tuple(np.nan_to_num(item[0], nan=np.inf)))
            eligible[method, version] = pool
            chosen[method, version] = pool[0][1]
    return pd.DataFrame(rows), chosen, eligible


def diagnostic_scores(rain, folds, chosen, eligible):
    def run(section, label, method, param, ver, fixed):
        pred = [f.predict(method, param, ver, fixed)[:, 0] for f in folds]
        rank, coverage, _ = score(rain, pred, folds)
        return dict(section=section, label=label, method=method, version=ver, parameters=encode(param),
                    srmse=rank[0], smae=rank[1], sarb=rank[2], min_coverage=coverage)

    rows = [run('E1', method, method, chosen[method, 'R0'], 'R0', True) for method in METHODS]
    for lam in LAMBDAS:
        winner = next(param for _, param in eligible['TSWRT', 'R0'] if param[0] == lam)
        rows.append(run('E3_lambda', 'best coefficients', 'TSWRT', winner, 'R0', True))
        rows.append(run('E3_lambda', 'equal coefficients', 'TSWRT', (lam, EQUAL), 'R0', True))
    lam = chosen['TSWRT', 'R0'][0]
    rows.append(run('E2_fixed', 'full equal', 'TSWRT', (lam, EQUAL), 'R0', True))
    rows.append(run('E2_retuned', 'full selected', 'TSWRT', chosen['TSWRT', 'R0'], 'R0', True))
    for i, label in enumerate(('distance', 'elevation', 'ridge', 'TWI')):
        fixed = tuple(0 if j == i else v for j, v in enumerate(EQUAL))
        retuned = next(param for _, param in eligible['TSWRT', 'R0'] if param[1][i] == 0)
        rows.append(run('E2_fixed', label, 'TSWRT', (lam, fixed), 'R0', True))
        rows.append(run('E2_retuned', label, 'TSWRT', retuned, 'R0', True))
    for method in METHODS:
        for ver in VERSIONS:
            rows.append(run('E4_fixed_weights', method, method, chosen[method, 'R0'], ver, True))
            rows.append(run('E4_retuned', method, method, chosen[method, ver], ver, False))
    return pd.DataFrame(rows)


def holdout(rain, meta, obs, geo, names, chosen, out):
    configurations = {'all_9': (), 'without_xiangyang': ('向陽(2)',), 'without_wulu': ('霧鹿',),
                      'without_both': ('向陽(2)', '霧鹿')}
    common_period = (DATES >= '2017-01-01') & (DATES <= '2023-06-30')
    results, daily, strata, intervals = [], [], [], []
    months, monthly = np.unique(DATES.to_period('M'), return_inverse=True)
    rng = np.random.default_rng(20261123)
    blocks = monthly[common_period]
    unique = np.unique(blocks)
    draws = rng.multinomial(len(unique), np.repeat(1 / len(unique), len(unique)), size=2000)
    for label, exclude in configurations.items():
        source = [i for i, name in enumerate(names) if name not in exclude]
        fold = Fold(rain, geo, source, np.arange(len(meta)))
        pred = {(m, v): fold.predict(m, chosen[m, v], v) for m in METHODS for v in VERSIONS}
        pred['CAI', 'CAI'] = fold.predict('IDW', 2, 'CAI', fixed=True)
        shared = np.logical_and.reduce([np.isfinite(p) for p in pred.values()])
        for (m, v), p in pred.items():
            for i, station in enumerate(meta.index):
                o = obs[station].to_numpy()
                is_high = meta.iloc[i]['海拔_m'] >= 1000
                inside = meta.iloc[i]['在流域內'].startswith('是')
                valid = np.isfinite(o) & common_period
                individual = metrics(o, p[:, i], common_period)
                matched = metrics(o, p[:, i], common_period & shared[:, i])
                results.append(dict(configuration=label, station=station, method=m, version=v, high=is_high,
                                    inside=inside, full_coverage=individual['coverage'], **matched))
                for tag, mask in (
                    ('dry_season', DATES.month.isin([11, 12, 1, 2, 3, 4])),
                    ('wet_season', DATES.month.isin([5, 6, 7, 8, 9, 10])),
                    ('observed_under_1mm', o < 1), ('observed_1_to_80mm', (o >= 1) & (o < 80)),
                    ('observed_80_to_200mm', (o >= 80) & (o < 200)), ('observed_at_least_200mm', o >= 200),
                ):
                    strata.append(dict(configuration=label, station=station, method=m, version=v, stratum=tag,
                                       **metrics(o, p[:, i], common_period & shared[:, i] & mask)))
                if m == 'TSWRT' or (m, v) in [('IDW','R0'), ('OK','R0'), ('CAI','CAI')]:
                    daily.append(pd.DataFrame(dict(date=DATES[valid], configuration=label, station=station, method=m,
                                                  version=v, observed=o[valid], predicted=p[valid, i])))
        for a, b in [(('TSWRT','R0'), ('IDW','R0')), (('TSWRT','R0'), ('OK','R0')),
                     (('TSWRT','R1'), ('TSWRT','R0')), (('TSWRT','R2'), ('TSWRT','R0')),
                     (('TSWRT','R3'), ('TSWRT','R0')), (('TSWRT','R3'), ('CAI','CAI'))]:
            ss_a, ss_b, ns = [], [], []
            for i, station in enumerate(meta.index):
                o = obs[station].to_numpy()
                keep = common_period & shared[:, i] & np.isfinite(o)
                groups = monthly[keep]
                opt = dict(minlength=len(months))
                ss_a.append(np.bincount(groups, (pred[a][keep, i] - o[keep]) ** 2, **opt)[unique])
                ss_b.append(np.bincount(groups, (pred[b][keep, i] - o[keep]) ** 2, **opt)[unique])
                ns.append(np.bincount(groups, **opt)[unique])
            den = draws @ np.array(ns).T
            good = np.all(den > 0, axis=1)
            den = den[good]
            delta = (np.sqrt((draws[good] @ np.array(ss_a).T) / den) -
                     np.sqrt((draws[good] @ np.array(ss_b).T) / den)).mean(axis=1)
            if len(delta):
                lo, hi = np.quantile(delta, [0.025, 0.975])
                intervals.append(dict(configuration=label, a='_'.join(a), b='_'.join(b), lower=lo, upper=hi, draws=len(delta)))
    pd.DataFrame(results).to_csv(out / 'independent_stations.csv', index=False)
    pd.DataFrame(strata).to_csv(out / 'independent_strata.csv', index=False)
    pd.DataFrame(intervals).to_csv(out / 'independent_bootstrap.csv', index=False)
    pd.concat(daily).to_csv(out / 'independent_daily.csv.gz', index=False)


def basin_grid():
    with shapefile.Reader(str(BASIN)) as reader:
        parts = [shape(s.__geo_interface__) for s in reader.iterShapes()]
    bounds = unary_union(parts)
    x0, y0, x1, y1 = (np.floor(np.array(bounds.bounds) / 1000).astype(int) * 1000)
    xy, area = [], []
    for x in range(x0, x1 + 1, 1000):
        for y in range(y0, y1 + 1, 1000):
            overlap = bounds.intersection(box(x, y, x + 1000, y + 1000)).area
            if overlap > 0:
                xy.append([x + 500, y + 500])
                area.append(overlap)
    assert np.isclose(sum(area), bounds.area)
    return np.asarray(xy), np.asarray(area)


def apply_grid(terrain, gauges, rain, chosen, out):
    xy, area = basin_grid()
    geo = spatial_data(terrain, xy, gauges)
    fold = Fold(rain, geo, np.arange(len(gauges)), np.arange(len(xy)))
    grid_meta = pd.DataFrame({'x': xy[:, 0], 'y': xy[:, 1], 'overlap_area_m2': area})
    grid_meta.to_csv(out / 'grid_cells.csv', index=False)
    result = {}
    maps = {}
    for m, v in [('IDW','R0'), ('OK','R0'), ('TSWRT','R0'), ('TSWRT','R1'), ('TSWRT','R2'), ('TSWRT','R3')]:
        key = f'{m}_{v}'
        p = fold.predict(m, chosen[m, v], v)
        result[key] = p @ area / area.sum()
        result[f'{key}_valid_area_fraction'] = np.isfinite(p) @ area / area.sum()
        maps[key] = p.astype('float32')
    np.savez_compressed(out / 'grid_daily_mm.npz', date=DATES.astype(str).values.astype(str), **maps)
    pd.DataFrame(result, index=DATES).rename_axis('date').to_csv(out / 'basin_daily_mm.csv')
    return len(xy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New result directory')
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--grid', action='store_true')
    opt = parser.parse_args()
    out = opt.output
    out.mkdir(parents=True, exist_ok=False)
    print('Reading source rainfall and station coordinates', flush=True)
    rain, ids = read_rain()
    coords = pd.read_csv(COORDS, encoding_errors='replace', index_col=0)
    coords.columns = ['x', 'y']
    rain = rain[coords.index]
    names = list(coords.index)
    gauges = coords.to_numpy()
    # Suspect dates from RGNS, flagged and excluded from the primary exploratory run.
    flags = [
        ('新武(3)', '2021-05-01', '2021-09-30', 'possible gauge blockage'),
        ('向陽(2)', '2018-10-18', '2018-10-31', 'possible missing recorded as zero'),
        ('台東(7)', '2019-09-30', '2019-09-30', 'possible missing recorded as zero'),
    ]
    raw = rain.copy()
    flag_rows = []
    for name, start, end, why in flags:
        for day, value in raw.loc[start:end, name].items():
            flag_rows.append(dict(date=day, station=name, raw_mm=value, flag=why))
        rain.loc[start:end, name] = np.nan
    pd.DataFrame(flag_rows).to_csv(out / 'rain_qc_flags.csv', index=False)
    rain.rename_axis('date').to_csv(out / 'rain_analysis_mm.csv')
    meta, independent, station_sources = read_validation()
    print('Constructing DEM terrain features', flush=True)
    xy = meta[['x', 'y']].to_numpy()
    grid_xy = basin_grid()[0] if opt.grid else np.empty((0, 2))
    terrain = Terrain(DEM, np.vstack((gauges, xy, grid_xy)))
    station_features = terrain.features(gauges)
    pd.DataFrame(dict(station=names, station_id=[ids[n] for n in names], x=gauges[:, 0], y=gauges[:, 1],
                      dem_elevation_m=station_features[:, 0], twi_500m=station_features[:, 1],
                      twi_point=station_features[:, 2], raw_days=raw.notna().sum().values,
                      qc_days=rain.notna().sum().values)).to_csv(out / 'source_station_inventory.csv', index=False)
    meta['valid_days_2015_2024'] = independent.notna().sum()
    meta.to_csv(out / 'external_station_inventory.csv')
    train = rain.to_numpy()
    geo = spatial_data(terrain, gauges, gauges)
    folds = [Fold(train, geo, [j for j in range(len(names)) if j != i], [i]) for i in range(len(names))]
    i = names.index('向陽(2)')
    f = folds[i]
    panel = {'date': DATES, 'observed_mm': train[:, i], 'source_count': f.mask.sum(axis=1)}
    source_names = [name for j, name in enumerate(names) if j != i]
    print('Running Xiangyang R0 pilot', flush=True)
    for method, param in [('IDW', 2), ('OK', 'exponential'), ('TSWRT', (1., EQUAL))]:
        p, w = f.predict(method, param, return_weights=True)
        panel[f'{method}_pred_mm'] = p[:, 0]
        assert np.allclose(np.nansum(w[np.isfinite(p[:, 0]), 0, :], axis=1), 1)
        for j, name in enumerate(source_names):
            panel[f'{method}_weight_{name}'] = w[:, 0, j]
    for j, name in enumerate(source_names):
        panel[f'source_mm_{name}'] = f.rain[:, j]
    pd.DataFrame(panel).to_csv(out / 'pilot_xiangyang_R0.csv', index=False)
    if opt.pilot_only:
        return
    print('Running nine folds and 580 method-version configurations', flush=True)
    candidates, chosen, eligible = compare(train, folds)
    candidates.to_csv(out / 'losocv_candidates.csv', index=False)
    diagnostic_scores(train, folds, chosen, eligible).to_csv(out / 'four_experiments.csv', index=False)
    (out / 'selected.json').write_text(json.dumps({f'{m}_{v}': value for (m, v), value in chosen.items()}, indent=2))
    print('Running candidate external-station comparison', flush=True)
    holdout(train, meta, independent, spatial_data(terrain, xy, gauges), names, chosen, out)
    geo_sensitivity = []
    for point, ridge in [(False, 50), (False, 200), (True, 100)]:
        geo = spatial_data(terrain, gauges, gauges, point=point, ridge_limit=ridge)
        trial = [Fold(train, geo, [j for j in range(len(names)) if j != i], [i], point=point) for i in range(len(names))]
        pred = [f.predict('TSWRT', chosen['TSWRT', 'R0'])[:, 0] for f in trial]
        geo_sensitivity.append(dict(point_twi=point, ridge_threshold_m=ridge, srmse=score(train, pred, trial)[0][0]))
    pd.DataFrame(geo_sensitivity).to_csv(out / 'terrain_sensitivity.csv', index=False)
    count = 0
    if opt.grid:
        print('Producing 1-km grid and basin daily rainfall', flush=True)
        count = apply_grid(terrain, gauges, train, chosen, out)
    inputs = [BOOK, COORDS, DEM, VALIDATION, *station_sources]
    if opt.grid:
        inputs.extend(BASIN.with_suffix(ext) for ext in ('.shp', '.prj'))
    import os
    manifest = {os.path.relpath(p, ROOT): hashlib.file_digest(p.open('rb'), 'sha256').hexdigest() for p in inputs}
    data = dict(stations=len(names), dates=len(DATES), candidate_external_stations=len(meta), grid_cells=count,
                ridge_profiles_with_nodata=terrain.incomplete_profiles,
                input_sha256=manifest)
    (out / 'manifest.json').write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print('Rainfall experiment pipeline finished', flush=True)


if __name__ == '__main__':
    main()
