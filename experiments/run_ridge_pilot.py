"""Compare fixed-size TSWRT station networks in the previously scored development period."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from run_rainfall import CODIS, DEM, VALIDATION, Fold, basin_grid, metrics, score, spatial_data
from terrain import Terrain

START = pd.Timestamp('2017-01-01')
END = pd.Timestamp('2023-06-30')
DATES = pd.date_range(START, END)
LAMBDAS = (0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 8, 12, 16, 24)
RIDGE_WEIGHTS = (0.25, 0.5, 0.75)
KEY = ('向陽(2)', '霧鹿')
GROUPS = ('in_basin_high', 'out_of_basin_high', 'all_candidates')


def load_external():
    meta = pd.read_csv(VALIDATION, encoding='utf-8-sig').rename(columns={'Unnamed: 0': 'station'}).set_index('station')
    transform = Transformer.from_crs(4326, 3826, always_xy=True)
    meta['x'], meta['y'] = transform.transform(meta['經度'].values, meta['緯度'].values)
    padding = pd.date_range(START - pd.Timedelta(days=1), END)
    observed = {}
    for station, row in meta.iterrows():
        code = row['站號']
        pattern = '下馬_*合併*雨量.csv' if station == '下馬' else f'{code}_{station}_逐日_主要要素.csv'
        source, = CODIS.glob(pattern)
        rain = pd.read_csv(source, index_col='date', parse_dates=True, usecols=['date', 'P_mm']).loc[padding[0]:END, 'P_mm']
        rain = rain.reindex(padding).where(lambda s: s >= 0)
        observed[station] = rain.where(rain.shift().notna()).loc[DATES]
    return meta, pd.DataFrame(observed)


def select_models(rain, geometry, stations, output):
    station_ids = np.arange(len(stations))
    folds = [Fold(rain, geometry, station_ids[station_ids != i], [i]) for i in station_ids]
    distance = ((lam, (1., 0., 0., 0.)) for lam in LAMBDAS)
    ridge = ((lam, (1 - w, 0., w, 0.)) for lam, w in product(LAMBDAS, RIDGE_WEIGHTS))
    candidates = (
        ('distance', 'TSWRT', distance),
        ('distance_ridge', 'TSWRT', ridge),
        ('IDW', 'IDW', (1, 2, 3)),
        ('Kriging', 'OK', ('sphere', 'exponential')),
    )
    rows, choices, staged = [], {}, {}
    for model, family, params in candidates:
        ranking = []
        for param in params:
            preds = [fold.predict(family, param)[:, 0] for fold in folds]
            values, coverage, _ = score(rain, preds, folds)
            rows.append(dict(model=model, parameter=json.dumps(param), rmse=values[0],
                             mae=values[1], abs_rb=values[2], coverage=coverage))
            if coverage == 1 and np.isfinite(values[0]):
                ranking.append((tuple(np.nan_to_num(values, nan=np.inf)), param))
        ranked = sorted(ranking)
        if not ranked:
            raise RuntimeError(f'No complete-coverage option for {model}')
        choices[model] = (family, ranked[0][1])
        staged[model] = ranked
    # Auxiliary comparison with exactly the same lambda as the distance-only model.
    anchored_lambda = choices['distance'][1][0]
    anchored = next(param for _, param in staged['distance_ridge'] if param[0] == anchored_lambda)
    choices['ridge_same_lambda'] = ('TSWRT', anchored)
    pd.DataFrame(rows).to_csv(output / 'selection_scores.csv', index=False)
    (output / 'selected.json').write_text(json.dumps(choices, ensure_ascii=False, indent=2) + '\n')
    return choices


def comparison(obs, predictions, month_draws, month, station_ids):
    pooled = []
    for model, prediction in predictions.items():
        for i in station_ids:
            row = metrics(obs[:, i], prediction[:, i], np.ones(len(obs), dtype=bool))
            pooled.append(dict(model=model, station_idx=i, **row))
    df = pd.DataFrame(pooled)
    pivot = df.pivot(index='station_idx', columns='model', values='rmse')
    if not len(pivot):
        raise ValueError('Empty set of stations')
    differences = pivot.distance_ridge - pivot.distance
    counts, distance, ridge = [], [], []
    for i in station_ids:
        keep = np.isfinite(obs[:, i])
        d = (predictions['distance'][keep, i] - obs[keep, i]) ** 2
        r = (predictions['distance_ridge'][keep, i] - obs[keep, i]) ** 2
        bins = month[keep]
        counts.append(np.bincount(bins, minlength=month_draws.shape[1]))
        distance.append(np.bincount(bins, d, minlength=month_draws.shape[1]))
        ridge.append(np.bincount(bins, r, minlength=month_draws.shape[1]))
    days = month_draws @ np.array(counts).T
    use = np.all(days > 0, axis=1)
    draws = month_draws[use]
    rmsed = np.sqrt((draws @ np.asarray(distance).T) / days[use])
    rmser = np.sqrt((draws @ np.asarray(ridge).T) / days[use])
    ci = np.quantile((rmser - rmsed).mean(axis=1), [0.025, 0.975])
    well = dict(
        n_stations=len(pivot), distance_rmse=pivot.distance.mean(), distance_ridge_rmse=pivot.distance_ridge.mean(),
        delta_rmse_ridge_minus_distance=differences.mean(), lower_95=ci[0], upper_95=ci[1],
        stations_improved=int((differences < 0).sum()), ridge_same_lambda_rmse=pivot.ridge_same_lambda.mean(),
        IDW_rmse=pivot.IDW.mean(), Kriging_rmse=pivot.Kriging.mean(),
    )
    return well


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior_run', type=Path, help='First exploratory rainfall run for the input snapshot')
    parser.add_argument('output', type=Path, help='New output directory')
    opt = parser.parse_args()
    output = opt.output
    output.mkdir(parents=True, exist_ok=False)
    stations = pd.read_csv(opt.prior_run / 'source_station_inventory.csv')
    names = stations.station.tolist()
    if len(names) != 9 or len(set(names)) != 9 or not set(KEY) <= set(names):
        raise ValueError('Expected distinct source gauges, including Wulu and Xiangyang')
    source = pd.read_csv(opt.prior_run / 'rain_analysis_mm.csv', index_col='date', parse_dates=True)
    source = source.loc[START:END, names]
    assert source.index.equals(DATES)
    rain = source.to_numpy()
    meta, observed = load_external()
    targets = meta[['x', 'y']].to_numpy()
    xy = stations[['x', 'y']].to_numpy()
    print('Building DEM features and station-to-station ridge indicators', flush=True)
    terrain = Terrain(DEM, np.vstack((xy, targets, basin_grid()[0])))
    dev_geo = spatial_data(terrain, xy, xy)
    print('Selecting four R0 models by source LOSOCV in 2017-01–2023-06', flush=True)
    choices = select_models(rain, dev_geo, names, output)
    geo = spatial_data(terrain, targets, xy)
    pd.DataFrame(geo[-1], index=meta.index, columns=names).rename_axis('target').to_csv(output / 'ridge_indicators.csv')
    high = meta['海拔_m'].to_numpy() >= 1000
    inside = meta['在流域內'].str.startswith('是').to_numpy()
    subsets = dict(zip(GROUPS, [np.flatnonzero(high & inside), np.flatnonzero(high & ~inside), np.arange(len(meta))]))
    obs = observed[meta.index].to_numpy()
    months, month = np.unique(DATES.to_period('M'), return_inverse=True)
    rng = np.random.default_rng(20261124)
    draws = rng.multinomial(len(months), np.repeat(1 / len(months), len(months)), size=2000)
    tables, daily, stats, masks = [], [], [], []
    print('Scoring the ten configurations on previously scored external dates', flush=True)
    for removed in [None, *names]:
        kept = [i for i, name in enumerate(names) if name != removed]
        label = removed or '全九站'
        status = 'reference' if removed is None else 'key_station_removed' if removed in KEY else 'both_key_stations_retained'
        masks.append(dict(removed_station=label, group=status, n=len(kept), retained=json.dumps([names[i] for i in kept], ensure_ascii=False)))
        fold = Fold(rain, geo, kept, np.arange(len(meta)))
        predictions = {model: fold.predict(family, param) for model, (family, param) in choices.items()}
        shared = np.logical_and.reduce([np.isfinite(p) for p in predictions.values()])
        eligible = np.isfinite(obs)
        matched_obs = np.where(shared, obs, np.nan)
        if not np.all(shared[eligible]):
            print(f'Config {label} has failures on some gauged dates', flush=True)
        for cohort, indices in subsets.items():
            tables.append(dict(removed_station=label, group=status, cohort=cohort,
                               **comparison(matched_obs, predictions, draws, month, indices)))
        for idx, station in enumerate(meta.index):
            valid = eligible[:, idx]
            frame = pd.DataFrame(dict(date=DATES[valid], removed_station=label, target=station,
                                      observed_mm=obs[valid, idx], matched=shared[valid, idx]))
            for model, prediction in predictions.items():
                frame[model] = prediction[valid, idx]
                common = metrics(obs[:, idx], prediction[:, idx], shared[:, idx])
                full = metrics(obs[:, idx], prediction[:, idx], eligible[:, idx])
                stats.append(dict(removed_station=label, group=status, target=station, high=high[idx],
                                  in_basin=inside[idx], model=model, full_coverage=full['coverage'], **common))
            daily.append(frame)
    decisions = pd.DataFrame(tables)
    reference = decisions[decisions.group.eq('both_key_stations_retained')].groupby('cohort').delta_rmse_ridge_minus_distance.mean()
    decisions['delta_vs_mean_of_seven_controls'] = decisions.delta_rmse_ridge_minus_distance - decisions.cohort.map(reference)
    decisions.to_csv(output / 'decision_table.csv', index=False)
    pd.DataFrame(stats).to_csv(output / 'station_metrics.csv', index=False)
    pd.DataFrame(masks).to_csv(output / 'source_masks.csv', index=False)
    pd.concat(daily, ignore_index=True).to_csv(output / 'daily_predictions.csv.gz', index=False)
    run = dict(start=str(START.date()), end=str(END.date()), source_snapshot=str(opt.prior_run),
               main_heldout_window_used=False, ridge_height_threshold_m=100, ridge_profiles_with_nodata=terrain.incomplete_profiles,
               high_elevation_min_m=1000, bootstrap_month_draws=len(draws), bootstrap_seed=20261124)
    (output / 'manifest.json').write_text(json.dumps(run, indent=2) + '\n')
    print(decisions[decisions.cohort.eq('in_basin_high')].round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
