"""Measure the incremental value of a real gauge given TReAD backgrounds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator

from run_rainfall import DEM, VALIDATION, metrics, spatial_data
from run_sensor_proxy_pilot import (
    DATES, METHODS, MISSING, TRANSFORM, GeometryFold, Terrain, read_codis,
)


def daily_background(folder, locations):
    frames = []
    for year in DATES.year.unique():
        path, = folder.glob(f'*降雨量_{year}.csv')
        table = pd.read_csv(path)
        table.columns = table.columns.str.strip()
        dates = pd.to_datetime(table.columns[2:], format='%Y%m%d')
        grid = np.column_stack(TRANSFORM.transform(table.LON.to_numpy(), table.LAT.to_numpy()))
        values = table.iloc[:, 2:].to_numpy(dtype=float)
        values[values < 0] = np.nan
        at_sites = LinearNDInterpolator(grid, values)(locations.to_numpy())
        frames.append(pd.DataFrame(at_sites.T, index=dates, columns=locations.index))
    background = pd.concat(frames).reindex(DATES)
    if not np.isfinite(background).all().all():
        raise ValueError('TReAD has missing values or a station lies outside its grid coverage')
    return background


def corrected_background(observed_sources, site_backgrounds, geo, keep, model):
    residual = observed_sources - site_backgrounds[:, :-1]
    fold = GeometryFold(residual, geo, keep, [0])
    corrected = np.full(len(residual), np.nan)
    for active, rows in fold.patterns:
        weights = fold.weights(*model, active, 'R0')
        if weights is None or not np.isfinite(weights).all():
            raise ValueError('Could not interpolate residuals for the active network')
        correction = fold.rain[np.ix_(rows, active)] @ weights[0]
        corrected[rows] = np.maximum(site_backgrounds[rows, -1] + correction, 0)
    return corrected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shared_data', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('adaptive', type=Path)
    parser.add_argument('previous_pilot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    models = json.loads((args.adaptive / 'selected.json').read_text())
    pairs = pd.read_csv(args.previous_pilot / 'candidate_pairs.csv')
    previous = pd.read_csv(args.previous_pilot / 'paired_daily.csv.gz', parse_dates=['date'])
    station_list = pd.read_csv(args.baseline / 'source_station_inventory.csv').set_index('station')
    core = station_list[['x', 'y']].drop(index=list(MISSING))
    wra = pd.read_csv(args.baseline / 'rain_analysis_mm.csv', index_col='date', parse_dates=True)
    extra_names = pd.unique(pairs[['target', 'upper', 'lower']].to_numpy().ravel())
    codis_meta = pd.read_csv(VALIDATION, encoding='utf-8-sig').set_index('Unnamed: 0').loc[extra_names].copy()
    codis_meta['x'], codis_meta['y'] = TRANSFORM.transform(
        codis_meta['經度'].to_numpy(), codis_meta['緯度'].to_numpy(),
    )
    codis_folder = args.shared_data / '外部資料_氣象署CODiS_20261121' / '逐日_主要要素'
    codis = read_codis(codis_folder, codis_meta)
    coordinates = pd.concat([core, codis_meta[['x', 'y']]])
    terrain = Terrain(DEM, coordinates.to_numpy())
    background = daily_background(args.shared_data / 'TReAD_日雨量_1980-2024', coordinates)
    scores, daily = [], []

    for pair in pairs.itertuples():
        target = pair.target
        source = pd.concat([wra.reindex(DATES)[core.index], codis[[pair.upper, pair.lower]]], axis=1)
        assert target not in source.columns
        geo = spatial_data(terrain, coordinates.loc[[target]].to_numpy(),
                           coordinates.loc[source.columns].to_numpy())
        raw = background[target].to_numpy()
        reference = previous[previous.target.eq(target)].set_index('date')
        actual = codis[target].to_numpy()
        common = np.asarray(DATES.isin(reference.index))
        np.testing.assert_array_equal(actual[common], reference.loc[DATES[common], 'observed'])
        result = pd.DataFrame(dict(date=DATES[common], target=target, observed=actual[common]))
        result['raw_tread'] = raw[common]
        configurations = {
            'seven_base': core.index.tolist(),
            'plus_high_gauge': [*core.index, pair.upper],
            'plus_lower_gauge': [*core.index, pair.lower],
        }
        estimates = [('raw_tread', 'grid', 'background_only', raw)]
        for scenario, names in configurations.items():
            keep = source.columns.get_indexer(names)
            fold = GeometryFold(source.to_numpy(), geo, keep, [0])
            for name in METHODS:
                model = models[name]
                plain = fold.predict(*model)[:, 0]
                np.testing.assert_allclose(plain[common], reference.loc[DATES[common], f'{scenario}_{name}'])
                cai = fold.predict(*model, 'CAI')[:, 0]
                residual = corrected_background(source.to_numpy(),
                                                background[[*source.columns, target]].to_numpy(),
                                                geo, keep, model)
                for family, prediction in [('direct', plain), ('RGNS_CAI', cai), ('daily_residual', residual)]:
                    column = f'{family}_{name}_{scenario}'
                    result[column] = prediction[common]
                    estimates.append((family, name, scenario, prediction))
        for family, name, scenario, prediction in estimates:
            assert np.isfinite(prediction[common]).all()
            for condition, mask in [('all', common), ('observed_ge_50mm', common & (actual >= 50))]:
                scores.append({'target': target, 'family': family, 'method': name, 'scenario': scenario,
                               'condition': condition, **metrics(actual, prediction, mask)})
        daily.append(result)

    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(scores).to_csv(args.output / 'scores.csv', index=False)
    pd.concat(daily, ignore_index=True).to_csv(args.output / 'paired_daily.csv.gz', index=False)
    manifest = {
        'scope': 'Exploratory, same development station-days as previous sensor proxy pilot',
        'range': [str(DATES[0].date()), str(DATES[-1].date())],
        'station_sampling': 'Piecewise linear interpolation of daily TReAD grids in EPSG:3826',
        'RGNS_CAI': 'TReAD climatology elevation formula from existing Fold; OK fits normalized source data',
        'daily_residual': 'Interpolate observed minus grid at retained gauges, add to grid at target, clip at zero',
        'OK': 'Exponential variogram refitted for each input configuration and response',
        'interpretation': 'Station validation of gridded background methods, no areal or SWAT scoring',
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
