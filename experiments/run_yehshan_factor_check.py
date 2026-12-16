"""Evaluate fixed terrain contrasts on previously unscored Hongyeshan days."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_rainfall import DEM, basin_grid, metrics
from run_sensor_proxy_pilot import TRANSFORM
from run_terrain_geometry import TerrainFold, normalized, terrain_inputs
from terrain import Terrain


class ElevationFold(TerrainFold):
    def weights(self, method, params, keep, weight_version):
        if method == 'elevation_weight':
            distance = super().weights(*self.base, keep, weight_version)
            return normalized(np.log(distance) - params * self.design[:, keep, 1])
        return super().weights(method, params, keep, weight_version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('codis', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    protocol = (args.output / 'protocol.json').read_bytes()
    config = json.loads(protocol)
    target = config['target']
    xy = np.array([TRANSFORM.transform(target['longitude'], target['latitude'])])
    stations = pd.read_csv(args.baseline / 'source_station_inventory.csv').set_index('station')
    source_xy = stations[['x', 'y']].to_numpy()
    source = pd.read_csv(args.baseline / 'rain_analysis_mm.csv', index_col='date', parse_dates=True)[stations.index]
    fit_dates = pd.date_range(*config['training_period'])
    old_dates = pd.date_range(*config['previously_scored_period'])
    new_dates = pd.date_range(*config['new_period'])
    dates = old_dates.append(new_dates)
    assert dates.intersection(fit_dates).empty and target['code'] not in stations.station_id.to_numpy()

    path = args.codis / f"{target['code']}_{target['name']}_逐日_主要要素.csv"
    padding = pd.date_range(dates[0] - pd.Timedelta(days=1), dates[-1])
    series = pd.read_csv(path, parse_dates=['date'], index_col='date', usecols=['date', 'P_mm']).P_mm.reindex(padding)
    clean = series.where(series.ge(0))
    obs = clean.where(clean.shift().notna()).loc[dates].to_numpy()
    valid = np.isfinite(obs)
    terrain = Terrain(DEM, np.vstack([source_xy, xy, basin_grid()[0]]))
    geo, features = terrain_inputs(terrain, xy, source_xy)
    methods = {
        'distance': config['base'],
        'elevation_weight': ('elevation_weight', config['elevation_weight']),
        'binary_ridge': ('binary_ridge', config['ridge_weight']),
        'continuous_ridge': ('continuous_ridge', config['ridge_weight']),
        'twi_weight': ('local_radius', [config['base'][1][0], config['twi_weight'], config['base'][1][2]]),
        'idw': config['idw'],
        'kriging': config['kriging'],
    }
    periods = {
        'new_2017': dates.isin(new_dates),
        'earlier_all': dates.isin(old_dates),
        'earlier_same_season': dates.isin(old_dates) & ((dates.month < 5) | ((dates.month == 5) & (dates.day <= 19))),
    }
    results, contrasts, daily = [], [], []
    for network, removed in config['networks'].items():
        keep = np.flatnonzero(~stations.index.isin(removed))
        fold = ElevationFold(source.loc[fit_dates].to_numpy(), geo, keep, [0], features, config['base'])
        inputs = source.loc[dates].to_numpy()[:, keep]
        predictions = {
            name: fold.predict(*definition, daily_inputs=inputs)[:, 0]
            for name, definition in methods.items()
        }
        for name in ('distance', 'idw', 'kriging'):
            predictions[f'{name}_r1'] = fold.predict(*methods[name], 'R1', fixed=True, daily_inputs=inputs)[:, 0]
        assert all(np.isfinite(prediction[valid]).all() for prediction in predictions.values())
        daily.append(pd.DataFrame(
            {'network': network, 'date': dates[valid], 'observed': obs[valid],
             **{name: prediction[valid] for name, prediction in predictions.items()}}
        ))
        for period, window in periods.items():
            for rain_class, support in [('all', window), ('ge_50mm', window & (obs >= 50))]:
                scores = {name: metrics(obs, pred, support) for name, pred in predictions.items()}
                for name, score in scores.items():
                    results.append(dict(network=network, period=period, rain_class=rain_class, method=name, **score))
                for name, (added, base) in config['contrasts'].items():
                    a, b = scores[added], scores[base]
                    contrasts.append(dict(
                        network=network, period=period, rain_class=rain_class, factor=name, days=a['days'],
                        base_rmse=b['rmse'], added_rmse=a['rmse'], delta_rmse=a['rmse'] - b['rmse'],
                        base_rb=b['rb'], added_rb=a['rb'], delta_abs_rb=abs(a['rb']) - abs(b['rb']),
                    ))
    pd.DataFrame(results).to_csv(args.output / 'scores.csv', index=False)
    pd.DataFrame(contrasts).to_csv(args.output / 'paired_effects.csv', index=False)
    pd.concat(daily, ignore_index=True).to_csv(args.output / 'paired_daily.csv.gz', index=False)
    pd.DataFrame({
        'station': stations.index,
        'station_dem_elevation_m': geo[2][:, 0],
        'target_dem_elevation_m': geo[3][0, 0],
        'ridge_prominence_m': features[0][0],
        'twi_difference': geo[5][0],
    }).to_csv(args.output / 'geometry.csv', index=False)
    (args.output / 'execution.json').write_text(json.dumps({
        'protocol_sha256': hashlib.sha256(protocol).hexdigest(),
        'target_rain_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'fit_days': len(fit_dates),
        'observed_days': {period: int((mask & valid).sum()) for period, mask in periods.items()},
        'heavy_rain_days': {period: int((mask & valid & (obs >= 50)).sum()) for period, mask in periods.items()},
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
