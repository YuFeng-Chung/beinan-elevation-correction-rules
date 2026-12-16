"""Validate the fixed elevation multiplier on WRA yearbook rainfall."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_adaptive_distance import GeometryFold
from run_rainfall import DEM, basin_grid, metrics, read_rain, spatial_data
from run_sensor_proxy_pilot import TRANSFORM
from terrain import Terrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('codis', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    lock = (args.output / 'protocol.json').read_bytes()
    config = json.loads(lock)
    dates = pd.date_range(*config['period'])
    calibration = pd.date_range(*config['calibration'])
    assert dates.intersection(calibration).empty
    stations = pd.read_csv(args.baseline / 'source_station_inventory.csv').set_index('station')
    historical = pd.read_csv(args.baseline / 'rain_analysis_mm.csv', index_col='date', parse_dates=True)
    reference_year = config['reference_year']
    reference = pd.read_csv(args.output / f'wra_{reference_year}_daily.csv', index_col='date', parse_dates=True)
    known, _ = read_rain()
    assert reference.columns.equals(stations.index)
    np.testing.assert_allclose(reference, known.loc[reference.index, reference.columns].to_numpy(), atol=1e-9)

    inputs = pd.read_csv(args.output / f'wra_{dates.year[0]}_daily.csv', index_col='date', parse_dates=True)
    assert inputs.index.equals(dates) and inputs.columns.equals(stations.index)
    inventory = pd.read_csv(args.codis.parent / '測站清單_CODiS_流域內及5km.csv').set_index('站號')
    targets = inventory.loc[list(config['targets'])].copy()
    assert targets['站名'].to_dict() == config['targets']
    targets['x'], targets['y'] = TRANSFORM.transform(targets['經度'].to_numpy(), targets['緯度'].to_numpy())
    padding = pd.date_range(dates[0] - pd.Timedelta(days=1), dates[-1])
    observations = []
    for code, station in config['targets'].items():
        path = args.codis / f'{code}_{station}_逐日_主要要素.csv'
        series = pd.read_csv(path, index_col='date', parse_dates=True, usecols=['date','P_mm']).P_mm.reindex(padding)
        clean = series.where(series.ge(0))
        observations.append(clean.where(clean.shift().notna()).loc[dates].to_numpy())
    observed = np.column_stack(observations)
    source_xy, target_xy = stations[['x','y']].to_numpy(), targets[['x','y']].to_numpy()
    terrain = Terrain(DEM, np.vstack([source_xy, target_xy, basin_grid()[0]]))
    geo = spatial_data(terrain, target_xy, source_xy)
    fit = historical.loc[calibration, stations.index].to_numpy()
    rows, frames = [], []
    for network, removed in config['networks'].items():
        keep = np.flatnonzero(~stations.index.isin(removed))
        fold = GeometryFold(fit, geo, keep, np.arange(len(targets)))
        for name, model in config['models'].items():
            r0 = fold.predict(*model, daily_inputs=inputs.to_numpy()[:, keep])
            r1 = fold.predict(*model, 'R1', fixed=True, daily_inputs=inputs.to_numpy()[:, keep])
            for i, station in enumerate(targets['站名']):
                obs, base, adjusted = observed[:, i], r0[:, i], r1[:, i]
                valid = np.isfinite(obs)
                assert np.isfinite(base[valid]).all() and np.isfinite(adjusted[valid]).all()
                frames.append(pd.DataFrame(dict(network=network, method=name, target=station, date=dates[valid],
                                                observed=obs[valid], r0=base[valid], r1=adjusted[valid])))
                for stratum, mask in [('all', valid), ('heavy', valid & (obs >= config['rain_threshold_mm']))]:
                    a, b = metrics(obs, base, mask), metrics(obs, adjusted, mask)
                    rows.append(dict(network=network, method=name, target=station, stratum=stratum, days=a['days'],
                                     r0_rmse=a['rmse'], r1_rmse=b['rmse'], delta_rmse=b['rmse']-a['rmse'],
                                     r0_rb=a['rb'], r1_rb=b['rb'], delta_abs_rb=abs(b['rb'])-abs(a['rb'])))
    pd.DataFrame(rows).to_csv(args.output / 'paired_effects.csv', index=False)
    pd.concat(frames, ignore_index=True).to_csv(args.output / 'paired_daily.csv.gz', index=False)
    (args.output / 'execution.json').write_text(json.dumps({
        'protocol_sha256': hashlib.sha256(lock).hexdigest(),
        'reference_values_matching_original_workbook': int(reference.size),
        'calibration_days': len(calibration),
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
