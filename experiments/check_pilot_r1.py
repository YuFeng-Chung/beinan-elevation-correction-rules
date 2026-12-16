"""Compare R0 and R1 on the ridge pilot dates with R0 model weights held fixed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_rainfall import DEM, Fold, basin_grid, metrics, spatial_data
from run_ridge_pilot import DATES, END, START, load_external
from terrain import Terrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior_rain_run', type=Path)
    parser.add_argument('pilot_run', type=Path)
    args = parser.parse_args()
    base = args.prior_rain_run
    output = args.pilot_run
    assert not (output / 'r1_decision_table.csv').exists()
    choices = json.loads((output / 'selected.json').read_text())
    masks = pd.read_csv(output / 'source_masks.csv')
    stations = pd.read_csv(base / 'source_station_inventory.csv').set_index('station')
    rain = pd.read_csv(base / 'rain_analysis_mm.csv', index_col='date', parse_dates=True)
    source = rain.loc[START:END, stations.index]
    assert source.index.equals(DATES)
    high_stations, observed = load_external()
    high_stations = high_stations[high_stations['海拔_m'] >= 1000]
    verified = pd.read_csv(output / 'daily_predictions.csv.gz')
    inside = high_stations['在流域內'].str.startswith('是').to_numpy()
    xy = stations[['x', 'y']].to_numpy()
    targets = high_stations[['x', 'y']].to_numpy()
    terrain = Terrain(DEM, np.vstack((xy, targets, basin_grid()[0])))
    geo = spatial_data(terrain, targets, xy)
    rows = []
    for mask in masks.itertuples():
        kept = stations.index.get_indexer(json.loads(mask.retained))
        assert np.all(kept >= 0)
        fold = Fold(source.to_numpy(), geo, kept, np.arange(len(targets)))
        preds = {(name, version): fold.predict(method, option, version, fixed=True)
                 for name, (method, option) in choices.items() for version in ('R0','R1')}
        shared = np.logical_and.reduce([np.isfinite(value) for value in preds.values()])
        for idx, station in enumerate(high_stations.index):
            obs = observed[station].to_numpy()
            dates = np.isfinite(obs)
            saved = verified[verified.target.eq(station) & verified.removed_station.eq(mask.removed_station)]
            assert np.array_equal(saved.date.to_numpy(), DATES[dates].strftime('%Y-%m-%d').to_numpy())
            for name in choices:
                np.testing.assert_allclose(preds[name, 'R0'][dates, idx], saved[name], rtol=1e-10, atol=1e-12)
                r0 = metrics(obs, preds[name, 'R0'][:, idx], shared[:, idx])
                r1 = metrics(obs, preds[name, 'R1'][:, idx], shared[:, idx])
                coverage = metrics(obs, preds[name, 'R1'][:, idx], dates)['coverage']
                rows.append(dict(removed_station=mask.removed_station, target=station, in_basin=inside[idx], model=name,
                                 shared_days=r1['days'], r1_coverage=coverage,
                                 r0_rmse=r0['rmse'], r1_rmse=r1['rmse'], delta_rmse=r1['rmse']-r0['rmse'],
                                 r0_bias=r0['rb'], r1_bias=r1['rb'], delta_abs_bias=abs(r1['rb'])-abs(r0['rb'])))
    results = pd.DataFrame(rows)
    main_columns = ['r0_rmse', 'r1_rmse', 'delta_rmse', 'delta_abs_bias', 'r1_coverage']
    for version in ('r0','r1'):
        results[f'{version}_abs_bias'] = results[f'{version}_bias'].abs()
        main_columns.append(f'{version}_abs_bias')
    summaries = results.groupby(['removed_station','in_basin','model'], as_index=False)[main_columns].mean()
    results.to_csv(output / 'r1_station_metrics.csv', index=False)
    summaries.to_csv(output / 'r1_decision_table.csv', index=False)
    print(summaries.query('in_basin and removed_station in ["全九站","向陽(2)","霧鹿"] and model != "ridge_same_lambda"')
          .round(3).to_string(index=False))


if __name__ == '__main__':
    main()
