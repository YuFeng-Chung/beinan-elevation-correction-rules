"""Exploratory extension of the manuscript's lambda grid, using source LOSOCV only."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_rainfall import COEFFICIENTS, DEM, Fold, Terrain, basin_grid, read_validation, score, spatial_data

VALUES = (2, 2.5, 3, 4, 6, 8, 12, 16, 24)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('rain_run', type=Path)
    parser.add_argument('output', type=Path)
    opt = parser.parse_args()
    run = opt.rain_run
    station = pd.read_csv(run / 'source_station_inventory.csv')
    rain = pd.read_csv(run / 'rain_analysis_mm.csv', index_col='date')[station.station].to_numpy()
    comparison, _, _ = read_validation()
    xy = station[['x', 'y']].to_numpy()
    # Recreate the same DEM window as the original grid run.
    terrain = Terrain(DEM, np.vstack((xy, comparison[['x', 'y']].to_numpy(), basin_grid()[0])))
    geo = spatial_data(terrain, xy, xy)
    folds = [Fold(rain, geo, [j for j in range(len(xy)) if j != i], [i])
             for i in range(len(xy))]
    rows = []
    for version in ('R0', 'R1'):
        for lam in VALUES:
            for weights in COEFFICIENTS:
                pred = [fold.predict('TSWRT', (lam, weights), version)[:, 0] for fold in folds]
                rank, coverage, sites = score(rain, pred, folds)
                rows.append(dict(version=version, lambda_=lam, with_terrain=any(weights[1:]),
                                 distance=weights[0], elevation=weights[1], ridge=weights[2], twi=weights[3],
                                 srmse=rank[0], smae=rank[1], sarb=rank[2], min_coverage=coverage,
                                 station_rmse=json.dumps([item['rmse'] for item in sites])))
    table = pd.DataFrame(rows)
    with opt.output.open('x') as file:
        table.to_csv(file, index=False)
    ranked = table.query('min_coverage == 1').sort_values(['srmse', 'smae', 'sarb'])
    cols = ['version', 'with_terrain', 'lambda_', 'distance','elevation','ridge','twi','srmse','smae','sarb']
    print(ranked.groupby(['version', 'with_terrain']).head(1)[cols].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
