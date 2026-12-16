"""Compare the distance and TWI kernels at the same lambda on explored dates."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_factor_exploration import diagnostics, station_metrics
from run_rainfall import DEM, Fold, basin_grid, spatial_data
from run_ridge_pilot import DATES, END, START, load_external
from terrain import Terrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rain_run', type=Path)
    parser.add_argument('exploration_run', type=Path)
    opt = parser.parse_args()
    out = opt.exploration_run
    with (out/'selected.json').open() as handle:
        chosen = json.load(handle)
    lambdas = sorted({chosen['distance'][1][0], chosen['distance+twi'][1][0]})
    networks = [(),('向陽(2)',),('霧鹿',),('霧鹿','向陽(2)')]
    stations = pd.read_csv(opt.rain_run/'source_station_inventory.csv').set_index('station')
    xy = stations[['x','y']].to_numpy()
    predictand = pd.read_csv(opt.rain_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True).loc[START:END,stations.index]
    assert predictand.index.equals(DATES)
    meta, observations = load_external()
    loc = meta[['x','y']].to_numpy()
    terrain = Terrain(DEM,np.vstack([xy,loc,basin_grid()[0]]))
    geometry = spatial_data(terrain,loc,xy)
    rows = []
    for removed in networks:
        sources = np.flatnonzero(~stations.index.isin(removed))
        targets = np.arange(len(meta))
        block = Fold(predictand.to_numpy(), geometry, sources, targets)
        point = Fold(predictand.to_numpy(), geometry, sources, targets, point=True)
        for lam in lambdas:
            pred = {name:block.predict(*chosen[name]) for name in ['IDW','Kriging']}
            params = [lam, chosen['distance+twi'][1][1]]
            pred['distance'] = block.predict('TSWRT',[lam,[1,0,0,0]])
            pred['distance+twi'] = block.predict('TSWRT',params)
            pred['twi_point'] = point.predict('TSWRT',params)
            pred['distance+ridge+twi'] = block.predict('TSWRT',[lam,chosen['distance+ridge+twi'][1][1]])
            results = station_metrics(meta,observations.to_numpy(),pred,'+'.join(removed) or '全九站',removed)
            rows.extend(dict(row,lambda_=lam) for row in results)
    tables = pd.DataFrame(rows)
    contrast = []
    for lam, batch in tables.groupby('lambda_'):
        m,_ = diagnostics(batch,'distance')
        m['lambda_'] = lam
        contrast.append(m)
    for name, data in [('twi_matched_lambda_by_target.csv',tables),
                       ('twi_matched_lambda_in_basin_high.csv',pd.concat(contrast,ignore_index=True))]:
        with (out/name).open('x') as file:
            data.to_csv(file,index=False)
    print(pd.concat(contrast).query('network=="霧鹿" and stratum=="all"')
          [['model','lambda_','rmse','delta_rmse_vs_anchor']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
