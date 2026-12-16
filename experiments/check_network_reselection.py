"""Refit distance concentration per network using only its retained source gauges."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_factor_exploration import diagnostics, format_network, station_metrics
from run_rainfall import DEM, Fold, basin_grid, score, spatial_data
from run_ridge_pilot import DATES, END, LAMBDAS, START, load_external
from terrain import Terrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rain_run', type=Path)
    parser.add_argument('exploration_run', type=Path)
    opt = parser.parse_args()
    out = opt.exploration_run
    chosen = json.loads((out/'selected.json').read_text())
    stations = pd.read_csv(opt.rain_run/'source_station_inventory.csv').set_index('station')
    source = pd.read_csv(opt.rain_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True).loc[START:END,stations.index]
    assert source.index.equals(DATES)
    rain = source.to_numpy()
    meta, observed = load_external()
    obs = observed[meta.index].to_numpy()
    xy = stations[['x','y']].to_numpy()
    targets = meta[['x','y']].to_numpy()
    terrain = Terrain(DEM,np.vstack([xy,targets,basin_grid()[0]]))
    source_geo = spatial_data(terrain,xy,xy)
    target_geo = spatial_data(terrain,targets,xy)
    pool = {
        'distance': [('TSWRT',(lam,(1.,0.,0.,0.))) for lam in LAMBDAS],
        'distance+twi': [('TSWRT',(lam,chosen['distance+twi'][1][1])) for lam in LAMBDAS],
        'IDW': [('IDW',p) for p in (1,1.5,2,2.5,3,4)],
        'Kriging': [('OK',v) for v in ('sphere','exponential')],
    }
    rows, candidates = [], []
    for removed in [c for k in range(3) for c in combinations(stations.index,k)]:
        name=format_network(removed)
        retained=np.flatnonzero(~stations.index.isin(removed))
        subfolds=[Fold(rain,source_geo,retained[retained!=gauge],[gauge]) for gauge in retained]
        external=Fold(rain,target_geo,retained,np.arange(len(meta)))
        pred={}
        for label, options in pool.items():
            scored=[]
            for method,param in options:
                predictions=[f.predict(method,param)[:,0] for f in subfolds]
                rank,cover,_=score(rain[:,retained],predictions,subfolds)
                if cover==1 and np.isfinite(rank[0]):
                    scored.append((tuple(np.nan_to_num(rank,nan=np.inf)),method,param))
            rank,method,param=min(scored)
            candidates.append(dict(network=name,model=label,retained=len(retained),
                                   selected=json.dumps(param),source_rmse=rank[0]))
            pred[label+'__reselected']=external.predict(method,param)
            pred[label+'__global']=external.predict(*chosen[label])
        rows.extend(station_metrics(meta,obs,pred,name,removed))
    table=pd.DataFrame(rows)
    masks,groups=diagnostics(table,'distance__global')
    for name,data in [('network_reselection_settings.csv',pd.DataFrame(candidates)),
                      ('network_reselection_by_target.csv.gz',table),
                      ('network_reselection_high_by_mask.csv',masks),
                      ('network_reselection_high_by_configuration.csv',groups)]:
        if name.endswith('.gz'):
            assert not (out/name).exists()
            data.to_csv(out/name,index=False)
        else:
            with (out/name).open('x') as file:
                data.to_csv(file,index=False)
    print(masks.query('network in ["霧鹿","向陽(2)","霧鹿+向陽(2)"] and stratum=="all"')
          [['network','model','rmse']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
