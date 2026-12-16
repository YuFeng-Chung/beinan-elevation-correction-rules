"""Fit separate wet/dry distance parameters on source gauges and score development targets."""
from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_adaptive_distance import GeometryFold
from run_factor_exploration import SEASONS, diagnostics, format_network, station_metrics
from run_rainfall import DEM, basin_grid, score, spatial_data
from run_ridge_pilot import DATES, END, LAMBDAS, START, load_external
from terrain import Terrain


def tune(rain, geo, networks):
    models = {
        'fixed_exponential':[('TSWRT',(v,(1.,0.,0.,0.))) for v in LAMBDAS],
        'local_radius':[('local_radius',(v,0.,k)) for v,k in product((0.5,1.,2.,4.,6.,8.,12.,16.),(2,3,4))],
        'IDW':[('IDW',p) for p in (1,1.5,2,2.5,3,4)],
    }
    chosen, audit={},[]
    for season, dates in SEASONS.items():
        seasonal = rain[dates]
        fit_rows=[]
        for _,retained in networks:
            folds=[GeometryFold(seasonal,geo,retained[retained!=i],[i]) for i in retained]
            for family,options in models.items():
                for method,params in options:
                    prediction=[f.predict(method,params)[:,0] for f in folds]
                    rank,cov,_=score(seasonal[:,retained],prediction,folds)
                    fit_rows.append(dict(family=family,method=method,params=json.dumps(params),size=len(retained),
                                         rmse=rank[0],mae=rank[1],abs_rb=rank[2],coverage=cov))
        cols=['family','method','params']
        by_size=pd.DataFrame(fit_rows).groupby(cols+['size']).agg(
            rmse=('rmse','mean'),mae=('mae','mean'),abs_rb=('abs_rb','mean'),coverage=('coverage','min'))
        overall=by_size.groupby(level=cols).agg(rmse=('rmse','mean'),mae=('mae','mean'),
            abs_rb=('abs_rb','mean'),coverage=('coverage','min'),sizes=('rmse','size')).reset_index()
        rank=overall.query('coverage==1 and sizes==3').sort_values(['rmse','mae','abs_rb','params'])
        winners=rank.groupby('family').head(1)
        assert len(winners)==len(models)
        chosen[season]={r.family:(r.method,json.loads(r.params)) for r in winners.itertuples()}
        audit.extend(dict(row,season=season) for row in winners.to_dict('records'))
    return chosen, pd.DataFrame(audit)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_run',type=Path)
    parser.add_argument('adaptive_run',type=Path)
    args=parser.parse_args()
    out=args.adaptive_run
    initial=json.loads((out/'selected.json').read_text())
    stations=pd.read_csv(args.source_run/'source_station_inventory.csv').set_index('station')
    rain=pd.read_csv(args.source_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True).loc[START:END,stations.index]
    assert rain.index.equals(DATES)
    rain=rain.to_numpy()
    meta,observed=load_external()
    obs=observed[meta.index].to_numpy()
    xy=stations[['x','y']].to_numpy()
    targets=meta[['x','y']].to_numpy()
    networks=[(holes,np.flatnonzero(~stations.index.isin(holes)))
              for k in range(3) for holes in combinations(stations.index,k)]
    terrain=Terrain(DEM,np.vstack([xy,targets,basin_grid()[0]]))
    geo=spatial_data(terrain,targets,xy)
    selected, audit=tune(rain,spatial_data(terrain,xy,xy),networks)
    rows=[]
    for holes,retained in networks:
        fold=GeometryFold(rain,geo,retained,np.arange(len(meta)))
        estimates={m:fold.predict(*initial[m]) for m in ('fixed_exponential','local_radius','IDW','Kriging')}
        for season,dates in SEASONS.items():
            for model,(method,params) in selected[season].items():
                key=model+'__seasonal'
                if key not in estimates:
                    estimates[key]=np.full_like(estimates[model],np.nan)
                estimates[key][dates]=fold.predict(method,params,daily_inputs=rain[np.ix_(dates,retained)])
        rows.extend(station_metrics(meta,obs,estimates,format_network(holes),holes))
    frame=pd.DataFrame(rows)
    masks,_=diagnostics(frame,'fixed_exponential')
    for name, data in [('seasonal_source_selected.csv',audit),('seasonal_development_by_target.csv.gz',frame),
                       ('seasonal_development_high_by_mask.csv',masks)]:
        with (out/name).open('xb') as f:
            data.to_csv(f,index=False,compression='gzip' if name.endswith('.gz') else None)
    print(audit.round(4).to_string(index=False),flush=True)
    print(masks.query('stratum=="all" and network in ["全九站","霧鹿","向陽(2)","霧鹿+向陽(2)"]')
          [['network','model','rmse']].round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
