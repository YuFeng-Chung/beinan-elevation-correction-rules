"""Fit shrinkage on source folds and compare against the conditional R1 switch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from run_conditional_multiplier import METHODS, learning_records
from run_rainfall import DEM, basin_grid, metrics, spatial_data
from terrain import Terrain

RANGES=('source_held_station_and_time','external_early_retrospective','external_late_retrospective')


def select_amount(y,difference,weight):
    energy=float(np.dot(weight,difference**2))
    return float(np.clip(np.dot(weight,y*difference)/energy,0,1)) if energy>0 else 0.


def rules(rows):
    clean=rows[rows.paired].copy()
    weight=1/clean.groupby(['network','target']).target.transform('size').to_numpy()
    y=(clean.observed-clean.local_radius_R0).to_numpy()
    diff=(clean.local_radius_R1-clean.local_radius_R0).to_numpy()
    global_alpha=select_amount(y,diff,weight)
    strata={}
    for above,strong in product((False,True),repeat=2):
        inside=(clean.height_gap.gt(0).to_numpy()==above)&(clean.source_rain.ge(20).to_numpy()==strong)
        enough=inside.sum()>=100 and clean.target[inside].nunique()>=3
        rate=select_amount(y[inside],diff[inside],weight[inside]) if enough else global_alpha
        strata[f'{int(above)}{int(strong)}']=dict(alpha=rate,rows=int(inside.sum()),
                                                 target_count=int(clean.target[inside].nunique()))
    return dict(global_alpha=global_alpha,strata=strata)


def apply_rule(frame, rule):
    out=frame.copy()
    classes=(frame.height_gap.gt(0).astype(int).astype(str)+frame.source_rain.ge(20).astype(int).astype(str))
    out['alpha_global']=rule['global_alpha']
    out['alpha_stratified']=classes.map({k:v['alpha'] for k,v in rule['strata'].items()})
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source_run',type=Path)
    cli.add_argument('late_run',type=Path)
    cli.add_argument('gating_run',type=Path)
    args=cli.parse_args()
    out=args.gating_run
    assert not (out/'shrinkage_rules.json').exists()
    locked=json.loads((args.late_run/'locked_protocol.json').read_text())
    station=pd.read_csv(args.source_run/'source_station_inventory.csv').set_index('station')
    source=pd.read_csv(args.source_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True)[station.index]
    xy=station[['x','y']].to_numpy()
    terrain=Terrain(DEM,np.vstack([xy,basin_grid()[0]]))
    geo=spatial_data(terrain,xy,xy)
    model={'local_radius':locked['models']['local_radius']}
    outer={name:rules(learning_records(source,geo,station.index,locked['masks'],model,index))
           for index,name in enumerate(station.index)}
    global_rule=rules(learning_records(source,geo,station.index,locked['masks'],model))
    (out/'shrinkage_rules.json').write_text(json.dumps(dict(outer=outer,external=global_rule,
        strata='Target above current source maximum × median nearest source rain >= 20 mm',
        fit='Least squares blend in [0,1], weights equal across network–target pairs; uses the same inner training data as the gate'),ensure_ascii=False,indent=2)+'\n')
    for label in RANGES:
        data=pd.read_csv(out/f'{label}_daily.csv.gz')
        if label.startswith('source'):
            data=pd.concat([apply_rule(g,outer[name]) for name,g in data.groupby('target',sort=False)],ignore_index=True)
        else:
            data=apply_rule(data,global_rule)
        scores=[]
        for (network,target),g in data.groupby(['network','target'],sort=False):
            for m,policy in product(METHODS,['R0','R1','half_R1','gate_depth1','gate_depth2','alpha_global','alpha_stratified']):
                pred=g[m+'_'+policy] if not policy.startswith('alpha') else (
                     g[m+'_R0']+g[policy]*(g[m+'_R1']-g[m+'_R0']))
                report=metrics(g.observed.to_numpy(),pred.to_numpy(),g.paired.to_numpy(dtype=bool))
                scores.append(dict(network=network,target=target,method=m,policy=policy,
                                   coverage_full=float(pred.notna().mean()),**report))
        table=pd.DataFrame(scores)
        table.to_csv(out/f'{label}_with_shrinkage_by_station.csv',index=False)
        print(label,table.assign(abs_rb=table.rb.abs()).groupby(['method','policy'])[['rmse','abs_rb']].mean().round(4).to_string(),flush=True)


if __name__=='__main__':
    main()
