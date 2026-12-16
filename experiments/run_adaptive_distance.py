"""Explore distance weights that adapt to the gauge geometry without target rainfall."""
from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_factor_exploration import diagnostics, format_network, station_metrics
from run_rainfall import DEM, Fold, basin_grid, score, spatial_data
from run_ridge_pilot import DATES, END, LAMBDAS, START, load_external
from terrain import Terrain


def normalized(logits):
    soft = np.exp(logits - logits.max(axis=1, keepdims=True))
    return soft / soft.sum(axis=1, keepdims=True)


class GeometryFold(Fold):
    def weights(self, method, params, keep, weight_version):
        if method not in ('local_radius', 'effective_count'):
            return super().weights(method,params,keep,weight_version)
        distance = self.d[:,keep]
        centered = distance - distance.min(axis=1,keepdims=True)
        value, penalty = params[:2]
        if method == 'local_radius':
            k = min(params[2],distance.shape[1])
            radius = np.partition(distance,k-1,axis=1)[:,k-1,None]
            logits = -value * centered / np.maximum(radius,1.)
        else:
            # Fit distance concentration from geometry alone. N_eff falls as it increases.
            scaled = centered / np.maximum(distance.max(axis=1,keepdims=True),1.)
            wanted = min(value,distance.shape[1])
            lower = np.zeros((len(distance),1))
            upper = np.full_like(lower,2. ** 12)
            for _ in range(24):
                mid = (upper+lower)/2
                w = normalized(-mid*scaled)
                more_concentrated = 1/np.sum(w*w,axis=1,keepdims=True) > wanted
                lower = np.where(more_concentrated,mid,lower)
                upper = np.where(more_concentrated,upper,mid)
            logits = -((upper+lower)/2)*scaled
        # The distance logits are identical in the paired models. Only the TWI term changes.
        if penalty:
            logits = logits - penalty*self.design[:,keep,3]
        return normalized(logits)


def select(rain, geo, networks, output):
    candidates = {
        'fixed_exponential': [('TSWRT',(lam,(1.,0.,0.,0.))) for lam in LAMBDAS],
        'local_radius': [('local_radius',(value,0.,k))
                         for value,k in product((0.5,1.,2.,4.,6.,8.,12.,16.),(2,3,4))],
        'effective_count': [('effective_count',(q,0.)) for q in (1.25,1.5,1.75,2.,2.5,3.,4.)],
        'IDW': [('IDW',p) for p in (1,1.5,2,2.5,3,4)],
        'Kriging': [('OK',v) for v in ('sphere','exponential')],
    }
    all_trials=[]
    for idx,(removed,used) in enumerate(networks,1):
        folds=[GeometryFold(rain,geo,used[used!=i],[i]) for i in used]
        for family,options in candidates.items():
            for method,param in options:
                preds=[fold.predict(method,param)[:,0] for fold in folds]
                rank,coverage,_=score(rain[:,used],preds,folds)
                all_trials.append(dict(network=format_network(removed),retained=len(used),family=family,
                                       method=method,param=json.dumps(param),rmse=rank[0],mae=rank[1],
                                       abs_rb=rank[2],minimum_coverage=coverage))
        if idx % 10 == 0:
            print(f'Source-station tuning progress: {idx}/{len(networks)} networks',flush=True)
    table=pd.DataFrame(all_trials)
    table.to_csv(output/'source_tuning_by_network.csv',index=False)
    keys=['family','method','param']
    per_size=table.groupby(keys+['retained'],as_index=False).agg(rmse=('rmse','mean'),mae=('mae','mean'),
                abs_rb=('abs_rb','mean'),minimum_coverage=('minimum_coverage','min'),networks=('network','size'))
    aggregate=per_size.groupby(keys,as_index=False).agg(rmse=('rmse','mean'),mae=('mae','mean'),
                      abs_rb=('abs_rb','mean'),minimum_coverage=('minimum_coverage','min'),sizes=('retained','size'))
    aggregate.to_csv(output/'source_tuning_macro.csv',index=False)
    eligible=aggregate[aggregate.sizes.eq(3) & aggregate.minimum_coverage.eq(1) & aggregate.rmse.notna()]
    winners=eligible.sort_values(['rmse','mae','abs_rb','param']).groupby('family',as_index=False).head(1)
    assert len(winners)==len(candidates)
    winners.to_csv(output/'source_selected.csv',index=False)
    selected={row.family:(row.method,json.loads(row.param)) for row in winners.itertuples()}
    for name in ['local_radius','effective_count']:
        method,param=selected[name]
        selected[name+'+twi']=(method,[param[0],0.5,*param[2:]])
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    station=pd.read_csv(args.source_run/'source_station_inventory.csv').set_index('station')
    rain=pd.read_csv(args.source_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True).loc[START:END,station.index]
    assert rain.index.equals(DATES)
    rain=rain.to_numpy()
    meta,observed=load_external()
    obs=observed[meta.index].to_numpy()
    xy=station[['x','y']].to_numpy()
    targets=meta[['x','y']].to_numpy()
    net=[(removed,np.flatnonzero(~station.index.isin(removed)))
         for k in range(3) for removed in combinations(station.index,k)]
    print('Preparing source-fold geometry',flush=True)
    terrain=Terrain(DEM,np.vstack([xy,targets,basin_grid()[0]]))
    source_geo=spatial_data(terrain,xy,xy)
    target_geo=spatial_data(terrain,targets,xy)
    chosen=select(rain,source_geo,net,out)
    (out/'selected.json').write_text(json.dumps(chosen,ensure_ascii=False,indent=2)+'\n')
    print('Scoring retained development targets with fixed selected rules',flush=True)
    rows, weights=[],[]
    for removed,retained in net:
        fold=GeometryFold(rain,target_geo,retained,np.arange(len(meta)))
        estimates={}
        for fam,(method,param) in chosen.items():
            pred,w=fold.predict(method,param,return_weights=True)
            estimates[fam]=pred
            if method!='OK':
                available=np.isfinite(pred)
                np.testing.assert_allclose(w[available].sum(axis=-1),1.,atol=1e-12)
                for target_i,target in enumerate(meta.index):
                    days=available[:,target_i] & np.isfinite(obs[:,target_i])
                    if days.any():
                        values=1/np.sum(w[days,target_i]**2,axis=1)
                        weights.append(dict(network=format_network(removed),target=target,model=fam,
                                            median_effective_sources=np.median(values)))
        rows.extend(station_metrics(meta,obs,estimates,format_network(removed),removed))
    frame=pd.DataFrame(rows)
    by_mask,groups=diagnostics(frame,'fixed_exponential')
    for key in ['local_radius','effective_count']:
        lookup=by_mask[by_mask.model.eq(key)].set_index(['network','stratum']).rmse
        use=by_mask.model.eq(key+'+twi')
        index=pd.MultiIndex.from_frame(by_mask.loc[use,['network','stratum']])
        by_mask.loc[use,'delta_rmse_vs_same_distance_kernel']=by_mask.loc[use,'rmse']-lookup.reindex(index).to_numpy()
    frame.to_csv(out/'development_by_target.csv.gz',index=False)
    by_mask.to_csv(out/'development_high_by_mask.csv',index=False)
    groups.to_csv(out/'development_high_by_configuration.csv',index=False)
    pd.DataFrame(weights).to_csv(out/'effective_source_counts.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(
        dates=[str(START.date()),str(END.date())], source_sizes=[7,8,9], network_configurations=len(net),
        source_selection='Equal mean of network sizes; networks equal within source size; LOSOCV station-equal RMSE',
        target_assessment='Exploratory, previously scored data',
        twi_penalty='0.5 times normalized TWI difference, added to the unchanged distance logit',
        same_day_predictors='Coordinates and rainfall availability of retained sources only',
    ),ensure_ascii=False,indent=2)+'\n')
    print(by_mask.query('stratum=="all" and network in ["全九站","霧鹿","向陽(2)","霧鹿+向陽(2)"]')
          [['network','model','rmse','delta_rmse_vs_anchor','delta_rmse_vs_same_distance_kernel']]
          .round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
