"""Test source-only rules for turning a fitted elevation multiplier on or off."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_adaptive_distance import GeometryFold
from run_locked_holdout import read_targets
from run_rainfall import DEM, basin_grid, metrics, spatial_data
from run_ridge_pilot import VALIDATION
from terrain import Terrain

FIT=('2017-01-01','2019-12-31')
LEARN=('2020-01-01','2021-12-31')
SOURCE_TEST=('2022-01-01','2023-06-30')
THRESHOLDS={
    'height_gap':(0,250,500,750,1000),
    'source_rain':(1,5,10,20,35,50),
    'source_disagreement':(.5,1.,1.5,2.),
}
METHODS=('local_radius','IDW','Kriging')
STRATEGIES=('R0','R1','half_R1','gate_depth1','gate_depth2')


def source_features(fold, inputs):
    valid=np.isfinite(inputs)
    highest=np.max(np.where(valid,fold.g[:,0],-np.inf),axis=1)
    gap=np.maximum(fold.t[None,:,0]-highest[:,None],0.)
    n_days,n_targets=len(inputs),len(fold.t)
    median=np.full((n_days,n_targets),np.nan)
    spread=median.copy()
    # COORDS determines nearest source ordering; masks select stations that reported on a day.
    for target,ordered in enumerate(np.argsort(fold.d,axis=1)):
        candidates=inputs[:,ordered]
        eligible=np.isfinite(candidates)
        retain=eligible & (np.cumsum(eligible,axis=1)<=3)
        proper=retain.sum(axis=1)>=2
        values=np.where(retain[proper],candidates[proper],np.nan)
        if len(values):
            median[proper,target]=np.nanmedian(values,axis=1)
            spread[proper,target]=(np.nanmax(values,axis=1)-np.nanmin(values,axis=1))/(1+np.nanmean(values,axis=1))
    return {k:v for k,v in zip(THRESHOLDS,(gap,median,spread))}


def frame_prediction(rain, fit_dates, dates, geometry, sources, targets, models, network, names, obs):
    fold=GeometryFold(rain.loc[fit_dates].to_numpy(),geometry,sources,targets)
    daily=rain.loc[dates].to_numpy()[:,sources]
    features=source_features(fold,daily)
    predictions={}
    for model,(method,param) in models.items():
        predictions[model+'_R0']=fold.predict(method,param,daily_inputs=daily)
        predictions[model+'_R1']=fold.predict(method,param,'R1',fixed=True,daily_inputs=daily)
    frames=[]
    for i,name in enumerate(names):
        data={'network':network,'date':dates,'target':name,'observed':obs[:,i]}
        data.update({k:v[:,i] for k,v in features.items()})
        data.update({k:v[:,i] for k,v in predictions.items()})
        f=pd.DataFrame(data)
        required=['observed',*THRESHOLDS,*predictions]
        f['paired']=np.isfinite(f[required]).all(axis=1)
        frames.append(f.loc[f.observed.notna()])
    return pd.concat(frames,ignore_index=True)


def leaf(index, gain):
    benefit=float(gain[index].sum())
    return {'use_R1':benefit>0,'rows':int(len(index)),'gain':max(benefit,0.)}


def fit_rule(frame,max_depth):
    use=frame[frame.paired].copy()
    redundancy=use.groupby(['network','target']).target.transform('size')
    e0=use.local_radius_R0-use.observed
    e1=use.local_radius_R1-use.observed
    gain=((e0**2-e1**2)/redundancy).to_numpy()
    groups=use.target.to_numpy()
    conditions={(f,float(t)):use[f].to_numpy()>t for f,ts in THRESHOLDS.items() for t in ts}
    def grow(index,depth):
        unsplit=leaf(index,gain)
        if depth==0:
            return unsplit
        best=None
        for (field,cut),condition in conditions.items():
            right=condition[index]
            left_idx,right_idx=index[~right],index[right]
            if min(len(left_idx),len(right_idx))<100:
                continue
            if min(len(np.unique(groups[left_idx])),len(np.unique(groups[right_idx])))<3:
                continue
            left,right_node=leaf(left_idx,gain),leaf(right_idx,gain)
            score=left['gain']+right_node['gain']
            if score <= unsplit['gain']+1e-10 or (best is not None and score<=best[0]):
                continue
            best=(score,field,cut,left_idx,right_idx)
        if best is None:
            return unsplit
        _,field,cut,left_idx,right_idx=best
        return dict(field=field,threshold=cut,low=grow(left_idx,depth-1),high=grow(right_idx,depth-1),
                    rows=int(len(index)))
    return grow(np.arange(len(use)),max_depth)


def rule_decisions(rule,frame):
    if 'use_R1' in rule:
        return np.full(len(frame),rule['use_R1'],dtype=bool)
    return np.where(frame[rule['field']].to_numpy()>rule['threshold'],
                    rule_decisions(rule['high'],frame),rule_decisions(rule['low'],frame))


def learning_records(rain, geo, stations, networks, models, excluded=None):
    fit=pd.date_range(*FIT)
    dates=pd.date_range(*LEARN)
    records=[]
    for case in networks:
        retained=stations.get_indexer(case['retained'])
        if excluded is not None:
            retained=retained[retained!=excluded]
        for target in retained:
            used=retained[retained!=target]
            f=frame_prediction(rain,fit,dates,geo,used,[target],models,case['network'],
                               [stations[target]],rain.iloc[:,[target]].loc[dates].to_numpy())
            records.append(f)
    table=pd.concat(records,ignore_index=True)
    assert excluded is None or stations[excluded] not in set(table.target)
    return table


def apply_strategies(table,rules):
    out=table.copy()
    for name,rule in rules.items():
        out[name+'_use_r1']=rule_decisions(rule,out)
    for method in METHODS:
        r0,r1=out[method+'_R0'],out[method+'_R1']
        out[method+'_half_R1']=(r0+r1)/2
        for name in rules:
            out[method+'_'+name]=np.where(out[name+'_use_r1'],r1,r0)
    return out


def summarize(rows, out, label):
    result=[]
    keys=['network','target']
    for (network,target),d in rows.groupby(keys,sort=False):
        observed=d.observed.to_numpy()
        for method,strategy in product(METHODS,STRATEGIES):
            pred=d[method+'_'+strategy].to_numpy()
            indices=d.paired.to_numpy()
            choice=(float(d.loc[indices,strategy+'_use_r1'].mean()) if strategy.startswith('gate')
                    else float(strategy=='R1') if strategy in ('R0','R1') else np.nan)
            result.append(dict(network=network,target=target,method=method,strategy=strategy,
                               r1_fraction=choice,coverage_full=np.isfinite(pred).mean(),
                               **metrics(observed,pred,indices)))
    station=pd.DataFrame(result)
    station['abs_rb']=station.rb.abs()
    station.to_csv(out/f'{label}_by_station.csv',index=False)
    per_network=station.groupby(['network','method','strategy'],as_index=False).agg(
        rmse=('rmse','mean'),abs_rb=('abs_rb','mean'),mae=('mae','mean'),
        coverage_min=('coverage_full','min'),n_targets=('rmse','count'),r1_fraction=('r1_fraction','mean'))
    per_network.to_csv(out/f'{label}_by_network.csv',index=False)
    rows.to_csv(out/f'{label}_daily.csv.gz',index=False)


def external_settings(out, data):
    period_sets={}
    for tag,path,key in [('early',data[0],'main_period'),('late',data[1],'scored_dates')]:
        proto=json.loads((path/'locked_protocol.json').read_text())
        targets=[dict(t,cohort=('out_of_basin_high' if t.get('role')=='outside_basin_replication'
                              else t.get('cohort','in_basin_high'))) for t in proto['targets']]
        period_sets[tag]=(pd.date_range(*proto[key]),targets)
    return period_sets


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source_run',type=Path)
    cli.add_argument('late_run',type=Path)
    cli.add_argument('early_run',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((args.late_run/'locked_protocol.json').read_text())
    source=pd.read_csv(args.source_run/'source_station_inventory.csv').set_index('station')
    rain=pd.read_csv(args.source_run/'rain_analysis_mm.csv',parse_dates=['date'],index_col='date')[source.index]
    networks=protocol['masks']
    models=protocol['models']
    xy=source[['x','y']].to_numpy()
    ext=[pd.read_csv(run/'target_inventory.csv')[['x','y']].to_numpy() for run in (args.early_run,args.late_run)]
    terrain=Terrain(DEM,np.vstack([xy,*ext,basin_grid()[0]]))
    internal_geo=spatial_data(terrain,xy,xy)
    outer_rows,outer_rules=[],{}
    calibration=pd.date_range(FIT[0],LEARN[1])
    assert pd.Timestamp(FIT[1])<pd.Timestamp(LEARN[0]) and calibration.max()<pd.Timestamp(SOURCE_TEST[0])
    test=pd.date_range(*SOURCE_TEST)
    for outer,name in enumerate(source.index):
        # Every inner rule-fitting example excludes the outer test gauge from both roles.
        learn=learning_records(rain,internal_geo,source.index,networks,{'local_radius':models['local_radius']},outer)
        rules={f'gate_depth{n}':fit_rule(learn,n) for n in (1,2)}
        outer_rules[name]=rules
        for network in networks:
            ix=source.index.get_indexer(network['retained'])
            # Score a mask only when the outer target is separate from its retained source list.
            ix=ix[ix!=outer]
            frame=frame_prediction(rain,calibration,test,internal_geo,ix,[outer],models,
                                   network['network'],[name],rain.iloc[:,[outer]].loc[test].to_numpy())
            outer_rows.append(apply_strategies(frame,rules))
        print(f'Finished outer source-station test: {name}',flush=True)
    source_df=pd.concat(outer_rows,ignore_index=True)
    summarize(source_df,out,'source_held_station_and_time')
    (out/'outer_rules.json').write_text(json.dumps(outer_rules,ensure_ascii=False,indent=2)+'\n')
    learn=learning_records(rain,internal_geo,source.index,networks,{'local_radius':models['local_radius']})
    rules={f'gate_depth{n}':fit_rule(learn,n) for n in (1,2)}
    run_plan=dict(calibration_for_historical_external=protocol['training_dates'],rule_learning_r1_fit=FIT,
        rule_learning_label_days=LEARN,held_source_test_dates=SOURCE_TEST,
        threshold_grid=THRESHOLDS,minimum_leaf_rows=100,minimum_leaf_target_gauges=3,rule=rules,
        external_application='Retrospective, already scored station dates; no new independent claim')
    (out/'external_rule.json').write_text(json.dumps(run_plan,ensure_ascii=False,indent=2)+'\n')
    for tag,(days,targets) in external_settings(out,(args.early_run,args.late_run)).items():
        meta,obs=read_targets({'targets':targets},days)
        loc=meta[['x','y']].to_numpy()
        geo=spatial_data(terrain,loc,xy)
        rows=[]
        for mask in networks:
            ix=source.index.get_indexer(mask['retained'])
            f=frame_prediction(rain,pd.date_range(*protocol['training_dates']),days,geo,ix,np.arange(len(loc)),
                               models,mask['network'],meta.station.tolist(),obs)
            rows.append(apply_strategies(f,rules))
        table=pd.concat(rows,ignore_index=True)
        summarize(table,out,f'external_{tag}_retrospective')
        print(f'Finished historical external period: {tag}',flush=True)


if __name__=='__main__':
    main()
