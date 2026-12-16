"""Diagnose high-elevation coverage and test source-bounded R1 on development days."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_adaptive_distance import GeometryFold
from run_factor_exploration import format_network, group_label, rain_pair_slope
from run_rainfall import DEM, basin_grid, metrics, spatial_data
from run_ridge_pilot import DATES, END, START, load_external
from terrain import Terrain

XIANGYANG = '向陽(2)'
MODELS = ('local_radius','IDW','Kriging')


def height_bounds(rain, elevation):
    support = np.isfinite(rain)
    lower = np.min(np.where(support, elevation, np.inf),axis=1)
    upper = np.max(np.where(support, elevation, -np.inf),axis=1)
    accepted = support.sum(axis=1) >= 2
    return np.where(accepted,lower,np.nan), np.where(accepted,upper,np.nan)


def annotate(frame, lower, upper, target_z):
    frame['source_min_m']=lower
    frame['source_max_m']=upper
    frame['target_dem_m']=target_z
    gap=target_z-upper
    frame['above_max_m']=np.maximum(gap,0)
    frame['height_class']=np.select(
        [~np.isfinite(upper),target_z<lower,gap>500,gap>0],
        ['no_support','below_min','above_500','above_to_500'],default='within')
    return frame


def summarize(frame, keys, names):
    rows=[]
    for fields,group in frame.groupby(keys,sort=False):
        data=dict(zip(keys,fields))
        obs=group.observed.to_numpy()
        forecasts=group[list(names)].to_numpy()
        shared = np.isfinite(forecasts).all(axis=1)
        for name,predicted in zip(names,forecasts.T):
            rows.append(dict(data,model=name,**metrics(obs,predicted,shared),
                             full_coverage=np.isfinite(predicted).mean()))
    return pd.DataFrame(rows)


def development(rain, sites, xy, target_xy, terrain, meta, obs, models):
    spatial=spatial_data(terrain,target_xy,xy)
    forecasts=[]
    for removed in [x for k in range(3) for x in combinations(sites,k)]:
        mask=np.flatnonzero(~sites.isin(removed))
        geo=GeometryFold(rain,spatial,mask,np.arange(len(meta)))
        minimum,maximum=height_bounds(geo.rain,geo.g[:,0])
        target_z=geo.t[:,0]
        bounded=np.minimum(np.maximum(target_z,minimum[:,None]),maximum[:,None])
        slope,n_pairs=rain_pair_slope(geo.rain,geo.g[:,0],np.ones(len(rain),dtype=bool),365,False)
        multiplier=np.exp(slope*(bounded-target_z)/1000)
        fitted={}
        for name in MODELS:
            method,parameter=models[name]
            r0=geo.predict(method,parameter)
            r1=geo.predict(method,parameter,'R1',fixed=True)
            limited=r1*multiplier
            inside=bounded==target_z
            np.testing.assert_allclose(limited[inside],r1[inside],rtol=0,atol=0)
            fitted[f'{name}_R0']=r0
            fitted[f'{name}_R1']=r1
            fitted[f'{name}_bounded']=limited
        for i,(name,meta_row) in enumerate(meta.iterrows()):
            observed=obs[name].to_numpy()
            valid=np.isfinite(observed)
            frame=pd.DataFrame(dict(network=format_network(removed),n_sources=len(mask),configuration=group_label(removed),
                                    target=name,in_basin=meta_row['在流域內'].startswith('是'),date=DATES[valid],
                                    observed=observed[valid],slope_log_per_km=slope,fitted_pairs=n_pairs))
            annotate(frame,minimum[valid],maximum[valid],target_z[i])
            for key,array in fitted.items():
                frame[key]=array[valid,i]
            forecasts.append(frame)
    return pd.concat(forecasts,ignore_index=True)


def saved_holdout(rain, sites, source_z, meta, target_z, prior):
    protocol=json.loads((prior/'locked_protocol.json').read_text())
    data=pd.read_csv(prior/'daily_holdout_predictions.csv.gz',parse_dates=['date'])
    data=data[data.matched].copy()
    target_map=dict(zip(meta.station,target_z))
    pieces=[]
    for mask in protocol['station_networks']:
        retained=mask['retained']
        ix=sites.get_indexer(retained)
        assert len(retained)==len(set(retained)) and np.all(ix>=0)
        raw=rain[retained]
        minimum,maximum=height_bounds(raw.to_numpy(),source_z[ix])
        bounds=pd.DataFrame(dict(minimum=minimum,maximum=maximum),index=raw.index)
        part=data[data.network.eq(mask['removed_station'])].copy()
        paired=bounds.loc[part.date]
        annotate(part,paired.minimum.to_numpy(),paired.maximum.to_numpy(),part.target.map(target_map).to_numpy())
        part['n_sources']=len(retained)
        part['configuration']=group_label([g for g in sites if g not in retained])
        part['in_basin']=part.target.map(meta.set_index('station').cohort).eq('in_basin_high')
        pieces.append(part)
    return pd.concat(pieces,ignore_index=True)


def matched_return(frame,names):
    eight=frame[frame.n_sources.eq(8)].copy()
    yes=eight[eight.network.eq(XIANGYANG)]
    no=eight[eight.configuration.eq('both_retained')]
    result=[]
    for network,rows in no.groupby('network',sort=False):
        common=yes.merge(rows,on=['target','date','in_basin','observed'],suffixes=('_missing','_return'),validate='one_to_one')
        for (target,inside),group in common.groupby(['target','in_basin'],sort=False):
            obs=group.observed.to_numpy()
            for name in names:
                a,b=group[f'{name}_missing'].to_numpy(),group[f'{name}_return'].to_numpy()
                keep=np.isfinite(a)&np.isfinite(b)
                v=metrics(obs,a,keep)
                w=metrics(obs,b,keep)
                result.append(dict(removed_instead_of_xiangyang=network,target=target,in_basin=inside,model=name,
                                   days=v['days'],rmse_missing_xiangyang=v['rmse'],rmse_return_xiangyang=w['rmse'],
                                   delta_rmse_return_minus_missing=w['rmse']-v['rmse'],
                                   missing_above_max_days=int((keep&(group.above_max_m_missing>0)).sum()),
                                   return_above_max_days=int((keep&(group.above_max_m_return>0)).sum())))
    return pd.DataFrame(result)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source_run',type=Path)
    cli.add_argument('adaptive_run',type=Path)
    cli.add_argument('locked_run',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    sources=pd.read_csv(args.source_run/'source_station_inventory.csv').set_index('station')
    rain=pd.read_csv(args.source_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True)[sources.index]
    models=json.loads((args.adaptive_run/'selected.json').read_text())
    all_meta,obs=load_external()
    meta=all_meta[all_meta['海拔_m']>=1000]
    past=pd.read_csv(args.locked_run/'target_inventory.csv')
    xy=sources[['x','y']].to_numpy()
    tgt=meta[['x','y']].to_numpy()
    past_xy=past[['x','y']].to_numpy()
    terrain=Terrain(DEM,np.vstack([xy,tgt,past_xy,all_meta[['x','y']],basin_grid()[0]]))
    z=terrain.features(xy)[:,0]
    np.testing.assert_allclose(z,sources.dem_elevation_m,rtol=0,atol=1e-8)
    print('Computing daily elevation support and exploratory bounded-R1 scores',flush=True)
    dev=development(rain.loc[START:END].to_numpy(),sources.index,xy,tgt,terrain,meta,obs,models)
    hist=saved_holdout(rain,sources.index,z,past,terrain.features(past_xy)[:,0],args.locked_run)
    for period,frame,names in [
        ('development',dev,[f'{m}_{v}' for m in MODELS for v in ('R0','R1','bounded')]),
        ('locked_diagnostic',hist,[f'{m}_{v}' for m in ('distance','IDW','Kriging') for v in ('R0','R1')]),
    ]:
        group=['n_sources','configuration','network','target','in_basin']
        coverage=frame.groupby(group,as_index=False).agg(
            days=('observed','size'),days_above_max=('above_max_m',lambda s:int((s>0).sum())),
            median_positive_gap_m=('above_max_m',lambda s:s[s>0].median()),
            mean_source_max_m=('source_max_m','mean'))
        coverage.to_csv(out/f'{period}_elevation_support.csv',index=False)
        summarize(frame,group+['height_class'],names).to_csv(out/f'{period}_errors_by_height_class.csv',index=False)
        summarize(frame,group,names).to_csv(out/f'{period}_station_errors.csv',index=False)
        matched_return(frame,names).to_csv(out/f'{period}_matched_returns.csv',index=False)
        frame.to_csv(out/f'{period}_daily_high.csv.gz',index=False)
    meta[['海拔_m','在流域內','x','y']].assign(target_dem_m=terrain.features(tgt)[:,0]).to_csv(out/'development_high_targets.csv')
    (out/'manifest.json').write_text(json.dumps(dict(development_dates=[str(START.date()),str(END.date())],
        development_network_configurations=int(dev.network.nunique()),locked_historical_network_configurations=int(hist.network.nunique()),
        locked_historical_scores='Only existing predictions reclassified; no bounded R1 evaluated',
        unmatched_future_dates='Not scored',
        same_size_contrast='Drop Xiangyang compared with returning it while removing each non-key gauge, same observed days',
        bounded_r1='Clip target DEM elevation to the valid same-day source elevation range for the multiplier only; distance weights identical',
        caution='Changing the source gauge changes all its observed rainfall and geometry, not elevation in isolation',
    ),ensure_ascii=False,indent=2)+'\n')
    print('Elevation support and matched comparisons saved.',flush=True)


if __name__=='__main__':
    main()
