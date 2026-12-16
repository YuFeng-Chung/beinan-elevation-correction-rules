"""Explore TSWRT factor additions and multiplier recipes on the development period."""
from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from run_rainfall import COEFFICIENTS, DEM, Fold, basin_grid, metrics, score, spatial_data
from run_ridge_pilot import DATES, END, KEY, LAMBDAS, START, load_external
from terrain import Terrain

FACTORS = ('height', 'ridge', 'twi')
WET = np.asarray(DATES.month.isin((5, 6, 7, 8, 9, 10)))
SEASONS = {'wet': WET, 'dry': ~WET}


def fit_sources(rain, geo, n, output):
    folds = [Fold(rain, geo, [j for j in range(n) if j != i], [i]) for i in range(n)]
    candidates = [
        (('distance' + ''.join(f'+{factor}' for factor,c in zip(FACTORS, weights[1:]) if c)),
         'TSWRT', (lam, weights))
        for weights, lam in product(COEFFICIENTS, LAMBDAS) if weights[0] > 0
    ]
    candidates += [('IDW', 'IDW', p) for p in (1, 1.5, 2, 2.5, 3, 4)]
    candidates += [('Kriging', 'OK', form) for form in ('sphere', 'exponential')]
    rows, ranked = [], {}
    for name, method, params in candidates:
        pred = [f.predict(method, params)[:,0] for f in folds]
        rank, cover, _ = score(rain, pred, folds)
        rows.append(dict(model=name, method=method, params=json.dumps(params), rmse=rank[0], mae=rank[1],
                         abs_rb=rank[2], minimum_coverage=cover))
        if cover == 1 and np.isfinite(rank[0]):
            ranked.setdefault(name,[]).append((tuple(np.nan_to_num(rank,nan=np.inf)),(method,params)))
    for values in ranked.values():
        values.sort()
    selected = {name: vals[0][1] for name,vals in ranked.items()}
    lam0 = selected['distance'][1][0]
    for name, values in ranked.items():
        if name.startswith('distance+'):
            selected[name+'@same_lambda'] = next(params for _,params in values if params[1][0] == lam0)
    pd.DataFrame(rows).to_csv(output/'source_candidates.csv',index=False)
    selected_rows = []
    for name, (method,param) in selected.items():
        pred = [f.predict(method,param)[:,0] for f in folds]
        rank, cover, _ = score(rain,pred,folds)
        selected_rows.append(dict(model=name, method=method, params=json.dumps(param), rmse=rank[0],
                                  mae=rank[1], abs_rb=rank[2], minimum_coverage=cover))
    pd.DataFrame(selected_rows).to_csv(output/'source_selected.csv',index=False)
    (output/'selected.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
    return selected


def group_label(removed):
    key = set(KEY).intersection(removed)
    if not removed:
        return 'all_nine'
    if len(key)==2:
        return 'both_missing'
    if len(key)==1:
        return 'missing_xiangyang' if KEY[0] in key else 'missing_wulu'
    return 'both_retained'


def format_network(removed):
    return '+'.join(removed) if removed else '全九站'


def station_metrics(meta, obs, forecasts, name, removed):
    shared = np.logical_and.reduce([np.isfinite(p) for p in forecasts.values()])
    results = []
    for i,(station, info) in enumerate(meta.iterrows()):
        observed = obs[:,i]
        is_inside = info['在流域內'].startswith('是')
        cut = {'all':np.ones(len(obs),dtype=bool), **SEASONS,
               'at_least_50': observed>=50, '1_to_under_50': (observed>=1)&(observed<50)}
        for stratum, use in cut.items():
            for model, p in forecasts.items():
                paired = metrics(observed,p[:,i],use & shared[:,i])
                own_days = np.isfinite(observed)&use
                full_days = own_days & np.isfinite(p[:,i])
                coverage = int(full_days.sum())/int(own_days.sum()) if own_days.any() else np.nan
                results.append(dict(network=name,n_sources=9-len(removed),configuration=group_label(removed),
                                    target=station,high=info['海拔_m']>=1000,in_basin=is_inside,
                                    stratum=stratum,model=model,full_coverage=coverage,**paired))
    return results


def diagnostics(frame, anchor):
    table = frame.copy()
    table['abs_rb'] = table.rb.abs()
    high = table[table.in_basin & table.high]
    keys = ['network','n_sources','configuration','stratum']
    per_mask = high.groupby(keys+['model'],as_index=False).agg(
        rmse=('rmse','mean'),mae=('mae','mean'),abs_rb=('abs_rb','mean'),min_coverage=('full_coverage','min'),
        scored_targets=('rmse','count'),station_days=('days','sum'),
    )
    base = per_mask[per_mask.model.eq(anchor)].set_index(keys).rmse
    idx = pd.MultiIndex.from_frame(per_mask[keys])
    per_mask['delta_rmse_vs_anchor'] = per_mask.rmse-base.reindex(idx).to_numpy()
    groups = per_mask.groupby(['n_sources','configuration','stratum','model'],as_index=False).agg(
        masks=('network','size'),mean_mask_rmse=('rmse','mean'),mean_delta_rmse=('delta_rmse_vs_anchor','mean'),
        median_mask_abs_rb=('abs_rb','median'),minimum_coverage=('min_coverage','min'),
        mean_targets=('scored_targets','mean'),
    )
    return per_mask,groups


def rain_pair_slope(rain, z, usable_dates, min_days, robust):
    x,y = [],[]
    for a,b in combinations(range(len(z)),2):
        mask = usable_dates & np.isfinite(rain[:,a]) & np.isfinite(rain[:,b])
        if mask.sum() < min_days:
            continue
        av,bv=rain[mask][:,[a,b]].mean(axis=0)
        if min(av,bv)>0:
            x.append((z[a]-z[b])/1000)
            y.append(np.log(av/bv))
    x,y=np.asarray(x),np.asarray(y)
    norm=x@x
    if norm <= 0:
        raise ValueError('No identifiable elevation slope')
    slope=(x@y)/norm
    if robust:
        result=least_squares(lambda p:x*p[0]-y,[slope],loss='huber',f_scale=.15)
        if not result.success:
            raise ValueError('Robust elevation slope fit failed')
        slope=result.x[0]
    return slope,len(x)


def apply_r1(fold, method, params, slope, selected_days):
    fold.background['exploratory_R1'] = (np.exp(slope*fold.g[:,0]/1000),np.exp(slope*fold.t[:,0]/1000))
    return fold.predict(method,params,'exploratory_R1',fixed=True,daily_inputs=fold.rain[selected_days])


def run_amplitudes(fold, selected, name):
    recipes={'OLS':False,'Huber':True}
    all_days=np.ones(len(fold.rain),dtype=bool)
    slopes={}
    for recipe, robust in recipes.items():
        slopes[recipe]={'all':rain_pair_slope(fold.rain,fold.g[:,0],all_days,365,robust)}
        slopes[recipe].update({season:rain_pair_slope(fold.rain,fold.g[:,0],days,180,robust)
                               for season,days in SEASONS.items()})
    rows=[dict(network=name,recipe=recipe,season=season,station_pairs=v[1],
               log_slope_per_km=v[0],multiplier_per_500m=np.exp(v[0]/2))
          for recipe,values in slopes.items() for season,v in values.items()]
    forecasts={}
    for model, (method,param) in selected.items():
        forecasts[model+'__R0']=fold.predict(method,param)
        for recipe, estimates in slopes.items():
            p=apply_r1(fold,method,param,estimates['all'][0],all_days)
            forecasts[model+'__'+recipe]=p
            for season, days in SEASONS.items():
                p=apply_r1(fold,method,param,estimates[season][0],days)
                label=model+'__seasonal_'+recipe
                if label not in forecasts:
                    forecasts[label]=np.full_like(forecasts[model+'__R0'],np.nan)
                forecasts[label][days]=p
        expected=fold.predict(method,param,'R1',fixed=True)
        np.testing.assert_allclose(forecasts[model+'__OLS'],expected,rtol=1e-10,atol=1e-12)
    return forecasts,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rain_run',type=Path)
    parser.add_argument('output',type=Path)
    opt=parser.parse_args()
    out=opt.output
    out.mkdir(parents=True,exist_ok=False)
    stations=pd.read_csv(opt.rain_run/'source_station_inventory.csv').set_index('station')
    source=pd.read_csv(opt.rain_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True).loc[START:END,stations.index]
    assert source.index.equals(DATES) and len(stations)==9
    rain=source.to_numpy()
    meta,observed=load_external()
    obs=observed[meta.index].to_numpy()
    xy=stations[['x','y']].to_numpy()
    target=meta[['x','y']].to_numpy()
    print('Reading terrain and preparing the development window',flush=True)
    terrain=Terrain(DEM,np.vstack([xy,target,basin_grid()[0]]))
    chosen=fit_sources(rain,spatial_data(terrain,xy,xy),len(xy),out)
    print('Selected source-station models; scoring 1 + 9 + 36 configurations',flush=True)
    geometry=spatial_data(terrain,target,xy)
    # Reuse the same target geometry and ridge profiles at the alternate thresholds.
    prominence=terrain.ridge(target,xy,geometry[3][:,0],geometry[2][:,0])
    variants={f'ridge_{limit}m':(*geometry[:-1],(prominence>=limit).astype(float)) for limit in (50,200)}
    R0,R1,coeff=[],[],[]
    for removed in [c for k in range(3) for c in combinations(stations.index,k)]:
        name=format_network(removed)
        kept=np.flatnonzero(~stations.index.isin(removed))
        targets=np.arange(len(meta))
        fold=Fold(rain,geometry,kept,targets)
        predictions={label:fold.predict(method,param) for label,(method,param) in chosen.items()}
        ridge=chosen['distance+ridge']
        for label,geo in variants.items():
            predictions[label]=Fold(rain,geo,kept,targets).predict(*ridge)
        predictions['twi_point']=Fold(rain,geometry,kept,targets,point=True).predict(*chosen['distance+twi'])
        R0.extend(station_metrics(meta,obs,predictions,name,removed))
        if len(removed)<2:
            modelset={m:chosen[m] for m in ('distance','distance+ridge','distance+height','distance+twi','IDW','Kriging')}
            adjusted,coefs=run_amplitudes(fold,modelset,name)
            R1.extend(station_metrics(meta,obs,adjusted,name,removed))
            coeff.extend(coefs)
        if name in ('全九站','向陽(2)','霧鹿'):
            print(f'Finished {name}',flush=True)
    for label,rows,baseline in [('factors',R0,'distance'),('amplitude',R1,'distance__R0')]:
        frame=pd.DataFrame(rows)
        frame.to_csv(out/f'{label}_by_target.csv.gz',index=False)
        masks,groups=diagnostics(frame,baseline)
        if label=='amplitude':
            columns=['network','n_sources','configuration','stratum']
            unscaled=masks[masks.model.str.endswith('__R0')].copy()
            unscaled['base_model']=unscaled.model.str.split('__').str[0]
            lookup=unscaled.set_index(columns+['base_model'])
            masks['base_model']=masks.model.str.split('__').str[0]
            ref=lookup.reindex(pd.MultiIndex.from_frame(masks[columns+['base_model']]))
            masks['delta_rmse_vs_own_R0']=masks.rmse-ref.rmse.to_numpy()
            masks['delta_abs_rb_vs_own_R0']=masks.abs_rb-ref.abs_rb.to_numpy()
        masks.to_csv(out/f'{label}_in_basin_high_by_mask.csv',index=False)
        groups.to_csv(out/f'{label}_in_basin_high_by_configuration.csv',index=False)
    pd.DataFrame(coeff).to_csv(out/'elevation_multiplier_fits.csv',index=False)
    no_holdout=dict(development_window=[str(START.date()),str(END.date())], calibration='source station LOSOCV',
                    external_assessment='previously scored development window only; exploratory',
                    source_input_snapshot=str(opt.rain_run), masks=46, amplitude_masks=10, lambda_grid=LAMBDAS,
                    robust_recipe='Huber log-ratio residual scale 0.15, fixed before fit',
                    seasonal_months=dict(wet=list(range(5,11)),dry=[11,12,1,2,3,4]),
                    ridge_profiles_with_nodata=terrain.incomplete_profiles)
    (out/'manifest.json').write_text(json.dumps(no_holdout,ensure_ascii=False,indent=2)+'\n')
    print('All factor and amplitude tables written.',flush=True)


if __name__=='__main__':
    main()
