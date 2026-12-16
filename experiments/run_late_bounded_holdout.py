"""Evaluate frozen, bounded elevation multipliers on dates after development."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_adaptive_distance import GeometryFold
from run_elevation_extrapolation import annotate, height_bounds
from run_factor_exploration import rain_pair_slope
from run_locked_holdout import read_targets, verify_file
from run_rainfall import DEM, ROOT, basin_grid, metrics, spatial_data
from terrain import Terrain

COMPARISONS = (
    ('local_radius_bounded','local_radius_R0'),
    ('local_radius_bounded','local_radius_R1'),
    ('local_radius_bounded','IDW_bounded'),
    ('local_radius_bounded','Kriging_bounded'),
)


def fit_and_predict(fold, forcing, models):
    lower, upper = height_bounds(forcing,fold.g[:,0])
    target = fold.t[:,0]
    clipped = np.minimum(np.maximum(target,lower[:,None]),upper[:,None])
    slope,pairs = rain_pair_slope(fold.rain,fold.g[:,0],np.ones(len(fold.rain),dtype=bool),365,False)
    adjustment = np.exp(slope*(clipped-target)/1000)
    output={}
    for key,(method,param) in models.items():
        r0 = fold.predict(method,param,daily_inputs=forcing)
        r1 = fold.predict(method,param,'R1',fixed=True,daily_inputs=forcing)
        bounded = r1*adjustment
        supported = clipped==target
        np.testing.assert_array_equal(bounded[supported],r1[supported])
        output.update({key+'_R0':r0,key+'_R1':r1,key+'_bounded':bounded})
    return output, lower, upper, slope, pairs


def paired_intervals(obs, a, b, month, draws):
    def block(values):
        return draws @ np.bincount(month,values,minlength=draws.shape[1])

    counts=block(np.ones(len(obs)))
    totals=block(obs)
    ok=(counts>0)&(totals>0)
    if not ok.any():
        raise ValueError('No nonempty bootstrap samples with valid rain')
    ea=a-obs
    eb=b-obs
    delta_rmse=np.sqrt(block(ea**2)[ok]/counts[ok])-np.sqrt(block(eb**2)[ok]/counts[ok])
    delta_abs_bias=100*(abs(block(ea)[ok])-abs(block(eb)[ok]))/totals[ok]
    rmse_interval=np.quantile(delta_rmse,[.025,.975])
    bias_interval=np.quantile(delta_abs_bias,[.025,.975])
    return dict(draws=int(ok.sum()),rmse_ci_low=rmse_interval[0],rmse_ci_high=rmse_interval[1],
                abs_bias_ci_low=bias_interval[0],abs_bias_ci_high=bias_interval[1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='Directory containing the pre-score lock file')
    args=parser.parse_args()
    out=args.output
    lock=out/'locked_protocol.json'
    with lock.open('rb') as handle:
        digest=hashlib.file_digest(handle,'sha256').hexdigest()
    if (out/'execution.json').exists():
        raise SystemExit('Use a clean copy of the lock file to reproduce this run.')
    plan=json.loads(lock.read_text())
    paths={Path(p).name:ROOT/p for p in plan['input_sha256']}
    for p,sha in plan['input_sha256'].items():
        verify_file(ROOT/p,sha)
    stations=pd.read_csv(paths['source_station_inventory.csv']).set_index('station')
    data=pd.read_csv(paths['rain_analysis_mm.csv'],index_col='date',parse_dates=True)[stations.index]
    training=pd.date_range(*plan['training_dates'])
    dates=pd.date_range(*plan['scored_dates'])
    assert training.max()<dates.min()
    rain,forcing=data.loc[training].to_numpy(),data.loc[dates].to_numpy()
    specs=[dict(row,cohort='out_of_basin_high' if row['role']=='outside_basin_replication' else 'in_basin_high') for row in plan['targets']]
    meta,obs=read_targets({'targets':specs},dates)
    np.testing.assert_array_equal(meta.valid_days,[507,31,550,489])
    xy=stations[['x','y']].to_numpy()
    target=meta[['x','y']].to_numpy()
    terrain=Terrain(DEM,np.vstack([xy,target,basin_grid()[0]]))
    geo=spatial_data(terrain,target,xy)
    with (out/'target_inventory.csv').open('x') as handle:
        meta.assign(target_dem_m=geo[3][:,0]).to_csv(handle)
    all_predictions={}
    print('Applying frozen rules to the late-period station networks',flush=True)
    for case in plan['masks']:
        station_ids=stations.index.get_indexer(case['retained'])
        assert np.all(station_ids>=0)
        fold=GeometryFold(rain,geo,station_ids,np.arange(len(meta)))
        all_predictions[case['network']]=fit_and_predict(fold,forcing[:,station_ids],plan['models'])
    match=np.logical_and.reduce([np.isfinite(p) for forecasts,*_ in all_predictions.values() for p in forecasts.values()])
    _,months=np.unique(dates.to_period('M'),return_inverse=True)
    n=int(months.max()+1)
    rng=np.random.default_rng(plan['bootstrap']['seed'])
    draws=rng.multinomial(n,np.repeat(1/n,n),size=plan['bootstrap']['draws'])
    scores, contrasts, daily, stage = [],[],[],[]
    for case in plan['masks']:
        network=case['network']
        predictions,lower,upper,slope,pairs=all_predictions[network]
        stage.append(dict(network=network,training_pairs=pairs,log_slope_per_km=slope,multiplier_per_500m=np.exp(slope/2)))
        for i,station in enumerate(meta.itertuples()):
            measured=np.isfinite(obs[:,i])
            valid=measured&match[:,i]
            audited=annotate(pd.DataFrame(dict(network=network,target=station.station,role=station.role,
                             date=dates[measured],observed=obs[measured,i],matched=match[measured,i])),
                             lower[measured],upper[measured],geo[3][i,0])
            for key,pred in predictions.items():
                audited[key]=pred[measured,i]
                values=metrics(obs[:,i],pred[:,i],match[:,i])
                scores.append(dict(network=network,target=station.station,role=station.role,model=key,
                                   full_coverage=np.isfinite(pred[measured,i]).mean(),**values))
            daily.append(audited)
            for a,b in COMPARISONS:
                aa,bb=predictions[a][:,i],predictions[b][:,i]
                x=metrics(obs[:,i],aa,match[:,i])
                y=metrics(obs[:,i],bb,match[:,i])
                uncertainty=paired_intervals(obs[valid,i],aa[valid],bb[valid],months[valid],draws)
                contrasts.append(dict(network=network,target=station.station,role=station.role,
                    candidate=a,baseline=b,days=int(valid.sum()),delta_rmse=x['rmse']-y['rmse'],
                    delta_abs_bias=abs(x['rb'])-abs(y['rb']),**uncertainty))
    pd.DataFrame(scores).to_csv(out/'station_metrics.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'paired_comparisons.csv',index=False)
    pd.DataFrame(stage).to_csv(out/'multiplier_by_network.csv',index=False)
    data_out=pd.concat(daily,ignore_index=True)
    data_out.to_csv(out/'daily_predictions.csv.gz',index=False)
    (data_out.assign(above=data_out.above_max_m>0).groupby(['network','target','role'],as_index=False)
             .agg(days=('matched','size'),matched_days=('matched','sum'),above_source_days=('above','sum'))
             .to_csv(out/'elevation_coverage.csv',index=False))
    verify_file(lock,digest)
    (out/'execution.json').write_text(json.dumps(dict(
        locked_protocol_sha256=digest,scored_days=len(dates),training_days=len(training),
        target_network_rows=len(data_out),ridge_profiles_with_nodata=terrain.incomplete_profiles,
    ),ensure_ascii=False,indent=2)+'\n')
    print(pd.DataFrame(scores).query('network=="向陽(2)" and role=="primary_in_basin"')
          [['target','model','days','rmse','rb','full_coverage']].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
