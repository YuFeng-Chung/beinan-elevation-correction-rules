"""Explain fixed R1 predictions by paired day, rainfall range and source gauge."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_adaptive_distance import GeometryFold
from run_factor_exploration import rain_pair_slope
from run_rainfall import DEM, basin_grid, spatial_data
from run_ridge_pilot import load_external
from terrain import Terrain

NETWORKS=('全九站','向陽(2)','霧鹿')
TARGETS=('摩天','南天池','利嘉林道')
MODELS=('local_radius','IDW')


def evaluate_inputs(before,after,observed):
    n=len(observed)
    return dict(days=n, observed_total=observed.sum(),
                rmse_r0=np.sqrt(np.mean((before-observed)**2)),rmse_r1=np.sqrt(np.mean((after-observed)**2)),
                bias_r0=100*(before-observed).sum()/observed.sum() if observed.sum()>0 else np.nan,
                bias_r1=100*(after-observed).sum()/observed.sum() if observed.sum()>0 else np.nan,
                delta_sse=np.sum((after-observed)**2-(before-observed)**2))


def reconstruct(period,data,source_rain,calibration,geometry,target_names,network,indices,models):
    fit=GeometryFold(calibration,geometry,indices,np.arange(len(target_names)))
    slope,_=rain_pair_slope(fit.rain,fit.g[:,0],np.ones(len(fit.rain),dtype=bool),365,False)
    targets=np.exp(slope*(fit.t[:,None,0]-fit.g[None,:,0])/1000)
    forcing=source_rain.iloc[:,indices]
    masked=np.nan_to_num(forcing.to_numpy(),nan=0.)
    daily,pairs=[],[]
    for method in MODELS:
        p0,weights=fit.predict(*models[method],return_weights=True,daily_inputs=forcing.to_numpy())
        # Multipliers only change weighted source contributions. The R0 weights are held fixed.
        r0_by_source=weights*masked[:,None,:]
        delta_by_source=r0_by_source*(targets-1)
        delta=delta_by_source.sum(axis=-1)
        for i,target in enumerate(target_names):
            known=data[data.target.eq(target)].sort_values('date')
            rows=forcing.index.get_indexer(known.date)
            assert np.all(rows>=0) and len(known)>0
            before=p0[rows,i]
            after=before+delta[rows,i]
            np.testing.assert_allclose(before,known[f'{method}_R0'],rtol=1e-10,atol=1e-11)
            np.testing.assert_allclose(after,known[f'{method}_R1'],rtol=1e-10,atol=1e-11)
            observed=known.observed.to_numpy()
            residual=before-observed
            change=delta[rows,i]
            day=pd.DataFrame(dict(period=period,network=network,target=target,method=method,date=known.date.to_numpy(),
                                  observed=observed,pred_r0=before,pred_r1=after,adjustment_mm=change,
                                  residual_r0=residual,residual_r1=after-observed))
            day['delta_sse']=day.residual_r1**2-day.residual_r0**2
            # Exact additive contribution under the shared daily residual identity.
            source_error=delta_by_source[rows,i,:]*(2*residual+change)[:,None]
            np.testing.assert_allclose(source_error.sum(axis=1),day.delta_sse,rtol=1e-9,atol=1e-9)
            days_with_input=np.isfinite(forcing.to_numpy()[rows])
            for j,source in enumerate(forcing.columns):
                pairs.append(dict(period=period,network=network,target=target,method=method,source=source,
                    source_target_factor=targets[i,j],available_days=int(days_with_input[:,j].sum()),
                    mean_weight=np.mean(weights[rows,i,j]),
                    rain_mm_r0=np.sum(r0_by_source[rows,i,j]),
                    total_adjustment_mm=np.sum(delta_by_source[rows,i,j]),
                    attributed_delta_sse=np.sum(source_error[:,j])))
            daily.append(day)
    return daily,pairs


def report_detail(frame, out):
    keys=['period','network','target','method']
    days=[]
    months=[]
    extremes=[]
    stable=[]
    for group_id,data in frame.groupby(keys,sort=False):
        identity=dict(zip(keys,group_id))
        parts={'all':np.ones(len(data),dtype=bool),'under_1':data.observed<1,
               '1_to_under_50':data.observed.ge(1)&data.observed.lt(50),'at_least_50':data.observed>=50,
               'R0_overestimate':data.residual_r0>0,'R0_underestimate':data.residual_r0<0}
        for name,mask in parts.items():
            selected=data[mask]
            if len(selected):
                scores=evaluate_inputs(selected.pred_r0.to_numpy(),selected.pred_r1.to_numpy(),selected.observed.to_numpy())
                days.append(dict(identity,stratum=name,**scores,improved=int(selected.delta_sse.lt(-1e-10).sum()),
                                 worsened=int(selected.delta_sse.gt(1e-10).sum()),
                                 gross_improvement_sse=-selected.delta_sse.clip(upper=0).sum(),
                                 gross_worsening_sse=selected.delta_sse.clip(lower=0).sum()))
        month = data.date.dt.to_period('M')
        for ym in sorted(month.unique()):
            inside=data.loc[month.eq(ym)]
            other=data.loc[~month.eq(ym)]
            metrics=evaluate_inputs(other.pred_r0.to_numpy(),other.pred_r1.to_numpy(),other.observed.to_numpy())
            months.append(dict(identity,month=str(ym),days=len(inside),month_delta_sse=inside.delta_sse.sum(),
                               all_other_months_delta_rmse=metrics['rmse_r1']-metrics['rmse_r0']))
        for case, subset in [('improved',data[data.delta_sse<0].nsmallest(5,'delta_sse')),
                             ('worsened',data[data.delta_sse>0].nlargest(5,'delta_sse'))]:
            extremes.append(subset.assign(effect=case))
        stable.append(dict(identity,month_blocks=month.nunique(),
                           share_largest_improvement_day=float(abs(data.delta_sse.clip(upper=0).min())/abs(data.delta_sse.clip(upper=0).sum())) if data.delta_sse.lt(0).any() else np.nan,
                           share_largest_worsening_day=float(data.delta_sse.clip(lower=0).max()/data.delta_sse.clip(lower=0).sum()) if data.delta_sse.gt(0).any() else np.nan))
    pd.DataFrame(days).to_csv(out/'error_by_intensity_and_sign.csv',index=False)
    pd.DataFrame(months).to_csv(out/'month_influence.csv',index=False)
    pd.concat(extremes,ignore_index=True).to_csv(out/'largest_error_change_days.csv',index=False)
    pd.DataFrame(stable).to_csv(out/'daily_error_concentration.csv',index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_run',type=Path)
    parser.add_argument('diagnostics_run',type=Path)
    parser.add_argument('late_run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    settings=json.loads((args.late_run/'locked_protocol.json').read_text())
    source=pd.read_csv(args.source_run/'source_station_inventory.csv').set_index('station')
    rain=pd.read_csv(args.source_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True)[source.index]
    fit=rain.loc[slice(*settings['training_dates'])].to_numpy()
    late=pd.read_csv(args.late_run/'daily_predictions.csv.gz',parse_dates=['date'])
    dev=pd.read_csv(args.diagnostics_run/'development_daily_high.csv.gz',parse_dates=['date'])
    meta,_=load_external()
    xy=source[['x','y']].to_numpy()
    targets=meta.loc[list(TARGETS),['x','y']].to_numpy()
    terrain=Terrain(DEM,np.vstack([xy,targets,meta[['x','y']],basin_grid()[0]]))
    geo=spatial_data(terrain,targets,xy)
    all_days,source_pairs=[],[]
    for period,data,dates in [('development',dev,settings['training_dates']),('late_holdout',late,settings['scored_dates'])]:
        inputs=rain.loc[slice(*dates)]
        for config in settings['masks']:
            network=config['network']
            if network not in NETWORKS:
                continue
            gauge_ix=source.index.get_indexer(config['retained'])
            snap=data[data.network.eq(network)&data.target.isin(TARGETS)]
            daily,pairs=reconstruct(period,snap,inputs,fit,geo,TARGETS,network,gauge_ix,settings['models'])
            all_days.extend(daily)
            source_pairs.extend(pairs)
    frame=pd.concat(all_days,ignore_index=True)
    frame.to_csv(out/'paired_daily_attribution.csv.gz',index=False)
    report_detail(frame,out)
    pd.DataFrame(source_pairs).to_csv(out/'source_contributions.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(
        scope='Post-hoc diagnosis of unchanged R0/R1 predictions in previously scored periods',
        delta_sse_attribution='source precipitation adjustment times twice R0 residual plus total adjustment; sums exactly by day',
        networks=NETWORKS,targets=TARGETS,models=MODELS,days=len(frame),
    ),ensure_ascii=False,indent=2)+'\n')
    print(f'Checked {len(frame)} paired daily predictions and additive source attributions.',flush=True)


if __name__=='__main__':
    main()
