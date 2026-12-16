"""Test continuous terrain prominence and angular redundancy with distance weights fixed."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_adaptive_distance import GeometryFold, normalized
from run_factor_exploration import diagnostics, format_network, station_metrics
from run_rainfall import DEM, basin_grid, score, spatial_data
from run_ridge_pilot import DATES, END, START, load_external
from terrain import Terrain

FEATURES = ('continuous_ridge','binary_ridge','angular_redundancy')
STRENGTHS = (0.125,0.25,0.5,1.,2.)


class TerrainFold(GeometryFold):
    def __init__(self, rain, geo, sources, targets, features, base):
        super().__init__(rain,geo,sources,targets)
        ridge, angle = features
        self.prominence=ridge[np.ix_(targets,sources)]
        self.redundancy=angle[np.ix_(targets,sources,sources)]
        self.base=base

    def weights(self, method, params, keep, weight_version):
        if method not in FEATURES:
            return super().weights(method,params,keep,weight_version)
        strength=params
        w=super().weights(*self.base,keep,weight_version)
        if method=='angular_redundancy':
            penalty=np.log1p(self.redundancy[:,keep][:,:,keep].sum(axis=2))
        elif method=='continuous_ridge':
            penalty=np.minimum(self.prominence[:,keep]/500,3)
        else:
            penalty=self.prominence[:,keep]>=100
        return normalized(np.log(w)-strength*penalty)


def terrain_inputs(terrain, target, source):
    geo=spatial_data(terrain,target,source)
    ridge=terrain.ridge(target,source,geo[3][:,0],geo[2][:,0])
    ray=source[None,:,:]-target[:,None,:]
    distance=np.linalg.norm(ray,axis=-1,keepdims=True)
    unit=np.divide(ray,distance,out=np.zeros_like(ray),where=distance>0)
    cos=np.matmul(unit,unit.transpose(0,2,1))
    clustering=np.maximum(cos,0)**4
    diag=np.arange(len(source))
    clustering[:,diag,diag]=0
    return geo,(ridge,clustering)


def choose(rain, geo, terrain, networks, base, output):
    rows=[]
    for excluded,sources in networks:
        folds=[TerrainFold(rain,geo,sources[sources!=i],[i],terrain,base) for i in sources]
        for name in ('distance',*FEATURES):
            options=(0.,) if name=='distance' else STRENGTHS
            for coef in options:
                method,params=base if name=='distance' else (name,coef)
                estimates=[fold.predict(method,params)[:,0] for fold in folds]
                value,cover,_=score(rain[:,sources],estimates,folds)
                rows.append(dict(network=format_network(excluded),n_sources=len(sources),feature=name,
                                 strength=coef,rmse=value[0],mae=value[1],
                                 abs_rb=value[2],minimum_coverage=cover))
    table=pd.DataFrame(rows)
    keys=['feature','strength']
    by_size=table.groupby(keys+['n_sources'],as_index=False).agg(
        rmse=('rmse','mean'),mae=('mae','mean'),abs_rb=('abs_rb','mean'),minimum_coverage=('minimum_coverage','min'))
    audit=by_size.groupby(keys,as_index=False).agg(
        rmse=('rmse','mean'),mae=('mae','mean'),abs_rb=('abs_rb','mean'),
        minimum_coverage=('minimum_coverage','min'),sizes=('n_sources','size'))
    selected=audit.query('minimum_coverage==1 and sizes==3').sort_values(['rmse','mae','abs_rb','strength']).groupby('feature').head(1)
    assert len(selected)==4
    table.to_csv(output/'source_trials.csv',index=False)
    audit.to_csv(output/'source_tuning_macro.csv',index=False)
    selected.to_csv(output/'source_selected.csv',index=False)
    return {r.feature:r.strength for r in selected.itertuples()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rain_run',type=Path)
    parser.add_argument('adaptive_run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    models=json.loads((args.adaptive_run/'selected.json').read_text())
    base=models['local_radius']
    stations=pd.read_csv(args.rain_run/'source_station_inventory.csv').set_index('station')
    daily=pd.read_csv(args.rain_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True).loc[START:END,stations.index]
    assert daily.index.equals(DATES)
    rain=daily.to_numpy()
    meta,obs=load_external()
    observed=obs[meta.index].to_numpy()
    gauges=stations[['x','y']].to_numpy()
    targets=meta[['x','y']].to_numpy()
    networks=[(removed,np.flatnonzero(~stations.index.isin(removed)))
              for count in range(3) for removed in combinations(stations.index,count)]
    terrain=Terrain(DEM,np.vstack([gauges,targets,basin_grid()[0]]))
    source_geo,source_features=terrain_inputs(terrain,gauges,gauges)
    target_geo,target_features=terrain_inputs(terrain,targets,gauges)
    print('Selecting the terrain and angle penalties using only source stations',flush=True)
    selected=choose(rain,source_geo,source_features,networks,base,out)
    outputs=[]
    for removed,retained in networks:
        fold=TerrainFold(rain,target_geo,retained,np.arange(len(meta)),target_features,base)
        predictions={m:fold.predict(*models[m]) for m in ['local_radius','effective_count','IDW','Kriging']}
        for feature in FEATURES:
            predictions[feature]=fold.predict(feature,selected[feature])
            np.testing.assert_allclose(fold.predict(feature,0.),predictions['local_radius'],rtol=1e-10,atol=1e-11)
        outputs.extend(station_metrics(meta,observed,predictions,format_network(removed),removed))
    all_rows=pd.DataFrame(outputs)
    masks,groups=diagnostics(all_rows,'local_radius')
    all_rows.to_csv(out/'development_by_target.csv.gz',index=False)
    masks.to_csv(out/'development_high_by_mask.csv',index=False)
    groups.to_csv(out/'development_high_by_configuration.csv',index=False)
    pd.DataFrame(target_features[0],index=meta.index,columns=stations.index).to_csv(out/'target_ridge_prominence_m.csv')
    (out/'manifest.json').write_text(json.dumps(dict(period=[str(START.date()),str(END.date())],
        assessment='Exploratory, previously scored dates',base=base,positive_penalty_strengths=STRENGTHS,
        network_configurations=len(networks),continuous_ridge='DEM profile height above higher endpoint / 500 m; cap 3',
        angle='log(1 + sum of fourth powers of positive cosine of angle between source directions))',
        ridge_profiles_with_nodata=terrain.incomplete_profiles),indent=2)+'\n')
    print(masks.query('stratum=="all" and network in ["全九站","霧鹿","向陽(2)","霧鹿+向陽(2)"]')
          [['network','model','rmse','delta_rmse_vs_anchor']].round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
