"""Compare an added real rain gauge with a grid-based proxy at the same site."""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from run_adaptive_distance import GeometryFold
from run_rainfall import DEM, ROOT, VALIDATION, basin_grid, metrics, spatial_data
from run_ridge_pilot import DATES
from terrain import Terrain

HIGH = ('摩天','紅石')
MISSING = ('向陽(2)','霧鹿')
METHODS = ('local_radius','IDW','Kriging')
TRANSFORM = Transformer.from_crs(4326,3826,always_xy=True)


def read_codis(folder, meta):
    padding=pd.date_range(DATES[0]-pd.Timedelta(days=1),DATES[-1])
    result={}
    for name,row in meta.iterrows():
        pattern=f'{row["站號"]}_{name}_逐日_主要要素.csv' if name!='下馬' else '下馬_*合併*雨量.csv'
        path,=folder.glob(pattern)
        x=pd.read_csv(path,usecols=['date','P_mm'],parse_dates=['date'],index_col='date').P_mm.reindex(padding)
        clean=x.where(x.ge(0))
        result[name]=clean.where(clean.shift().notna()).loc[DATES]
    return pd.DataFrame(result)


def select_lower(obs,meta,target,upper):
    choices=meta[meta['海拔_m'].lt(1000)&meta['在流域內'].str.startswith('是')]
    xy=meta[['x','y']]
    distance=lambda name: np.linalg.norm(xy.loc[name]-xy.loc[target])/1000
    trials=[]
    for name in choices.index:
        n=int(obs[[target,upper,name]].notna().all(axis=1).sum())
        if n>=1000:
            trials.append((abs(distance(name)-distance(upper)),name,n,distance(name)))
    delta,lower,days,low_distance=min(trials)
    return dict(target=target,upper=upper,lower=lower,upper_distance_km=distance(upper),
                lower_distance_km=low_distance,distance_difference_km=delta,observed_common_days=days)


def tread_at_sites(folder, xy):
    names=xy.index
    parts={name:[] for name in names}
    chosen=None
    for year in sorted(set(DATES.year)):
        path,=folder.glob(f'*降雨量_{year}.csv')
        yearly=pd.read_csv(path)
        yearly.columns=yearly.columns.str.strip()
        grid=yearly[['LON','LAT']].to_numpy()
        if chosen is None:
            points=np.column_stack(TRANSFORM.transform(*grid.T))
            distance=np.linalg.norm(xy.to_numpy()[:,None,:]-points[None,:,:],axis=2)
            indices=distance.argmin(axis=1)
            chosen=pd.DataFrame(dict(site=names,grid_lon=grid[indices,0],grid_lat=grid[indices,1],
                        offset_km=distance[np.arange(len(names)),indices]/1000)).set_index('site')
        else:
            np.testing.assert_array_equal(grid[indices],chosen[['grid_lon','grid_lat']].to_numpy())
        dates=pd.to_datetime(yearly.columns[2:],format='%Y%m%d')
        for site,i in zip(names,indices):
            raw=pd.Series(yearly.iloc[i,2:].to_numpy(dtype=float),index=dates)
            parts[site].append(raw.where(raw.ge(0)))
    return pd.DataFrame({name:pd.concat(values).reindex(DATES) for name,values in parts.items()}),chosen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shared_data',type=Path)
    parser.add_argument('baseline_run',type=Path)
    parser.add_argument('adaptive_run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    codis=args.shared_data/'外部資料_氣象署CODiS_20261121'/'逐日_主要要素'
    tread=args.shared_data/'TReAD_日雨量_1980-2024'
    meta=pd.read_csv(VALIDATION,encoding='utf-8-sig').rename(columns={'Unnamed: 0':'station'}).set_index('station')
    meta=meta[meta['在流域內'].str.startswith('是')].copy()
    meta['x'],meta['y']=TRANSFORM.transform(meta['經度'].to_numpy(),meta['緯度'].to_numpy())
    observed=read_codis(codis,meta)
    grid,grid_meta=tread_at_sites(tread,meta.loc[list(HIGH),['x','y']])
    models=json.loads((args.adaptive_run/'selected.json').read_text())
    stations=pd.read_csv(args.baseline_run/'source_station_inventory.csv').set_index('station')
    source=pd.read_csv(args.baseline_run/'rain_analysis_mm.csv',index_col='date',parse_dates=True).reindex(DATES)
    assert MISSING[0] in stations.index and MISSING[1] in stations.index
    core=[s for s in stations.index if s not in MISSING]
    coords=stations.loc[core,['x','y']]
    basin=basin_grid()[0]
    matched=[select_lower(observed,meta,target,upper) for target,upper in (HIGH,HIGH[::-1])]
    pd.DataFrame(matched).to_csv(out/'candidate_pairs.csv',index=False)
    grid_meta.to_csv(out/'tread_grid_mapping.csv')
    rows,daily=[],[]
    terrain=Terrain(DEM,np.vstack([coords.to_numpy(),meta[['x','y']].to_numpy(),basin]))
    for row in matched:
        target,upper,lower=(row[k] for k in ('target','upper','lower'))
        # TReAD uses the high gauge location in the model, holding candidate geometry constant.
        inputs=source[core].join(observed[[upper,lower]]).join(grid[[upper]].rename(columns={upper:'tread_proxy'}))
        loc=pd.concat([coords,meta.loc[[upper,lower],['x','y']],
                       meta.loc[[upper],['x','y']].rename(index={upper:'tread_proxy'})])
        assert list(inputs.columns)==list(loc.index) and target not in inputs
        geo=spatial_data(terrain,meta.loc[[target],['x','y']].to_numpy(),loc.to_numpy())
        names={'seven_base':core,'plus_high_gauge':[*core,upper],
               'plus_lower_gauge':[*core,lower],'plus_tread_at_high':[*core,'tread_proxy']}
        data=inputs.to_numpy()
        obs=observed[target].to_numpy()
        common=np.isfinite(obs)&np.isfinite(inputs[[upper,lower,'tread_proxy']]).all(axis=1).to_numpy()
        frames=pd.DataFrame(dict(date=DATES[common],target=target,observed=obs[common]))
        for scenario,keep in names.items():
            fold=GeometryFold(data,geo,loc.index.get_indexer(keep),[0])
            for model in METHODS:
                before=fold.predict(*models[model])[:,0]
                assert np.isfinite(before[common]).all()
                frames[f'{scenario}_{model}']=before[common]
                for condition,use in [('all',common),('observed_ge_50mm',common&(obs>=50))]:
                    rows.append(dict(target=target,scenario=scenario,model=model,condition=condition,
                                     **metrics(obs,before,use)))
        rows.append(dict(target=target,scenario='raw_tread_at_high',model='site_grid_pair',condition='same_location_comparison',
                         **metrics(observed[upper].to_numpy(),grid[upper].to_numpy(),common)))
        daily.append(frames)
    result=pd.DataFrame(rows)
    result.to_csv(out/'pilot_scores.csv',index=False)
    pd.concat(daily,ignore_index=True).to_csv(out/'paired_daily.csv.gz',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(period=[str(DATES[0].date()),str(DATES[-1].date())],
        shared_data=os.path.relpath(args.shared_data,ROOT),scope='Exploratory on previously scored CODiS dates',
        base_removed=MISSING,lower_gauge='Nearest match in station-to-target distance; min 1000 common observed days',
        holdout='Target CODiS daily observed rainfall excluded from that scenario’s fit and input',
        proxy='Nearest available TReAD grid daily rain assigned to the high gauge coordinate for paired geometry',
        treatment='R0 with preselected distance settings; ordinary Kriging refitted on each candidate input set',
        rainfall_interval='As recorded; exact accumulation conventions pending verification'),
        ensure_ascii=False,indent=2)+'\n')
    print(pd.DataFrame(matched).round(3).to_string(index=False))
    print(result.query('condition=="all"')[['target','scenario','model','days','rmse','rb']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
