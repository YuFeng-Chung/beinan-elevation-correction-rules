"""Score the locked TSWRT ridge and R1 contrasts on 2015–2016 target gauges."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from run_rainfall import CODIS, DEM, ROOT, VALIDATION, Fold, basin_grid, metrics, spatial_data
from run_ridge_pilot import comparison
from terrain import Terrain


def verify_file(source, expected):
    with source.open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Locked input changed: {source}')


def read_targets(config, dates):
    inventory = pd.read_csv(CODIS.parent / '測站清單_CODiS_流域內及5km.csv', encoding='utf-8-sig').set_index('站號')
    meta = pd.DataFrame(config['targets']).set_index('code').join(inventory[['經度','緯度','海拔_m','在流域內']])
    assert meta['海拔_m'].ge(1000).all()
    assert np.array_equal(meta['在流域內'].eq('是'), meta.cohort.eq('in_basin_high'))
    transform = Transformer.from_crs(4326, 3826, always_xy=True)
    meta['x'], meta['y'] = transform.transform(meta['經度'].values, meta['緯度'].values)
    padding = pd.date_range(dates[0] - pd.Timedelta(days=1), dates[-1])
    obs = {}
    for code, row in meta.iterrows():
        file, = CODIS.glob(f'{code}_{row.station}_逐日_主要要素.csv')
        source = pd.read_csv(file, index_col='date', parse_dates=True, usecols=['date','P_mm'])
        aligned = source.loc[padding[0]:padding[-1], 'P_mm'].reindex(padding)
        clean = aligned.where(aligned.ge(0))
        obs[code] = clean.where(clean.shift().notna()).loc[dates]
        meta.loc[code, 'input_path'] = str(Path('..') / file.relative_to(ROOT.parent))
        meta.loc[code, 'valid_days'] = obs[code].notna().sum()
    return meta, pd.DataFrame(obs).to_numpy()


def execute(out):
    protocol_file = out / 'locked_protocol.json'
    protocol = json.loads(protocol_file.read_text())
    locked_inputs = {Path(name).name: (ROOT / name, sha) for name, sha in protocol['input_sha256'].items()}
    for path, sha in locked_inputs.values():
        verify_file(path, sha)
    stations = pd.read_csv(locked_inputs['source_station_inventory.csv'][0]).set_index('station')
    assert len(stations) == 9 and stations.index.is_unique
    daily = pd.read_csv(locked_inputs['rain_analysis_mm.csv'][0], index_col='date', parse_dates=True)[stations.index]
    dates = pd.date_range(*protocol['main_period'])
    cal = pd.date_range(*protocol['calibration_period'])
    assert dates.intersection(cal).empty and daily.index.is_unique
    fit, inputs = daily.loc[cal].to_numpy(), daily.loc[dates].to_numpy()
    meta, obs = read_targets(protocol, dates)
    expected = [692, 621, 729, 584]
    if list(meta.valid_days) != expected:
        raise ValueError(f'Station-day counts differ from pre-score inventory: {meta.valid_days.tolist()}')
    xy = stations[['x','y']].to_numpy()
    targets = meta[['x','y']].to_numpy()
    development_xy = pd.read_csv(VALIDATION)[['經度','緯度']].to_numpy()
    transform = Transformer.from_crs(4326, 3826, always_xy=True)
    ext_xy = np.column_stack(transform.transform(*development_xy.T))
    terrain = Terrain(DEM, np.vstack((xy, targets, ext_xy, basin_grid()[0])))
    geo = spatial_data(terrain, targets, xy, ridge_limit=protocol['ridge_threshold_m'])
    pd.DataFrame(geo[-1], columns=stations.index, index=meta.station).to_csv(out / 'ridge_indicators.csv')
    meta.to_csv(out / 'target_inventory.csv')
    all_predictions = {}
    for network in protocol['station_networks']:
        name = network['removed_station']
        retained = network['retained']
        indices = stations.index.get_indexer(retained)
        assert np.all(indices >= 0) and len(set(retained)) == len(retained)
        assert set(retained) == set(stations.index) - ({name} if name in stations.index else set())
        fold = Fold(fit, geo, indices, np.arange(len(meta)))
        all_predictions[name] = {
            (model, v): fold.predict(method, param, v, fixed=True, daily_inputs=inputs[:, indices])
            for model,(method,param) in protocol['models'].items()
            for v in protocol['versions']
        }
        print(f'Predicted {name}: {len(indices)} source gauges, {len(dates)} days', flush=True)
    paired = np.logical_and.reduce([np.isfinite(p) for predictions in all_predictions.values() for p in predictions.values()])
    common_obs = np.where(paired, obs, np.nan)
    months, month = np.unique(dates.to_period('M'), return_inverse=True)
    draws = np.random.default_rng(protocol['seed']).multinomial(len(months), np.repeat(1/len(months),len(months)), size=2000)
    overall, station_rows, daily_rows = [], [], []
    for network in protocol['station_networks']:
        name, group = network['removed_station'], network['group']
        forecasts = all_predictions[name]
        for version in protocol['versions']:
            predictions = {m: p for (m,v),p in forecasts.items() if v == version}
            for cohort in meta.cohort.unique():
                indices = np.flatnonzero(meta.cohort.eq(cohort))
                overall.append(dict(network=name, group=group, cohort=cohort, version=version,
                                    **comparison(common_obs,predictions,draws,month,indices)))
        for i,(_,target) in enumerate(meta.iterrows()):
            measured = np.isfinite(obs[:,i])
            frame = pd.DataFrame(dict(network=name,target=target.station,date=dates[measured],
                                      observed=obs[measured,i], matched=paired[measured,i]))
            for (model, v), prediction in forecasts.items():
                frame[f'{model}_{v}'] = prediction[measured,i]
                full = metrics(obs[:,i], prediction[:,i], measured)
                matched = metrics(obs[:,i], prediction[:,i], paired[:,i])
                station_rows.append(dict(network=name,group=group,target=target.station,cohort=target.cohort,
                                         model=model,version=v,coverage_full=full['coverage'],**matched))
            daily_rows.append(frame)
    summaries = pd.DataFrame(overall)
    primary = summaries[summaries.group.eq('both_key_stations_retained')].groupby(['cohort','version']).delta_rmse_ridge_minus_distance.mean()
    baseline = [primary.loc[(r.cohort,r.version)] for r in summaries.itertuples()]
    summaries['delta_vs_mean_of_seven_controls'] = summaries.delta_rmse_ridge_minus_distance - baseline
    summaries.to_csv(out/'ridge_holdout_summary.csv', index=False)
    station_scores = pd.DataFrame(station_rows)
    station_scores.to_csv(out/'station_scores.csv', index=False)
    pd.concat(daily_rows,ignore_index=True).to_csv(out/'daily_holdout_predictions.csv.gz', index=False)
    index = ['network','group','cohort','target','model']
    wide = station_scores.pivot(index=index,columns='version',values=['rmse','rb','coverage_full'])
    effects = pd.DataFrame({
        'r0_rmse':wide.rmse.R0,
        'r1_rmse':wide.rmse.R1,
        'r0_abs_bias':wide.rb.R0.abs(),
        'r1_abs_bias':wide.rb.R1.abs(),
        'r0_coverage':wide.coverage_full.R0,
        'r1_coverage':wide.coverage_full.R1,
    }).reset_index()
    effects.to_csv(out/'r1_station_effects.csv', index=False)
    effects.groupby(['network','group','cohort','model'],as_index=False).mean(numeric_only=True).to_csv(out/'r1_holdout_summary.csv', index=False)
    verify_file(protocol_file, protocol_sha)
    (out/'execution.json').write_text(json.dumps(dict(
        period_days=len(dates), calibration_days=len(cal), target_gauges=len(meta),
        matched_days_by_station={s:int((paired[:,i]&np.isfinite(obs[:,i])).sum()) for i,s in enumerate(meta.station)},
        ridge_profiles_with_nodata=terrain.incomplete_profiles, locked_protocol_sha256=protocol_sha,
    ), ensure_ascii=False, indent=2)+'\n')
    print(summaries.query('cohort=="in_basin_high" and version=="R0"').round(3).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Directory containing the already locked protocol')
    opt = parser.parse_args()
    with (opt.output/'locked_protocol.json').open('rb') as handle:
        protocol_sha = hashlib.file_digest(handle,'sha256').hexdigest()
    if (opt.output/'execution.json').exists():
        raise SystemExit('This protocol has already been scored. Use a clean copy to verify reproduction.')
    execute(opt.output)
