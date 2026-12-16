"""Change calibration geography while holding same-day interpolation weights fixed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from check_r1_event_scales import source_events
from run_adaptive_distance import GeometryFold
from run_locked_holdout import read_targets
from run_rainfall import DEM, basin_grid, metrics, spatial_data
from terrain import Terrain


def fit_variant(fit, geo, training, target, fold, variant):
    local = GeometryFold(fit, geo, training, [target])
    slope = np.polyfit(local.g[:, 0]/1000, np.log(local.background['R1'][0]), 1)[0]
    fold.background[variant] = (np.exp(slope*fold.g[:, 0]/1000), np.exp(slope*fold.t[:, 0]/1000))
    return slope


def calibration_record(geo, training, target, variant, slope, station_names, action):
    heights = geo[2][training, 0]
    return dict(variant=variant, log_multiplier_per_km=slope, action=action,
                target_elevation_m=geo[3][target, 0], minimum_source_elevation_m=heights.min(),
                maximum_source_elevation_m=heights.max(),
                calibration_stations='、'.join(station_names[training]),
                furthest_km=geo[1][target, training].max()/1000)


def local_calibrations(fit, geo, keep, target, fold, sizes, station_names, fallbacks):
    rows = []
    nearest = keep[np.argsort(geo[1][target, keep], kind='stable')]
    for size in sizes:
        training = nearest[:size]
        variant = f'local_{size}'
        slope = fit_variant(fit, geo, training, target, fold, variant)
        rows.append(calibration_record(geo, training, target, variant, slope, station_names, 'nearest'))
    global_slope = np.polyfit(fold.g[:, 0]/1000, np.log(fold.background['R1'][0]), 1)[0]
    rows.append(calibration_record(geo, keep, target, 'R1', global_slope, station_names, 'all_retained'))
    if not fallbacks:
        return rows

    primary_size = sizes[0]
    local_variant = f'local_{primary_size}'
    training = nearest[:primary_size].copy()
    height = geo[3][target, 0]
    source_height = geo[2][:, 0]
    action = 'nearest_brackets'
    alternate = None
    if height > source_height[training].max():
        alternate = nearest[source_height[nearest] >= height]
    elif height < source_height[training].min():
        alternate = nearest[source_height[nearest] <= height]
    if alternate is not None and alternate.size:
        training[-1] = alternate[0]
        action = 'replaced_furthest'

    for fallback in fallbacks:
        variant = f'coverage_{fallback.lower()}'
        if alternate is not None and not alternate.size:
            fold.background[variant] = fold.background[fallback]
            rows.append(calibration_record(geo, keep, target, variant,
                                           0.0 if fallback == 'R0' else global_slope,
                                           station_names, f'fallback_{fallback.lower()}'))
        elif action == 'nearest_brackets':
            fold.background[variant] = fold.background[local_variant]
            rows.append(calibration_record(geo, training, target, variant,
                                           rows[0]['log_multiplier_per_km'], station_names, action))
        else:
            assert source_height[training].min() <= height <= source_height[training].max()
            slope = fit_variant(fit, geo, training, target, fold, variant)
            rows.append(calibration_record(geo, training, target, variant, slope, station_names, action))
    return rows


def score(panel, variants):
    rows = []
    observed = panel.observed.to_numpy()
    eligible = np.ones(len(panel), dtype=bool)
    for variant in variants:
        values = metrics(observed, panel[variant].to_numpy(), eligible)
        rows.append(dict(variant=variant, days=values['days'], rmse=values['rmse'],
                         mae=values['mae'], rb=values['rb']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('history_run', type=Path)
    parser.add_argument('cross_year', type=Path)
    parser.add_argument('year_2014', type=Path)
    parser.add_argument('event_run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = (args.output/'protocol.json').read_bytes()
    config = json.loads(raw)
    settings = json.loads((args.year_2014/'protocol.json').read_text())
    assert config['calibration'] == settings['calibration']
    sizes = [config['primary_nearest_gauges'], *config['sensitivity_nearest_gauges']]
    fallbacks = config.get('coverage_fallbacks', [])
    variants = ['r0', 'r1', *[f'local_{size}' for size in sizes], *[f'coverage_{v.lower()}' for v in fallbacks]]
    station_table = pd.read_csv(args.baseline/'source_station_inventory.csv').set_index('station')
    historical = pd.read_csv(args.baseline/'rain_analysis_mm.csv', index_col='date', parse_dates=True)
    fit = historical.loc[pd.date_range(*config['calibration']), station_table.index].to_numpy()
    target_config = {'targets': [
        dict(code=code, station=name, cohort='in_basin_high' if name in settings['primary_domain'] else 'out_of_basin_high')
        for code, name in settings['targets'].items()
    ]}
    targets, _ = read_targets(target_config, pd.date_range('2014-01-01', periods=1))
    source_xy, target_xy = station_table[['x','y']].to_numpy(), targets[['x','y']].to_numpy()
    terrain = Terrain(DEM, np.vstack([source_xy, target_xy, basin_grid()[0]]))
    geo = spatial_data(terrain, target_xy, source_xy)
    source_paths = {
        2010: args.history_run, 2011: args.history_run, 2012: args.cross_year/'2012',
        2013: args.cross_year/'2013', 2014: args.year_2014,
    }
    new_yearbooks = config.get('new_yearbook_holdout', False)
    inputs = {
        year: pd.read_csv(
            (args.output if new_yearbooks else source_paths[year])/f'wra_{year}_daily.csv',
            index_col='date', parse_dates=True,
        )
        for year in config['years']
    }
    assert all(table.columns.equals(station_table.index) for table in inputs.values())
    refs = {}
    if new_yearbooks:
        event_config = json.loads((args.event_run/'protocol.json').read_text())
        core = pd.concat(inputs.values()).drop(columns=event_config['core_excluded'])
        assert core.index.equals(pd.date_range(core.index[0], core.index[-1]))
        event_dates, windows = source_events(core, event_config['events']['primary'], event_config)
        event_dates = event_dates[event_dates.ge(0)]
        windows.to_csv(args.output/'source_event_windows.csv', index=False)
        windows = windows.set_index('event')
        for year, table in inputs.items():
            inventory, observed = read_targets(target_config, table.index)
            refs[year] = pd.DataFrame(observed, index=table.index, columns=inventory.station)
    else:
        windows = pd.read_csv(args.event_run/'source_event_windows.csv', parse_dates=['start','end'])
        windows = windows[windows.definition.eq('primary')].set_index('event')
        event_dates = pd.concat([
            pd.Series(event, index=pd.date_range(row.start, row.end))
            for event, row in windows.iterrows()
        ])
        earlier = pd.read_csv(args.history_run/'test_daily.csv.gz', parse_dates=['date'])
        earlier = earlier.rename(columns={'retained_history':'r1'})
        refs = {2010: earlier[earlier.year.eq(2010)], 2011: earlier[earlier.year.eq(2011)]}
        refs.update({year: pd.read_csv(source_paths[year]/'paired_daily.csv.gz', parse_dates=['date'])
                     for year in (2012, 2013, 2014)})
    assert event_dates.index.is_unique

    coefficients, raw_scores, daily = [], [], []
    for network in config['networks']:
        keep = np.flatnonzero(~station_table.index.isin(settings['networks'][network]))
        for i, station in enumerate(targets.station):
            fold = GeometryFold(fit, geo, keep, [i])
            coefficients.extend(dict(network=network, target=station, **row) for row in
                                local_calibrations(fit, geo, keep, i, fold, sizes, station_table.index, fallbacks))
            for method, definition in settings['models'].items():
                for year, table in inputs.items():
                    if new_yearbooks:
                        frame = refs[year][station].dropna().rename('observed').rename_axis('date').reset_index()
                    else:
                        ref = refs[year].query('network == @network and target == @station and method == @method')
                        frame = ref[['date','observed']].copy()
                    frame = frame.assign(network=network, target=station, method=method, year=year)
                    index = table.index.get_indexer(frame.date)
                    assert (index >= 0).all()
                    for variant in variants:
                        prediction = fold.predict(*definition, variant.upper() if variant in ('r0','r1') else variant,
                                                  fixed=True, daily_inputs=table.to_numpy()[:, keep])
                        frame[variant] = prediction[index, 0]
                    if not new_yearbooks:
                        np.testing.assert_allclose(frame[['r0','r1']], ref[['r0','r1']])
                    assert frame[variants].notna().all().all()
                    frame['event'] = frame.date.map(event_dates)
                    counts = frame.event.value_counts()
                    kept_events = counts.index[counts.eq(windows.loc[counts.index, 'duration'])]
                    events = frame[frame.event.isin(kept_events)].groupby('event')[['observed',*variants]].sum()
                    for scale, panel in [('annual_daily', frame), ('event_total', events)]:
                        raw_scores.extend(dict(year=year, network=network, target=station, method=method,
                                               scale=scale, **row) for row in score(panel, variants))
                    daily.append(frame)
    pd.DataFrame(coefficients).to_csv(args.output/'coefficients.csv', index=False)
    pd.DataFrame(raw_scores).to_csv(args.output/'scores.csv', index=False)
    frame = pd.concat(daily, ignore_index=True)
    frame.to_csv(args.output/'paired_daily.csv.gz', index=False)
    (args.output/'execution.json').write_text(json.dumps({
        'protocol_sha256': hashlib.sha256(raw).hexdigest(),
        'paired_station_configuration_days': len(frame),
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
