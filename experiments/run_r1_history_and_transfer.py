"""Separate outage-time inputs from R1 calibration, then test fixed R1 rules."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_adaptive_distance import GeometryFold
from run_locked_holdout import read_targets
from run_rainfall import DEM, basin_grid, metrics, spatial_data
from terrain import Terrain


def rule_inputs(source, distances, source_height, target_height):
    present = np.isfinite(source)
    max_height = np.max(np.where(present, source_height, -np.inf), axis=1)
    closest = np.argsort(np.where(present, distances, np.inf), axis=1, kind='stable')[:, :3]
    supported = max_height >= target_height
    wet = np.median(np.take_along_axis(source, closest, axis=1), axis=1) >= 20
    return {
        'elevation_supported': supported,
        'source_rain_ge_20': wet,
        'both_conditions': supported & wet,
    }


def predict_year(year, yearbook, stations, fit, cases, settings, config, terrain, full_targets):
    dates = pd.date_range(f'{year}-01-01', f'{year}-12-31')
    inputs = pd.read_csv(yearbook / f'wra_{year}_daily.csv', index_col='date', parse_dates=True)
    assert inputs.index.equals(dates) and inputs.columns.equals(stations.index)
    targets, observations = read_targets(full_targets, dates)
    geo = spatial_data(terrain, targets[['x', 'y']].to_numpy(), stations[['x', 'y']].to_numpy())
    target_indices = np.arange(len(targets))
    complete = GeometryFold(fit, geo, np.arange(len(stations)), target_indices)
    full_sources, full_target = complete.background['R1']
    records, coefficients = [], []
    for network in config['network_scenarios']:
        keep = np.flatnonzero(~stations.index.isin(cases[network]))
        fold = GeometryFold(fit, geo, keep, target_indices)
        fold.background['R1_full_history'] = (full_sources[keep], full_target)
        same_day = inputs.to_numpy()[:, keep]
        for variant in ('R1', 'R1_full_history'):
            per_km = np.polyfit(fold.g[:, 0] / 1000, np.log(fold.background[variant][0]), 1)[0]
            coefficients.append(dict(network=network, version=variant, log_multiplier_per_km=per_km))
        gates = [rule_inputs(same_day, fold.d[i], fold.g[:, 0], fold.t[i, 0]) for i in target_indices]
        for method, specification in settings.items():
            predictions = {
                'r0': fold.predict(*specification, 'R0', daily_inputs=same_day),
                'retained_history': fold.predict(*specification, 'R1', fixed=True, daily_inputs=same_day),
                'full_history': fold.predict(*specification, 'R1_full_history', fixed=True, daily_inputs=same_day),
            }
            for i, station in enumerate(targets.station):
                valid = np.isfinite(observations[:, i])
                assert all(np.isfinite(p[valid, i]).all() for p in predictions.values())
                records.append(pd.DataFrame(dict(
                    year=year, date=dates[valid], network=network, method=method, target=station,
                    observed=observations[valid, i],
                    **{variant: p[valid, i] for variant, p in predictions.items()},
                    **{rule: gate[valid] for rule, gate in gates[i].items()},
                )))
    return pd.concat(records, ignore_index=True), coefficients


def score(frame, variants):
    records = []
    keys = ['year', 'network', 'method', 'target']
    for group, panel in frame.groupby(keys):
        obs = panel.observed.to_numpy()
        for stratum, mask in [('all', np.ones(len(panel), bool)), ('heavy', obs >= 50)]:
            r0 = metrics(obs, panel.r0.to_numpy(), mask)
            for variant in variants:
                result = metrics(obs, panel[variant].to_numpy(), mask)
                records.append(dict(
                    zip(keys, group), stratum=stratum, variant=variant, days=result['days'],
                    rmse=result['rmse'], rb=result['rb'], delta_rmse=result['rmse']-r0['rmse'],
                    delta_abs_rb=abs(result['rb'])-abs(r0['rb']),
                ))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('yearbook_2012_2013', type=Path)
    parser.add_argument('yearbook_2014', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = (args.output / 'protocol.json').read_bytes()
    config = json.loads(raw)
    settings = json.loads((args.yearbook_2014 / 'protocol.json').read_text())
    assert set(config['development_years']).isdisjoint(config['test_years'])
    assert config['test_primary_target'] not in config['development_targets']
    assert config['history_calibration'] == settings['calibration']
    stations = pd.read_csv(args.baseline / 'source_station_inventory.csv').set_index('station')
    historical = pd.read_csv(args.baseline / 'rain_analysis_mm.csv', index_col='date', parse_dates=True)
    calibration = pd.date_range(*config['history_calibration'])
    fit = historical.loc[calibration, stations.index].to_numpy()
    targets = {'targets': [
        dict(code=code, station=station,
             cohort='in_basin_high' if station in settings['primary_domain'] else 'out_of_basin_high')
        for code, station in settings['targets'].items()
    ]}
    meta, _ = read_targets(targets, pd.date_range('2014-01-01', periods=1))
    terrain = Terrain(DEM, np.vstack([stations[['x','y']], meta[['x','y']], basin_grid()[0]]))
    directory = {2012: args.yearbook_2012_2013/'2012', 2013: args.yearbook_2012_2013/'2013',
                 2014: args.yearbook_2014}

    def year_predictions(year):
        return predict_year(year, directory.get(year, args.output), stations, fit, settings['networks'],
                            settings['models'], config, terrain, targets)

    dev_results = [year_predictions(year) for year in config['development_years']]
    development = pd.concat([frame for frame, _ in dev_results], ignore_index=True)
    for year in config['development_years']:
        previous = pd.read_csv(directory[year]/'paired_daily.csv.gz', parse_dates=['date'])
        join = ['network','method','target','date']
        frame = development.loc[development.year.eq(year)].merge(previous, on=join, validate='one_to_one',
                                                               suffixes=('', '_previous'))
        assert len(frame) == int(development.year.eq(year).sum())
        np.testing.assert_allclose(frame[['observed', 'r0', 'retained_history']],
                                   frame[['observed_previous', 'r0_previous', 'r1']])
    history_variants = ['r0', 'retained_history', 'full_history']
    pd.DataFrame(dev_results[0][1]).to_csv(args.output/'history_coefficients.csv', index=False)
    score(development, history_variants).to_csv(args.output/'experiment_23_history_scores.csv', index=False)

    candidates = config['gate_candidates']
    for rule in candidates:
        development[rule+'_forecast'] = np.where(development[rule], development.retained_history, development.r0)
    train_panel = development[development.target.isin(config['development_targets'])]
    training_scores = score(train_panel, [rule+'_forecast' for rule in candidates])
    ranked = training_scores.query("stratum == 'all'").groupby('variant', as_index=False)[
        ['delta_rmse','delta_abs_rb']
    ].mean()
    ranked['qualifies'] = ranked.delta_rmse.lt(0) & ranked.delta_abs_rb.lt(0)
    ranked = ranked.sort_values(['qualifies','delta_rmse','delta_abs_rb','variant'],
                               ascending=[False, True, True, True])
    ranked.to_csv(args.output/'experiment_24_development_ranking.csv', index=False)
    winner = ranked.iloc[0]
    selection = dict(rule=winner.variant.removesuffix('_forecast'), qualifies=bool(winner.qualifies),
                     protocol_sha256=hashlib.sha256(raw).hexdigest())
    (args.output/'experiment_24_selected_rule.json').write_text(json.dumps(selection, indent=2)+'\n')
    test = pd.concat([year_predictions(year)[0] for year in config['test_years']], ignore_index=True)
    test['selected_rule'] = np.where(test[selection['rule']], test.retained_history, test.r0)
    score(test, [*history_variants, 'selected_rule']).to_csv(args.output/'experiment_24_test_scores.csv', index=False)
    test.to_csv(args.output/'test_daily.csv.gz', index=False)
    (args.output/'execution.json').write_text(json.dumps({
        'development_corroborated_daily_predictions': len(development),
        'test_daily_predictions': len(test),
        'protocol_sha256': selection['protocol_sha256'],
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
