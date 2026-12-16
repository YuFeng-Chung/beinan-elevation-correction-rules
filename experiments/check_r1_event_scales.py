"""Compare R0 and R1 on matched days, source-defined rain events, and annual totals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_rainfall import metrics


def source_events(rain, definition, config):
    good = rain.notna().sum(axis=1).ge(config['minimum_reporting_core_gauges']).to_numpy()
    wet = rain.ge(definition['threshold_mm']).sum(axis=1).ge(config['wet_gauge_count']).to_numpy() & good
    hits = np.flatnonzero(wet)
    cuts = [
        i for i, (prev, after) in enumerate(zip(hits[:-1], hits[1:]), 1)
        if after-prev > definition['max_bridge_days']+1 or not good[prev:after+1].all()
    ]
    labels = pd.Series(-1, index=rain.index, name='event')
    windows = []
    for hits_in_event in np.split(hits, cuts):
        start, end = hits_in_event[[0, -1]]
        first, last = rain.index[[start, end]]
        if start == 0 or end == len(rain)-1 or first.year != last.year:
            continue
        event = len(windows)
        labels.iloc[start:end+1] = event
        windows.append(dict(event=event, start=first, end=last, duration=end-start+1, wet_days=len(hits_in_event)))
    return labels, pd.DataFrame(windows)


def compare(values):
    obs = values.observed.to_numpy()
    use = np.ones(len(values), dtype=bool)
    base, adjusted = (metrics(obs, values[method].to_numpy(), use) for method in ('r0', 'r1'))
    return dict(
        samples=len(values), observed_mm=obs.sum(), r0_rmse=base['rmse'], r1_rmse=adjusted['rmse'],
        delta_rmse=adjusted['rmse']-base['rmse'], r0_mae=base['mae'], r1_mae=adjusted['mae'],
        r0_rb=base['rb'], r1_rb=adjusted['rb'], delta_abs_rb=abs(adjusted['rb'])-abs(base['rb']),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history_run', type=Path)
    parser.add_argument('cross_year', type=Path)
    parser.add_argument('year_2014', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = (args.output/'protocol.json').read_bytes()
    config = json.loads(raw)
    years = config['years']
    sources = {year: args.history_run if year < 2012 else args.cross_year/str(year) for year in years}
    sources[2014] = args.year_2014
    rain = pd.concat([
        pd.read_csv(sources[y]/f'wra_{y}_daily.csv', index_col='date', parse_dates=True)
        for y in years
    ]).drop(columns=config['core_excluded'])
    assert rain.index.equals(pd.date_range(f'{years[0]}-01-01', f'{years[-1]}-12-31'))
    earlier = pd.read_csv(args.history_run/'test_daily.csv.gz', parse_dates=['date'])
    earlier = earlier.rename(columns={'retained_history': 'r1'})
    fields = ['date', 'network', 'method', 'target', 'observed', 'r0', 'r1']
    later = [pd.read_csv(sources[y]/'paired_daily.csv.gz', parse_dates=['date'], usecols=fields)
             for y in years if y >= 2012]
    data = pd.concat([earlier[fields], *later], ignore_index=True)
    data = data[data.network.isin(config['networks'])].copy()
    data['year'] = data.date.dt.year
    assert not data.duplicated(['network','method','target','date']).any()
    keys = ['network', 'method', 'target']
    annual, event_scores, event_values, intervals = [], [], [], []
    for names, group in data.groupby(keys):
        for year, panel in group.groupby('year'):
            annual.append(dict(zip(keys, names), year=year, **compare(panel)))
    for name, definition in config['events'].items():
        labels, windows = source_events(rain, definition, config)
        intervals.append(windows.assign(definition=name))
        durations = windows.set_index('event')['duration']
        data['event'] = data.date.map(labels)
        for names, group in data.groupby(keys):
            assigned = group[group.event.ge(0)]
            count = assigned.groupby('event').size()
            ids = count.index[count.eq(durations.loc[count.index])]
            selected = assigned[assigned.event.isin(ids)]
            events = selected.groupby('event', as_index=False).agg(
                year=('year','first'), observed=('observed','sum'), r0=('r0','sum'), r1=('r1','sum'),
                duration=('date','size'),
            )
            events = events.assign(**dict(zip(keys, names)), definition=name)
            event_values.append(events)
            for year, panel in events.groupby('year'):
                matching_days = selected[selected.year.eq(year)]
                np.testing.assert_allclose(panel[['observed','r0','r1']].sum(),
                                          matching_days[['observed','r0','r1']].sum())
                for scale, values in [('event_total', panel), ('days_in_events', matching_days)]:
                    event_scores.append(dict(zip(keys, names), definition=name, year=year,
                                             scale=scale, **compare(values)))
    pd.DataFrame(annual).to_csv(args.output/'annual_daily_scores.csv', index=False)
    pd.DataFrame(event_scores).to_csv(args.output/'matched_scale_scores.csv', index=False)
    pd.concat(event_values, ignore_index=True).to_csv(args.output/'event_totals.csv.gz', index=False)
    pd.concat(intervals, ignore_index=True).to_csv(args.output/'source_event_windows.csv', index=False)
    (args.output/'execution.json').write_text(json.dumps({
        'protocol_sha256': hashlib.sha256(raw).hexdigest(),
        'daily_station_configuration_rows': len(data),
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
