"""Paired event-block bootstrap and leave-one-event-out checks for fixed R1 predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ('daily_rmse', 'event_rmse', 'annual_abs_bias')
FIELDS = ('n_days', 'observed', 'base_total', 'adjusted_total', 'base_sse', 'adjusted_sse',
          'n_events', 'base_event_sse', 'adjusted_event_sse')


def make_blocks(year, windows):
    dates = pd.date_range(f'{year}-01-01', f'{year}-12-31')
    labels = pd.Series(-1, index=dates)
    for event, row in windows.iterrows():
        assert labels.loc[row.start:row.end].eq(-1).all()
        labels.loc[row.start:row.end] = event
    blocks = labels.ne(labels.shift()).cumsum().sub(1).rename('block')
    info = pd.DataFrame(dict(date=dates, block=blocks, event=labels)).groupby('block').agg(
        start=('date', 'min'), end=('date', 'max'), event=('event', 'first'), duration=('date', 'size')
    )
    assert info.duration.sum() == len(dates)
    return blocks, info


def block_totals(days, ids, info, base, adjusted):
    frame = days.set_index('date')[['observed', base, adjusted]].rename(
        columns={base: 'base_total', adjusted: 'adjusted_total'}
    )
    frame['block'] = ids.reindex(frame.index)
    assert frame.block.notna().all()
    frame['base_sse'] = (frame.base_total - frame.observed)**2
    frame['adjusted_sse'] = (frame.adjusted_total - frame.observed)**2
    groups = frame.groupby('block')
    panel = groups.sum().reindex(info.index, fill_value=0)
    panel['n_days'] = groups.size().reindex(info.index, fill_value=0)
    complete = info.event.ge(0) & panel.n_days.eq(info.duration)
    panel['n_events'] = complete.astype(int)
    panel['base_event_sse'] = ((panel.base_total - panel.observed)**2).where(complete, 0.0)
    panel['adjusted_event_sse'] = ((panel.adjusted_total - panel.observed)**2).where(complete, 0.0)
    return panel[list(FIELDS)].to_numpy()


def effects(totals):
    n, obs, base, adjusted, sse0, sse1, events, event_sse0, event_sse1 = totals.T
    assert (n > 0).all() and (events > 0).all() and (obs > 0).all()
    return np.stack([
        np.sqrt(sse1/n) - np.sqrt(sse0/n),
        np.sqrt(event_sse1/events) - np.sqrt(event_sse0/events),
        100*(np.abs(adjusted-obs)-np.abs(base-obs))/obs,
    ], axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('holdout_2008_2009', type=Path)
    parser.add_argument('coverage_2010_2014', type=Path)
    parser.add_argument('events_2010_2014', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = (args.output/'protocol.json').read_bytes()
    config = json.loads(raw)
    daily = pd.concat([pd.read_csv(path/'paired_daily.csv.gz', parse_dates=['date']) for path in
                       (args.holdout_2008_2009, args.coverage_2010_2014)], ignore_index=True)
    daily = daily[daily.target.isin(config['targets']) & daily.network.isin(config['networks'])]
    assert not daily.duplicated(['network','target','method','date']).any()
    windows = [
        pd.read_csv(args.holdout_2008_2009/'source_event_windows.csv', parse_dates=['start','end']),
        pd.read_csv(args.events_2010_2014/'source_event_windows.csv', parse_dates=['start','end']).query("definition == 'primary'"),
    ]
    windows = pd.concat(windows, ignore_index=True)
    rng = np.random.default_rng(config['seed'])
    block_index, block_info, draws = {}, {}, {}
    for year in config['years']:
        ids, info = make_blocks(year, windows[windows.start.dt.year.eq(year)])
        block_index[year], block_info[year] = ids, info
        draws[year] = rng.multinomial(len(info), np.repeat(1/len(info), len(info)), size=config['replications'])

    summaries, annual, removed = [], [], []
    keys = ['network','target','method']
    for names, panel in daily.groupby(keys):
        metadata = dict(zip(keys, names))
        for contrast, (base, adjusted) in [('r1_vs_r0', config['main_contrast']),
                                            ('coverage_vs_local', config['policy_sensitivity'])]:
            by_year, simulated, omitted = {}, [], []
            for year in config['years']:
                info = block_info[year]
                subset = panel[panel.year.eq(year)]
                totals = block_totals(subset, block_index[year], info, base, adjusted)
                assert totals[:, 0].sum() == len(subset)
                sums = totals.sum(axis=0)
                point = effects(sums[None, :])[0]
                by_year[year] = point
                simulated.append(effects(draws[year] @ totals))
                omissions = info[info.event.ge(0)]
                omit_effect = effects(sums - totals[omissions.index])
                omitted.append((year, omissions, omit_effect))
                annual.extend(dict(metadata, contrast=contrast, year=year, metric=metric,
                                   difference=value, days=int(sums[0]), complete_events=int(sums[6]))
                              for metric, value in zip(METRICS, point))
            years = len(by_year)
            point = np.mean(list(by_year.values()), axis=0)
            grouped = np.mean(simulated, axis=0)
            lo, hi = np.quantile(grouped, (0.025, 0.975), axis=0)
            summaries.extend(dict(metadata, contrast=contrast, metric=metric, difference=value,
                                  lower_95=lower, upper_95=upper, years=years)
                             for metric, value, lower, upper in zip(METRICS, point, lo, hi))
            for year, omissions, omit_effect in omitted:
                pooled_effect = point + (omit_effect - by_year[year])/years
                for block, annual_delta, pooled_delta in zip(omissions.itertuples(), omit_effect, pooled_effect):
                    removed.extend(dict(metadata, contrast=contrast, year=year, start=block.start, end=block.end,
                                        metric=metric, affected_year_difference=diff_year, mean_difference=diff_pool)
                                   for metric, diff_year, diff_pool in zip(METRICS, annual_delta, pooled_delta))

    pd.DataFrame(summaries).to_csv(args.output/'bootstrap_intervals.csv', index=False)
    pd.DataFrame(annual).to_csv(args.output/'annual_effects.csv', index=False)
    pd.DataFrame(removed).to_csv(args.output/'leave_event_out.csv.gz', index=False)
    pd.concat(block_info, names=['year','block']).reset_index().to_csv(args.output/'blocks.csv', index=False)
    (args.output/'execution.json').write_text(json.dumps({
        'protocol_sha256': hashlib.sha256(raw).hexdigest(),
        'rows': len(daily),
        'total_blocks': sum(map(len, block_info.values())),
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
