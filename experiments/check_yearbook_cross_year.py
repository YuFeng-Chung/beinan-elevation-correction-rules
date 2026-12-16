"""Compare fixed yearbook results and repeat on days with all source readings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_rainfall import metrics


def complete_source_scores(run, year, threshold):
    source = pd.read_csv(run / f'wra_{year}_daily.csv', parse_dates=['date']).set_index('date')
    daily = pd.read_csv(run / 'paired_daily.csv.gz', parse_dates=['date'])
    complete = daily[daily.date.isin(source.dropna().index)]
    records = []
    for keys, frame in complete.groupby(['network', 'method', 'target']):
        observed = frame.observed.to_numpy()
        for stratum, use in [('all', np.ones(len(frame), dtype=bool)), ('heavy', observed >= threshold)]:
            before = metrics(observed, frame.r0.to_numpy(), use)
            after = metrics(observed, frame.r1.to_numpy(), use)
            records.append(dict(
                year=year, network=keys[0], method=keys[1], target=keys[2], stratum=stratum,
                days=before['days'], r0_rmse=before['rmse'], r1_rmse=after['rmse'],
                r0_rb=before['rb'], r1_rb=after['rb'], delta_rmse=after['rmse']-before['rmse'],
                delta_abs_rb=abs(after['rb'])-abs(before['rb']),
            ))
    return pd.DataFrame(records)


def write_effects(tables, output):
    effects = pd.concat(tables, ignore_index=True)
    effects['rmse_improved'] = effects.delta_rmse.lt(0)
    effects['absolute_bias_improved'] = effects.delta_abs_rb.lt(0)
    effects['both_improved'] = effects.rmse_improved & effects.absolute_bias_improved
    effects.to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cross_year', type=Path)
    parser.add_argument('year_2014', type=Path)
    args = parser.parse_args()
    runs = [(2012, args.cross_year/'2012'), (2013, args.cross_year/'2013'), (2014, args.year_2014)]
    write_effects([pd.read_csv(run/'paired_effects.csv').assign(year=year) for year, run in runs],
                  args.cross_year/'cross_year_effects.csv')
    write_effects([complete_source_scores(run, year, 50) for year, run in runs],
                  args.cross_year/'complete_source_day_effects.csv')


if __name__ == '__main__':
    main()
