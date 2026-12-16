"""Decompose the fixed Hongyeshan R1 scores into ordinary and heavy-rain days."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_rainfall import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('factor_run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    daily = pd.read_csv(args.factor_run / 'paired_daily.csv.gz', parse_dates=['date'])
    earlier = daily[daily.date.dt.year.isin([2015, 2016])]
    summaries, months, heavy_days = [], [], []
    for network, frame in earlier.groupby('network'):
        obs = frame.observed.to_numpy()
        heavy = obs >= 50
        month = frame.date.dt.to_period('M')
        assert len(obs) == 692 and heavy.sum() == 17
        for method in ('distance', 'idw', 'kriging'):
            r0, r1 = frame[method].to_numpy(), frame[f'{method}_r1'].to_numpy()
            change = (r1 - obs) ** 2 - (r0 - obs) ** 2
            np.testing.assert_allclose(change.sum(), change[heavy].sum() + change[~heavy].sum())
            for stratum, select in [('all', np.ones(len(obs), bool)), ('below_50mm', ~heavy), ('at_least_50mm', heavy)]:
                base = metrics(obs, r0, select)
                adjusted = metrics(obs, r1, select)
                summaries.append(dict(
                    network=network, method=method, stratum=stratum, days=base['days'],
                    r0_rmse=base['rmse'], r1_rmse=adjusted['rmse'], delta_rmse=adjusted['rmse']-base['rmse'],
                    observed_total=obs[select].sum(),
                    r0_rb=base['rb'], r1_rb=adjusted['rb'], delta_sse=change[select].sum(),
                ))
            for excluded in month.unique():
                removed = month.eq(excluded).to_numpy()
                before = metrics(obs, r0, ~removed)
                after = metrics(obs, r1, ~removed)
                months.append(dict(network=network, method=method, excluded_month=str(excluded),
                                   delta_rmse=after['rmse']-before['rmse'],
                                   delta_sse_removed=change[removed].sum(), heavy_days_removed=(heavy & removed).sum()))
            heavy_days.append(pd.DataFrame(
                dict(network=network, method=method, date=frame.date[heavy], observed=obs[heavy],
                     r0=r0[heavy], r1=r1[heavy], delta_sse=change[heavy])
            ))
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(summaries).to_csv(args.output / 'rain_strata.csv', index=False)
    pd.DataFrame(months).to_csv(args.output / 'leave_month_out.csv', index=False)
    pd.concat(heavy_days, ignore_index=True).to_csv(args.output / 'heavy_days.csv', index=False)


if __name__ == '__main__':
    main()
