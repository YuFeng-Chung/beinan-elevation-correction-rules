"""Compare lagged daily rainfall against the named RGNS QC reference gauges."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from run_rainfall import CODIS, RGNS, read_rain


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output')
    opt = parser.parse_args()
    rainfall, _ = read_rain()
    refs = pd.read_csv(RGNS / 'analysis/qc/E_日期錯位相關.csv')
    rows = []
    for gauge, reference in refs[['水利署站', '比對站']].itertuples(index=False, name=None):
        if reference == '下馬':
            files = sorted(CODIS.glob('下馬_*合併*雨量.csv'))
        else:
            code = {'關山': 'C0S890', '瑞和': 'C0SA40'}.get(reference, '*')
            files = sorted(CODIS.glob(f'{code}_{reference}_逐日_主要要素.csv'))
        if len(files) != 1:
            raise ValueError(f'Ambiguous reference data: {reference}: {files}')
        obs = pd.read_csv(files[0], parse_dates=['date'], index_col='date').P_mm
        obs = obs.mask(obs < 0).reindex(rainfall.index)
        # Use one valid-date mask for the three lags so the correlation comparison is matched.
        joined = pd.DataFrame({'gauge': rainfall[gauge], **{f'lag_{d}': obs.shift(d) for d in [-1, 0, 1]}})
        joined = joined.loc['2017-01-01':'2023-06-30'].dropna()
        fit = joined.corr().loc['gauge'].drop('gauge')
        rows.append(dict(gauge=gauge, reference=reference, matched_days=len(joined),
                         best_lag=int(fit.idxmax().split('_')[-1]), **fit.to_dict()))
    output = pd.DataFrame(rows)
    assert np.isfinite(output[['lag_-1','lag_0','lag_1']].to_numpy()).all()
    output.to_csv(opt.output, index=False)
    print(output.to_string(index=False))


if __name__ == '__main__':
    main()
