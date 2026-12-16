"""Practical test of the full decision rule as an a-priori switch (2026-12-09).

Question: if an engineer applies the rules BEFORE estimation (use the elevation multiplier / KED only
when the target is elevation-supported AND the nearest upper gauge is <=12 km), how does that compare
with always using terrain magnitude or never using it?

Data: per-case changes from the preregistered upper-gauge test (runs/20261208-upper-gauge-test-v1/scores.csv):
10 external stations not used to form the rules (+利嘉林道 as sensitivity), 3 source networks,
4 method families (R1 vs R0 for IDW/OK/distance; KED vs OK), 2017-01 to 2023-06.
Thresholds are the fixed 12/20 km from the rule (no tuning). Changes are relative to the no-terrain baseline,
so 'never' = 0 by construction.
Strategies: never (R0/OK) | always (R1/KED) | coverage guard (use if supported) |
            full rule (use if supported and upper gauge <=12 km; 12-20 km treated as 'do not use') |
            full rule, cautious-use (also use for 12-20 km) | oracle (best of the two per case, reference only).
Uncertainty: station-level bootstrap (resample stations with replacement, 5,000 draws).
Usage: python3 check_rule_switch_application.py <out_dir>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / 'runs' / '20261208-upper-gauge-test-v1' / 'scores.csv'
MET = {'daily': 'pct_daily', 'event': 'pct_event', 'bias': 'd_bias'}


def strategies(s):
    use_cov = s.support
    use_rule = s.support & (s.group == 'near')
    use_mid = s.support & s.group.isin(['near', 'middle'])
    out = {}
    for k, col in MET.items():
        x = s[col]
        out[('never', k)] = 0.0 * x
        out[('always', k)] = x
        out[('coverage_guard', k)] = x.where(use_cov, 0.0)
        out[('full_rule', k)] = x.where(use_rule, 0.0)
        out[('full_rule_middle_use', k)] = x.where(use_mid, 0.0)
        out[('oracle', k)] = x.clip(upper=0.0)
    return pd.DataFrame(out)


def summarize(s, tag):
    st = strategies(s)
    rows = []
    for strat in ['never', 'always', 'coverage_guard', 'full_rule', 'full_rule_middle_use', 'oracle']:
        r = dict(set=tag, strategy=strat, n_cases=len(s))
        for k in MET:
            v = st[(strat, k)]
            r[f'{k}_mean'] = v.mean(); r[f'{k}_worst'] = v.max()
            r[f'{k}_n_worse'] = int((v > 0).sum()); r[f'{k}_n_better'] = int((v < 0).sum())
        rows.append(r)
    return pd.DataFrame(rows), st


def bootstrap(s, a, b, k, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    st = strategies(s); diff = (st[(a, k)] - st[(b, k)]).groupby(s.station).mean()
    stations = diff.index.to_numpy(); per = diff.to_numpy()
    draws = np.array([per[rng.integers(0, len(per), len(per))].mean() for _ in range(n)])
    return dict(contrast=f'{a} - {b}', metric=k, mean=float(per.mean()), lo=float(np.percentile(draws, 2.5)),
                hi=float(np.percentile(draws, 97.5)), n_stations=len(per))


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    s_all = pd.read_csv(SRC)
    s = s_all[s_all.primary]
    summ, st = summarize(s, 'primary_10_stations')
    summ2, _ = summarize(s_all, 'incl_利嘉林道')
    pd.concat([summ, summ2]).to_csv(out / 'strategy_summary.csv', index=False)
    per = pd.concat([s.reset_index(drop=True), st.reset_index(drop=True).set_axis(['|'.join(c) for c in st.columns], axis=1)], axis=1)
    per.to_csv(out / 'per_case.csv', index=False)
    boot = [bootstrap(s, a, b, k) for (a, b) in [('full_rule', 'always'), ('full_rule', 'never'), ('coverage_guard', 'always')]
            for k in MET]
    pd.DataFrame(boot).to_csv(out / 'bootstrap_station.csv', index=False)
    # which station-network-family cases does the rule switch off, and what did it avoid / miss?
    off = s[~(s.support & (s.group == 'near'))]
    trade = dict(cases_switched_off=len(off),
                 avoided_daily_worsening=int((off.pct_daily > 0).sum()), missed_daily_gain=int((off.pct_daily < 0).sum()),
                 avoided_event_worsening=int((off.pct_event > 0).sum()), missed_event_gain=int((off.pct_event < 0).sum()))
    by_fam = s.assign(rule=np.where(s.support & (s.group == 'near'), 'use', 'off')).groupby(['family', 'rule'])[['pct_daily', 'pct_event', 'd_bias']].mean()
    by_fam.to_csv(out / 'by_family.csv')
    (out / 'manifest.json').write_text(json.dumps(dict(script='experiments/check_rule_switch_application.py', source=str(SRC.relative_to(HERE)),
        thresholds_km=[12, 20], period='2017-01..2023-06', n_primary_cases=len(s), tradeoff=trade), ensure_ascii=False, indent=2))
    pd.set_option('display.width', 220)
    cols = ['strategy', 'daily_mean', 'daily_worst', 'daily_n_worse', 'daily_n_better', 'event_mean', 'event_worst', 'event_n_worse',
            'bias_mean', 'bias_worst', 'bias_n_worse']
    print(summ[cols].round(2).to_string(index=False)); print(summ2[cols].round(2).to_string(index=False))
    print(pd.DataFrame(boot).round(2).to_string(index=False)); print(trade); print(by_fam.round(2))


if __name__ == '__main__':
    main()
