"""Out-of-sample test of the upper-gauge proximity hypothesis.

Hypothesis (formed on 2026-12-08 from 紅石/紅葉山/摩天, source LOSOCV and the two low-elevation
controls): within elevation support, terrain-magnitude adjustments (elevation multiplier R1,
KED elevation drift) help when the nearest retained gauge at or above the target elevation
("upper gauge") is close (<=12 km) and fail when it is far (>20 km).

Test stations: the external candidates NOT used to form the hypothesis.
Step 1 `protocol`: classify cases and write protocol.json (no scores computed).
Step 2 `score`  : compute scores, evaluate the pre-written criteria.
Usage: python3 check_upper_gauge_hypothesis.py protocol <out>; then ... score <out>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUNS = HERE / 'runs'
V2 = RUNS / '20261123-exploratory-v2'
USED = ['紅石', '摩天', '紅葉山', '南天池', '茶改東部分場', '東改班鳩分場']
DEV_FLAG = ['利嘉林道']  # target in earlier R1 attribution work -> sensitivity only
NETS = {'all_9': [], 'without_wulu': ['霧鹿'], 'without_xiangyang': ['向陽(2)']}
NEAR, FAR = 12.0, 20.0
PERIOD = ('2017-01-01', '2023-06-30')


def classify(out):
    from terrain import Terrain
    from run_rainfall import DEM
    st = pd.read_csv(V2 / 'source_station_inventory.csv').set_index('station')
    ext = pd.read_csv(V2 / 'external_station_inventory.csv')
    grid = pd.read_csv(V2 / 'grid_cells.csv')
    terrain = Terrain(DEM, np.vstack((st[['x', 'y']].to_numpy(), ext[['x', 'y']].to_numpy(), grid[['x', 'y']].to_numpy())))
    zt = terrain.features(ext[['x', 'y']].to_numpy())[:, 0]
    ext = ext.assign(dem_elevation_m=zt)
    rows = []
    for _, r in ext[~ext.station.isin(USED)].iterrows():
        for net, drop in NETS.items():
            k = st.drop(index=drop)
            z = k.dem_elevation_m
            up = k[z >= r.dem_elevation_m]
            d = np.hypot(up.x - r.x, up.y - r.y) / 1000
            km = float(d.min()) if len(up) else np.nan
            rows.append(dict(station=r.station, code=r['站號'], x=r.x, y=r.y, dem_elevation_m=r.dem_elevation_m,
                             network=net, support=bool(z.min() <= r.dem_elevation_m <= z.max()),
                             upper_gauge=up.index[int(np.argmin(d))] if len(up) else None, upper_km=km,
                             group='near' if km <= NEAR else ('far' if km > FAR else 'middle') if np.isfinite(km) else 'unsupported',
                             primary=r.station not in DEV_FLAG))
    cases = pd.DataFrame(rows)
    cases.to_csv(out / 'cases.csv', index=False)
    return cases


PROTOCOL = {
    'hypothesis': 'Within elevation support, R1 (vs R0) and KED (vs OK) improve when the upper gauge is <=12 km away and fail when >20 km.',
    'formed_from': 'experiments/runs/20261208-elevation-support-synthesis-v1 (紅石, 紅葉山, 摩天, source LOSOCV, 82S580, 72S200)',
    'test_stations': 'external candidates in 20261123-exploratory-v2 excluding ' + '、'.join(USED) + '; 利嘉林道 sensitivity only (used in earlier R1 attribution)',
    'prior_exposure': 'These stations were scored in the first-round method comparison (2017-2023/6), but never used to form or tune this hypothesis.',
    'period': PERIOD,
    'networks': NETS,
    'families': {'R1_IDW': 'IDW R1 vs R0 (v2 predictions)', 'R1_OK': 'OK R1 vs R0 (v2)', 'R1_distance': 'TSWRT(=pure distance) R1 vs R0 (v2)',
                 'KED_vs_OK': 'KED elevation drift vs v2 OK R0; residual exponential variogram fitted on sources over the period; <4 gauges -> OK'},
    'metrics': ['daily RMSE %change', 'event-total RMSE %change (source events: >=2 core gauges >=1 mm, bridge 1 day, >=5 reporting, core excludes 向陽(2)/霧鹿; complete events only)',
                'abs cumulative bias change (pp)'],
    'groups': {'near': 'upper_km <= 12', 'middle': '12 < upper_km <= 20 (reported, not in test)', 'far': 'upper_km > 20'},
    'criteria (each reported pass/fail; hypothesis supported if C1-C4 all pass for pooled primary cases)': {
        'C1': 'median daily RMSE %change: near < far',
        'C2': 'share of cases with daily RMSE improved: near > far',
        'C3': 'median event RMSE %change: near < far',
        'C4': 'Spearman(upper_km, daily RMSE %change) > 0 over supported primary cases',
        'C5 (secondary)': 'median abs-bias change: near < far',
    },
    'caveat': 'Test targets are mostly low/mid elevation (200-800 m); effects may be small.',
}


AMENDMENT = {
    'id': 'A1', 'written': '2026-12-08, before any score was computed',
    'reason': 'v2 independent_daily stores R1 only for TSWRT (pure distance); IDW/OK R1 absent.',
    'change': 'R1_IDW and R1_OK recomputed in this script with the paper\'s R1 equation (run_1208 fit_amplitude/amplitude_factors, '
              'pairwise log-mean ratio vs elevation difference over the period, IDW p=3 as selected in v2, OK exponential variogram '
              'fitted on retained sources over the period). R1_distance keeps v2 stored predictions. KED fallback = recomputed OK R0. '
              'Groups, metrics and criteria unchanged.',
}


def score(out):
    import check_ked_benchmark as K
    from check_r1_event_scales import source_events
    cases = pd.read_csv(out / 'cases.csv')
    st = pd.read_csv(V2 / 'source_station_inventory.csv').set_index('station')
    rain = pd.read_csv(V2 / 'rain_analysis_mm.csv', parse_dates=['date']).set_index('date')[st.index].loc[PERIOD[0]:PERIOD[1]]
    d = pd.read_csv(V2 / 'independent_daily.csv.gz', parse_dates=['date'])
    d = d[d.station.isin(cases.station.unique()) & d.version.isin(['R0', 'R1']) & d.method.eq('TSWRT')]
    ev_cfg = json.loads((RUNS / '20261124-r1-event-scales-v1/protocol.json').read_text())
    ev_dates, windows = source_events(rain.drop(columns=ev_cfg['core_excluded']), ev_cfg['events']['primary'], ev_cfg)
    dur = windows.set_index('event').duration
    import run_1208_qc_aligned_integration as R
    twi = st.twi_500m.to_dict(); elev = st.dem_elevation_m.to_dict()
    rows = []
    for (stn, net), c in cases.groupby(['station', 'network']):
        c = c.iloc[0]
        sub = d[(d.station == stn) & (d.configuration == net) & (d.method == 'TSWRT')]
        wide = sub.pivot_table(index='date', columns='version', values='predicted')
        obs = sub.drop_duplicates('date').set_index('date').observed.reindex(wide.index)
        keep = [s for s in st.index if s not in NETS[net]]
        xy = st.loc[keep, ['x', 'y']].to_numpy(float); z = st.loc[keep, 'dem_elevation_m'].to_numpy(float)
        # amendment A1: IDW/OK R0-R1 recomputed here (v2 stored R1 only for TSWRT)
        vals = rain[keep]
        coords = pd.DataFrame(np.vstack([xy, [c.x, c.y]]), index=keep + [stn], columns=['X', 'Y'])
        sc = np.ones(4)
        sc[1] = np.median([abs(elev[a] - elev[b]) for i, a in enumerate(keep) for b in keep[i + 1:]])
        sc[3] = np.median([abs(twi[a] - twi[b]) for i, a in enumerate(keep) for b in keep[i + 1:]])
        amp = R.fit_amplitude(keep, vals, elev, twi, sc)
        el = dict(elev); el[stn] = c.dem_elevation_m; tw = dict(twi); tw[stn] = np.nan
        adj = R.amplitude_factors(stn, keep, 'R1', amp, el, tw)
        sample = vals.loc[wide.index].to_numpy(float)
        dist = np.hypot(xy[:, 0] - c.x, xy[:, 1] - c.y)
        w_idw = R.distance_weight(dist, 3)
        okm = R.fit_variogram(keep, vals, coords, 'exponential')
        okv = vals.loc[wide.index]
        ok0 = R.ok_predict(stn, keep, okv, coords, okm, 'exponential')
        ok1 = R.ok_predict(stn, keep, okv, coords, okm, 'exponential', adj)
        model = K.fit_resid_variogram(vals.to_numpy(float), z, xy)
        ked = K.ked_predict(sample, xy, z, np.array([c.x, c.y]), c.dem_elevation_m, model, ok0)
        panel = pd.DataFrame({'observed': obs, 'IDW_R0': R.weighted_predict(sample, w_idw),
                              'IDW_R1': R.weighted_predict(sample, w_idw, adj),
                              'OK_R0': ok0, 'OK_R1': ok1,
                              'D_R0': wide['R0'], 'D_R1': wide['R1'], 'KED': ked}, index=wide.index).dropna()
        panel['event'] = ev_dates.reindex(panel.index).fillna(-1).astype(int).to_numpy()
        cnt = panel[panel.event >= 0].event.value_counts()
        full = [e for e in cnt.index if cnt[e] == dur[e]]
        ev = panel[panel.event.isin(full)].groupby('event').sum(numeric_only=True)
        for fam, var, base in [('R1_IDW', 'IDW_R1', 'IDW_R0'), ('R1_OK', 'OK_R1', 'OK_R0'),
                               ('R1_distance', 'D_R1', 'D_R0'), ('KED_vs_OK', 'KED', 'OK_R0')]:
            b, v = K.rmse(panel.observed, panel[base]), K.rmse(panel.observed, panel[var])
            eb, ev_ = K.rmse(ev.observed, ev[base]), K.rmse(ev.observed, ev[var])
            rows.append(dict(station=stn, network=net, family=fam, group=c.group, upper_km=c.upper_km, support=c.support,
                             primary=c.primary, days=len(panel), events=len(ev),
                             pct_daily=100 * (v - b) / b, pct_event=100 * (ev_ - eb) / eb,
                             d_bias=K.abs_bias(panel.observed, panel[var]) - K.abs_bias(panel.observed, panel[base])))
    res = pd.DataFrame(rows); res.to_csv(out / 'scores.csv', index=False)

    def evaluate(x):
        n, f = x[x.group == 'near'], x[x.group == 'far']
        sup = x[x.support & x.upper_km.notna()]
        r = dict(n_near=len(n), n_far=len(f),
                 med_daily_near=n.pct_daily.median(), med_daily_far=f.pct_daily.median(),
                 imp_daily_near=(n.pct_daily < 0).mean(), imp_daily_far=(f.pct_daily < 0).mean(),
                 med_event_near=n.pct_event.median(), med_event_far=f.pct_event.median(),
                 med_bias_near=n.d_bias.median(), med_bias_far=f.d_bias.median(),
                 spearman=sup[['upper_km', 'pct_daily']].corr('spearman').iloc[0, 1])
        r.update(C1=r['med_daily_near'] < r['med_daily_far'], C2=r['imp_daily_near'] > r['imp_daily_far'],
                 C3=r['med_event_near'] < r['med_event_far'], C4=r['spearman'] > 0, C5=r['med_bias_near'] < r['med_bias_far'])
        return r
    ev_rows = [dict(scope='pooled_primary', **evaluate(res[res.primary]))]
    ev_rows += [dict(scope=f'family:{fam}', **evaluate(g)) for fam, g in res[res.primary].groupby('family')]
    ev_rows += [dict(scope='pooled_incl_利嘉林道', **evaluate(res))]
    e = pd.DataFrame(ev_rows); e.to_csv(out / 'evaluation.csv', index=False)
    pd.set_option('display.width', 250)
    print(res.round(1).to_string(index=False)); print(e.round(2).to_string(index=False))


def main():
    step, out = sys.argv[1], Path(sys.argv[2])
    if step == 'protocol':
        out.mkdir(parents=True, exist_ok=False)
        cases = classify(out)
        raw = json.dumps(PROTOCOL, ensure_ascii=False, indent=2).encode()
        (out / 'protocol.json').write_bytes(raw)
        (out / 'protocol.sha256').write_text(hashlib.sha256(raw).hexdigest() + '\n')
        print(cases.to_string(index=False))
    else:
        raw = (out / 'protocol.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == (out / 'protocol.sha256').read_text().strip()
        am = out / 'protocol_amendment.json'
        if not am.exists():
            am.write_text(json.dumps(AMENDMENT, ensure_ascii=False, indent=2))
        score(out)


if __name__ == '__main__':
    main()
