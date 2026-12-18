"""Paper-2 figures (Chinese and English). Usage: python3 plot_paper2_figures.py <zh|en> [fig numbers...]
Chinese -> ../Figure/20261208_地形雨量機制/ ; English -> ../Figure/20261208_地形雨量機制/en/
Figures 1-7: terrain-rainfall mechanism; 8-12: limits of terrain-only estimation; 13: failure map;
15: a-priori rule switch on independent gauges (E4); 16: gauge placement vs number (E13).
All panels read saved run outputs (experiments/runs/...), except Fig. 7 which recomputes daily ratios
from the CODiS files (run from the 00Call4Paper mount so ../1-1測站不足_第一篇 resolves)."""
import sys, glob, zipfile
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; RUNS = HERE / 'runs'
LANG = sys.argv[1] if len(sys.argv) > 1 else 'zh'
ZH = LANG == 'zh'
OUT = HERE.parent / 'Figure' / '20261208_地形雨量機制' / ('' if ZH else 'en'); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'Noto Sans CJK JP', 'DejaVu Sans'] if ZH else ['DejaVu Sans'],
                     'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.edgecolor': '#666666',
                     'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666', 'savefig.dpi': 600})
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TX2 = '#666666'
L = lambda zh, en: zh if ZH else en
REG = {'NE_monsoon': ('東北季風', 'Northeast\nmonsoon'), 'Meiyu': ('梅雨', 'Mei-yu'), 'Summer_light': ('夏季弱雨', 'Light\nsummer\nrain'),
       'Summer_heavy': ('夏季非颱風大雨', 'Heavy\nnon-typhoon\nsummer rain'), 'Typhoon': ('颱風', 'Typhoon'),
       'Typhoon_invading': ('颱風（侵臺）', 'Landfalling\ntyphoon'), 'Typhoon_noninvading': ('颱風（未侵臺）', 'Non-\nlandfalling\ntyphoon')}
R = lambda k: REG[k][0] if ZH else REG[k][1]
STN = {'紅石': 'Hongshi', '紅葉山': 'Hongyeshan', '摩天': 'Motian', '向陽(2)': 'Xiangyang(2)', '向陽': 'Xiangyang', '南天池': 'Nantianchi',
       '新武(3)': 'Xinwu(3)', '鹿野': 'Luye', '鹿鳴橋': 'Lumingqiao', '霧鹿': 'Wulu', '下馬': 'Xiama', '瑞和': 'Ruihe', '池上': 'Chishang',
       '關山': 'Guanshan', '七塊厝': 'Qikuaicuo', '豐南': 'Fengnan', '東改賓朗果園': 'Binlang', '檳榔四格山': 'Binlangsige', '利嘉': 'Lijia'}
S = lambda n: n if ZH else STN.get(n, n)
WRA9 = ['武陵', '霧鹿', '新武(3)', '向陽(2)', '上里', '台東(7)', '電光', '鹿鳴橋', '利吉國小']
HI = {'紅石(C0S760)': '紅石', '紅葉山(C0S680)': '紅葉山', '摩天(C1S670)': '摩天', '向陽(2)': '向陽(2)'}


def disk_tpi(z, res, radius_m=5000.0):
    """TPI with a circular window of radius 5 km (same definition as the station TPI5, 2026-12-11; was a 25x25 square)."""
    from scipy.signal import fftconvolve
    r = int(round(radius_m / res)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; k = (xx ** 2 + yy ** 2 <= r ** 2).astype(float)
    ok = np.isfinite(z).astype(float); zf = np.nan_to_num(z, nan=0.0)
    num = fftconvolve(zf, k, mode='same'); den = fftconvolve(ok, k, mode='same')
    return z - num / np.where(den > 0.5, den, np.nan)


def save(fig, zh_name, en_name):
    fig.savefig(OUT / (f'{zh_name}.png' if ZH else f'{en_name}.png'), bbox_inches='tight'); fig.savefig(OUT / (f'{zh_name}.pdf' if ZH else f'{en_name}.pdf'), bbox_inches='tight'); plt.close(fig)
    print('saved', zh_name if ZH else en_name)


def fig1():
    import rasterio, shapefile
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    F = pd.read_csv(RUNS / '20261208-expanded-stations-v1/station_terrain_features_all.csv')
    x0, x1, y0, y1 = F.x.min() - 8000, F.x.max() + 8000, F.y.min() - 8000, F.y.max() + 8000
    with rasterio.open(glob.glob(str(HERE.parent / '原始資料' / '不分幅*' / '*.tif'))[0]) as ds:
        win = from_bounds(x0, y0, x1, y1, ds.transform); res = 200
        z = ds.read(1, window=win, out_shape=(int(win.height * 20 / res), int(win.width * 20 / res)),
                    resampling=Resampling.average, masked=True).astype(float).filled(np.nan)
    z = np.where(z < -100, np.nan, z); gy, gx = np.gradient(np.nan_to_num(z), res)
    shade = np.clip(0.55 + 0.45 * (-gx * 0.7 + gy * 0.7) / np.hypot(1, np.hypot(gx, gy)) * 3, 0, 1)
    fig, ax = plt.subplots(figsize=(5.2, 7.0))
    im = ax.imshow(z, extent=[x0, x1, y0, y1], cmap='Greys', vmin=-600, vmax=3600, alpha=0.9, zorder=1)
    ax.imshow(shade, extent=[x0, x1, y0, y1], cmap='gray', alpha=0.25, zorder=2)
    shp = HERE.parent.parent / '1-1測站不足_第一篇' / 'RawData' / 'RawData(claude整理)' / 'gis' / 'Shapes' / 'subs1.shp'
    with shapefile.Reader(str(shp)) as r:
        for s in r.shapes():
            pts = np.array(s.points); parts = list(s.parts) + [len(pts)]
            for a, b in zip(parts[:-1], parts[1:]): ax.plot(pts[a:b, 0], pts[a:b, 1], color='#191919', lw=0.4, alpha=0.6, zorder=3)
    F['kind'] = np.where(F.set == 'expanded', 'exp', np.where(F.station.isin(WRA9), 'wra', 'cwa'))
    kinds = {'wra': (L('水利署來源站（9）', 'WRA source gauges (9)'), C[0], 's'),
             'cwa': (L('氣象署原有站', 'Other CWA gauges (23)'), C[1], 'o'),
             'exp': (L('擴充 35 站（獨立檢驗）', 'Expanded gauges (35; independent test)'), C[2], '^')}
    for k, (lab, col, mk) in kinds.items():
        g = F[F.kind == k]; ax.scatter(g.x, g.y, s=26, marker=mk, color=col, edgecolor='white', linewidth=0.6, label=lab, zorder=5)
    # 標註站：黑框圈出實際測站點，引線連到標籤，標籤附高程（DEM 取值）
    # 標籤高程與高程規則同源：20 m 數值地形站址值（向陽(2) 取來源站清單，其餘取涵蓋彙整的 target_elev）
    EL = pd.read_csv(RUNS / '20261123-exploratory-v2/source_station_inventory.csv').set_index('station').dem_elevation_m.to_dict()
    EL.update(pd.read_csv(RUNS / '20261208-elevation-support-synthesis-v1/support_cases_with_upper_gauge.csv')
              .drop_duplicates('target').set_index('target').target_elev.to_dict())
    OFF = {'向陽(2)': (-4, 30), '摩天(C1S670)': (34, 4), '紅石(C0S760)': (30, -2), '紅葉山(C0S680)': (-62, 14)}
    for _, s in F.iterrows():
        if s.station in HI:
            ax.scatter(s.x, s.y, s=70, marker='o', facecolor='none', edgecolor='#191919', linewidth=0.9, zorder=6)
            ax.annotate(f'{S(HI[s.station])}\n{EL[HI[s.station]]:,.0f} m', (s.x, s.y), xytext=OFF[s.station], textcoords='offset points',
                        fontsize=7, zorder=7, ha='left', va='center', linespacing=1.0,
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#191919', lw=0.4, alpha=0.9),
                        arrowprops=dict(arrowstyle='-', color='#191919', lw=0.6, shrinkA=0, shrinkB=4))
    cax = ax.inset_axes([0.87, 0.20, 0.03, 0.20])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 1000, 2000, 3000]); cb.outline.set_linewidth(0.4); cb.ax.set_ylim(0, 3600)
    cb.ax.tick_params(labelsize=6, length=2); cb.ax.yaxis.set_ticks_position('left'); cb.ax.yaxis.set_label_position('left')
    cb.ax.set_title(L('高程 (m)', 'Elevation (m)'), fontsize=6.5, pad=3)
    ax.set_aspect('equal'); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    xt = np.arange(np.ceil(x0 / 10000) * 10000, x1, 10000); yt = np.arange(np.ceil(y0 / 20000) * 20000, y1, 20000)
    ax.set_xticks(xt, [f'{v/1000:.0f}' for v in xt], fontsize=7); ax.set_yticks(yt, [f'{v/1000:.0f}' for v in yt], fontsize=7)
    ax.set_xlabel(L('TWD97 東距（km）', 'TWD97 easting (km)')); ax.set_ylabel(L('TWD97 北距（km）', 'TWD97 northing (km)')); ax.grid(False)
    ax.legend(frameon=True, fontsize=7, loc='lower right', facecolor='white', edgecolor='none')
    save(fig, 'Fig01_測站與地形', 'Fig01_gauges_and_terrain')


def fig2():
    g = pd.read_csv(RUNS / '20261208-regime-orography-v2/regime_elevation_gradient.csv').set_index('regime')
    order = ['Summer_light', 'Meiyu', 'NE_monsoon', 'Typhoon_invading', 'Typhoon_noninvading', 'Summer_heavy']
    g = g.loc[order]; x = np.arange(len(order)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.bar(x - w / 2 - 0.01, g.obs_dlog_per_km, w, color=C[0], label=L('雨量站實測（32 站）', 'Gauges (32)'), zorder=3)
    ax.bar(x + w / 2 + 0.01, g.tread_dlog_per_km, w, color=C[1], label=L('TReAD（同站點、未校正）', 'TReAD at gauges (uncorrected)'), zorder=3)
    ax.axhline(0, color='#191919', lw=0.8)
    for i, (o, r, sh) in enumerate(zip(g.obs_dlog_per_km, g.obs_r, g.basin_rain_share)):
        ax.text(i - w / 2, o + (0.015 if o >= 0 else -0.035), f'r={r:.2f}', ha='center', fontsize=7)
        ax.text(i, -0.27, L(f'占雨量 {sh*100:.0f}%', f'{sh*100:.0f}% of rain'), ha='center', fontsize=7, color=TX2)
    labels = [R(o).replace('（', '\n（').replace('非颱風大雨', '非颱風\n大雨') if ZH else R(o) for o in order]
    ax.set_xticks(x, labels, fontsize=8); ax.set_ylim(-0.3, 0.5)
    ax.set_ylabel(L('高程梯度（每公里 Δln 雨量比）', 'Elevation gradient (Δln ratio per km)'))
    ax.legend(frameon=False, loc='upper right', fontsize=8); ax.grid(axis='x', visible=False)
    sec = ax.secondary_yaxis('right', functions=(lambda b: (np.exp(b) - 1) * 100, lambda q: np.log1p(np.asarray(q, float) / 100)))
    sec.set_yticks([-20, 0, 20, 40, 60]); sec.set_yticklabels(['−20', '0', '+20', '+40', '+60'])
    sec.set_ylabel(L('每升高 1 km 雨量變化（%）', 'Rainfall change per km (%)'))
    save(fig, 'Fig02_型態高程梯度', 'Fig02_regime_elevation_gradients')


def fig3():
    r = pd.read_csv(RUNS / '20261208-regime-orography-v2/regime_station_ratios.csv')
    order = ['Summer_light', 'Meiyu', 'NE_monsoon', 'Typhoon_invading', 'Typhoon_noninvading', 'Summer_heavy']
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True, sharey=True)
    for ax, reg in zip(axs.ravel(), order):
        g = r[r.regime == reg]; z = g.elev / 1000; y = np.log(g.ratio)
        ax.scatter(z, y, s=14, color=C[0], edgecolor='white', linewidth=0.5, zorder=3)
        b = np.polyfit(z, y, 1); xx = np.linspace(0, 2.8, 20); ax.plot(xx, np.polyval(b, xx), color='#191919', lw=1.2)
        for _, s in g[g.station.isin(HI)].iterrows():
            ax.scatter(s.elev / 1000, np.log(s.ratio), s=24, color=C[1], edgecolor='white', linewidth=0.6, zorder=4)
            off, ha = {'紅石(C0S760)': ((4, -8), 'left'), '紅葉山(C0S680)': ((-4, 3), 'right'), '摩天(C1S670)': ((-4, -7), 'right'), '向陽(2)': ((-4, 3), 'right')}[s.station]
            if reg == 'Summer_heavy' and s.station == '紅石(C0S760)': off, ha = (-4, 4), 'right'
            if reg == 'Summer_heavy' and s.station == '向陽(2)': off, ha = (4, -9), 'left'
            ax.annotate(S(HI[s.station]), (s.elev / 1000, np.log(s.ratio)), xytext=off, textcoords='offset points', fontsize=6.5, ha=ha)
        ax.axhline(0, color='#bbbbbb', lw=0.6)
        ax.set_title(f"{R(reg).replace(chr(10), ' ')}" + L(f'（斜率 {b[0]:.2f}/km）', f'\nslope {b[0]:.2f}/km'), fontsize=8)
    for ax in axs[1]: ax.set_xlabel(L('測站高程（km）', 'Gauge elevation (km)'))
    for ax in axs[:, 0]: ax.set_ylabel(L('ln（測站／流域平均）', 'ln(gauge / basin mean)'))
    save(fig, 'Fig03_各型態雨量比與高程', 'Fig03_regime_ratios_vs_elevation')


def fig4():
    v = pd.read_csv(RUNS / '20261208-grid-station-validation-v1/grid_station_validation.csv')
    s = pd.read_csv(RUNS / '20261208-tread-regime-calibration-v1/summary_by_regime.csv', index_col=0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 3.4), gridspec_kw={'width_ratios': [1, 1.25], 'wspace': 0.42})
    a.scatter(v.elev / 1000, v.TReAD_ratio, s=16, color=C[0], edgecolor='white', linewidth=0.5, zorder=3); a.axhline(1, color='#191919', lw=0.8)
    for _, row in v[v.station.str.contains(r'向陽\(2\)|南天池|紅石|摩天|紅葉山')].iterrows():
        nm = '向陽' if '向陽' in row.station else row.station.split('(')[0]
        off = {'向陽': (-22, 6), '南天池': (-14, 6), '紅石': (5, -3), '摩天': (5, -3), '紅葉山': (5, -6)}[nm]
        a.annotate(S(nm), (row.elev / 1000, row.TReAD_ratio), xytext=off, textcoords='offset points', fontsize=6.5)
    a.set_xlabel(L('測站高程（km）', 'Gauge elevation (km)')); a.set_ylabel(L('TReAD／實測 總量比（2015–2023）', 'TReAD / gauge total (2015–2023)'))
    a.set_title(L('(a) 未校正 TReAD', '(a) Uncorrected TReAD'), fontsize=9)
    order = ['NE_monsoon', 'Meiyu', 'Summer_light', 'Summer_heavy', 'Typhoon']; x = np.arange(len(order)); w = 0.26
    for k, (col, lab) in enumerate([('raw', L('不校正', 'None')), ('global', L('全年單一校正', 'Single annual')), ('regime.1', L('分型校正', 'Regime-wise'))]):
        b.bar(x + (k - 1) * (w + 0.02), s.loc[order, col], w, color=C[k], label=lab, zorder=3)
    b.set_xticks(x, [R(o).replace('非颱風大雨', '非颱風\n大雨') if ZH else R(o).replace('Summer, light','Summer,\nlight').replace('NE monsoon','NE\nmonsoon').replace('Heavy summer\n(non-typhoon)','Heavy\nsummer') for o in order], fontsize=7.5)
    b.set_ylabel(L('|ln(校正後／實測)| 中位數（留一站）', 'Median |ln(corrected/gauge)| (LOSO)'))
    b.set_title(L('(b) 各型態總量偏差', '(b) Regime total bias'), fontsize=9); b.legend(frameon=False, fontsize=7.5); b.grid(axis='x', visible=False)
    save(fig, 'Fig04_TReAD驗證與分型校正', 'Fig04_TReAD_validation_and_regime_correction')


def fig5():
    cp = pd.read_csv(RUNS / '20261208-cross-period-stability-v1/cross_period_stability.csv').rename(columns={'t_factor': 't'})
    ex = pd.read_csv(RUNS / '20261208-expanded-stations-v1/expanded_test.csv').rename(columns={'new_t_factor': 't'})
    rb = pd.read_csv(RUNS / '20261208-robustness-five-v1/checks_1_2_4_pooled.csv').drop(columns=['t']).rename(columns={'t_xy': 't'})
    regs = ['NE_monsoon', 'Meiyu', 'Summer_light', 'Typhoon', 'Summer_heavy']
    lab = {'NE_monsoon': L('東北季風：離海岸距離', 'NE monsoon:\ndistance to coast'), 'Meiyu': L('梅雨：坡度', 'Meiyu:\nslope'),
           'Summer_light': L('夏季弱雨：坡度', 'Summer light:\nslope'), 'Typhoon': L('颱風：東向上風地形角', 'Typhoon:\neastward terrain angle'),
           'Summer_heavy': L('夏季非颱風大雨：坡度', 'Summer heavy:\nslope')}
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    sets = [(L('原站', 'Original gauges'), cp, C[0], 'o'), (L('擴充 35 站（獨立）', 'Expanded 35 (independent)'), ex, C[1], 's'),
            (L('合併＋控制位置', 'Pooled + location control'), rb, C[2], 'D')]
    for j, (name, d, col, mk) in enumerate(sets):
        for i, reg in enumerate(regs):
            for k, blk in enumerate(['P1', 'P2', 'P3']):
                row = d[(d.regime == reg) & (d.block.str[:2] == blk)]
                if row.empty: continue
                ax.scatter(i + (j - 1) * 0.25 + (k - 1) * 0.06, row.t.iloc[0] * (-1 if reg == 'NE_monsoon' else 1), s=22, marker=mk, color=col,
                           edgecolor='white', linewidth=0.5, zorder=3, label=name if (i == 0 and k == 0) else None)
    ax.axhline(2, color=C[7], lw=0.8, ls='--'); ax.axhline(0, color='#191919', lw=0.8); ax.text(4.45, 2.1, 't = 2', fontsize=7, color=TX2, ha='right')
    ax.set_xticks(range(len(regs)), [lab[r] for r in regs], fontsize=7.5, rotation=0 if not ZH else 12)
    ax.set_ylabel(L('因子 t 值（東北季風取負號，正值＝符合預期方向）', 'Factor t value (NE monsoon sign-flipped)'))
    ax.legend(frameon=False, fontsize=7.5, loc='upper right'); ax.grid(axis='x', visible=False)
    save(fig, 'Fig05_地形因子跨期與擴充站穩定性', 'Fig05_factor_stability_periods_and_stations')


def fig6():
    s = pd.read_csv(RUNS / '20261208-regime-multiplier-backtest-v1/scores.csv'); s = s[s.target.isin(['紅石', '紅葉山', '摩天'])]
    var = [('OK_R0', L('不加倍率 R0', 'No multiplier (R0)')), ('OK_R1_global', L('全年高程倍率', 'Annual elevation multiplier')),
           ('OK_R1_regime', L('分型高程倍率', 'Regime-specific multiplier'))]
    tg = ['紅石', '紅葉山', '摩天']
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    for r, net in enumerate(['no_wulu', 'no_xiangyang']):
        for c, (met, ml) in enumerate([('daily_rmse', L('逐日 RMSE（mm/day）', 'Daily RMSE (mm/day)')), ('event_rmse', L('事件總量 RMSE（mm/場）', 'Event-total RMSE (mm/event)'))]):
            ax = axs[r, c]; m = s[s.network == net].groupby(['target', 'variant'])[met].mean()
            for k, (v, vl) in enumerate(var):
                ax.bar(np.arange(3) + (k - 1) * 0.27, [m[(t, v)] for t in tg], 0.25, color=C[k], label=vl, zorder=3)
            ax.set_xticks(range(3), [S(t) for t in tg]); ax.set_ylabel(ml); ax.grid(axis='x', visible=False)
            ax.set_title(L('缺霧鹿（有高程涵蓋）', 'Without Wulu (elevation covered)') if net == 'no_wulu' else L('缺向陽(2)（無高程涵蓋）', 'Without Xiangyang(2) (not covered)'), fontsize=8.5)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.03))
    save(fig, 'Fig06_分型高程倍率回測2008-2014', 'Fig06_regime_multiplier_backtest_2008-2014')


def fig7():
    sys.path.insert(0, str(HERE))
    import check_tread_station_validation as T
    from check_regime_orography_v2 import typhoon_days
    P = pd.date_range('2015-01-01', '2023-12-31')
    def gust(code):
        with zipfile.ZipFile(T.CODIS / '逐日_全要素_原始值_34站.zip') as zf:
            n = [x for x in zf.namelist() if x.startswith(code)][0]; d = pd.read_csv(zf.open(n), low_memory=False)
        d.index = pd.to_datetime(d.iloc[:, 0], errors='coerce')
        return pd.to_numeric(d['PeakGust.Maximum'], errors='coerce').where(lambda x: (x >= 0) & (x < 90)).reindex(P)
    def rain(code):
        f = list((T.CODIS / '逐日_主要要素').glob(f'{code}_*_逐日_主要要素.csv'))[0]
        s = pd.read_csv(f, parse_dates=['date'], index_col='date')['P_mm'].mask(lambda x: x < 0).reindex(P); return s.where(s.shift(1).notna())
    wra = pd.read_csv(RUNS / '20261123-exploratory-v2/rain_analysis_mm.csv', parse_dates=['date']).set_index('date').reindex(P)
    ty = pd.Series(P.isin(typhoon_days()), index=P)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    cases = [('C0S760', L('紅石（脊頂，1,621 m）', 'Hongshi (ridge top, 1,621 m)'), wra['新武(3)'], S('新武(3)')),
             ('C0S710', L('鹿野（平地對照，382 m）', 'Luye (lowland control, 382 m)'), wra['鹿鳴橋'], S('鹿鳴橋'))]
    for ax, (code, name, ref, refname) in zip(axs, cases):
        g, w = rain(code), gust(code)
        for lab, m, col in [(L('非颱風日', 'Non-typhoon days'), ~ty, '#bbbbbb'), (L('颱風日', 'Typhoon days'), ty, C[1])]:
            ok = m & g.notna() & ref.notna() & w.notna() & (ref >= 10) & (g > 0)
            tyday = col == C[1]
            ax.scatter(w[ok], np.log(g[ok] / ref[ok]), s=10 if tyday else 6, color=col, alpha=0.9 if tyday else 0.5,
                       edgecolor='white', linewidth=0.3, label=lab, zorder=3 if tyday else 2)
            if tyday and ok.sum() > 5:
                yy = np.log(g[ok] / ref[ok]); b = np.polyfit(w[ok], yy, 1); r = np.corrcoef(w[ok], yy)[0, 1]
                xx = np.linspace(w[ok].min(), w[ok].max(), 10); ax.plot(xx, np.polyval(b, xx), color=C[1], lw=1.4)
                ax.text(0.98, 0.04, L(f'颱風日 r = {r:.2f}，n = {ok.sum()}', f'Typhoon days r = {r:.2f}, n = {ok.sum()}'), transform=ax.transAxes, ha='right', fontsize=7.5)
        ax.axhline(0, color='#191919', lw=0.7); ax.set_title(L(f'{name} 對 {refname}', f'{name} vs {refname}'), fontsize=8.5)
        ax.set_xlabel(L('測站日最大陣風（m/s）', 'Daily peak gust at gauge (m/s)'))
    axs[0].set_ylabel(L('ln（測站／參考站 日雨量）', 'ln(gauge / reference daily rain)')); axs[0].legend(frameon=False, fontsize=7.5, loc='upper right')
    save(fig, 'Fig07_陣風與雨量計捕捉', 'Fig07_gust_and_gauge_catch')


def fig8():
    a = pd.read_csv(RUNS / '20261124-adaptive-distance-v1/development_high_by_mask.csv')
    g = pd.read_csv(RUNS / '20261124-terrain-geometry-v1/development_high_by_mask.csv')
    f = pd.read_csv(RUNS / '20261124-factor-exploration-v1/factors_in_basin_high_by_mask.csv')
    series = [(L('高程差', 'Elevation\ndifference'), f[(f.stratum == 'all') & (f.model == 'distance+height@same_lambda')].delta_rmse_vs_anchor),
              ('TWI', a[(a.stratum == 'all') & (a.model == 'local_radius+twi')].delta_rmse_vs_same_distance_kernel),
              (L('二元山脊', 'Binary\nridge'), g[(g.stratum == 'all') & (g.model == 'binary_ridge')].delta_rmse_vs_anchor),
              (L('連續山脊', 'Continuous\nridge'), g[(g.stratum == 'all') & (g.model == 'continuous_ridge')].delta_rmse_vs_anchor),
              (L('方位重疊', 'Angular\nredundancy'), g[(g.stratum == 'all') & (g.model == 'angular_redundancy')].delta_rmse_vs_anchor)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4)); rng = np.random.default_rng(1)
    for i, (lab, v) in enumerate(series):
        v = v.to_numpy(); ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=C[0], edgecolor='white', linewidth=0.4, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color='#191919', lw=1.6, zorder=4)
        ax.text(i, max(v.max(), 0) + 0.05, L(f'改善 {np.sum(v < 0)}/{len(v)}', f'better {np.sum(v < 0)}/{len(v)}'), ha='center', fontsize=7.5)
    ax.axhline(0, color=C[7], lw=0.8, ls='--')
    ax.set_xticks(range(len(series)), [s[0] for s in series], fontsize=8)
    ax.set_ylabel(L('加入因子後逐日 RMSE 變化（mm/day）', 'Change in daily RMSE when added (mm/day)'))
    ax.set_title(L('46 種站網配置，流域內高山站，同一距離權重為基準', '46 network configurations, in-basin mountain targets, same distance kernel'), fontsize=8.5)
    ax.grid(axis='x', visible=False)
    save(fig, 'Fig08_地形權重層無增益', 'Fig08_terrain_weights_no_gain')


def fig9():
    c = pd.read_csv(RUNS / '20261208-elevation-support-synthesis-v1/support_cases_with_upper_gauge.csv'); c = c[c.primary_target]
    def grp(r):
        if not r.support: return 'U'
        return 'N' if r.upper_gauge_km <= 12 else ('M' if r.upper_gauge_km <= 20 else 'F')
    c['g'] = c.apply(grp, axis=1)
    order = [('U', L('無高程涵蓋', 'Unsupported')), ('N', L('有涵蓋\n上方站 ≤12 km', 'Supported\nupper ≤12 km')),
             ('M', L('有涵蓋\n12–20 km', 'Supported\n12–20 km')), ('F', L('有涵蓋\n>20 km', 'Supported\n>20 km'))]
    mets = [('d_daily', L('逐日 RMSE', 'Daily RMSE')), ('d_event', L('事件總量 RMSE', 'Event-total RMSE')), ('d_bias', L('全年絕對偏差', 'Annual |bias|'))]
    fig, ax = plt.subplots(figsize=(6.6, 3.4)); x = np.arange(len(order)); w = 0.26
    for k, (m, ml) in enumerate(mets):
        vals, ns, ks = [], [], []
        for gk, _ in order:
            v = c.loc[c.g == gk, m].dropna(); ns.append(len(v)); ks.append(int((v < 0).sum()))
            vals.append((v < 0).mean() * 100 if len(v) else np.nan)
        xs = x + (k - 1) * (w + 0.02)
        # 黑白可辨：三指標以填色深淺＋花紋區分
        ax.bar(xs, vals, w, color=C[k], edgecolor='#191919', linewidth=0.5, hatch=['', '///', '...'][k], label=ml, zorder=3)
        for xi, vv, n, kk in zip(xs, vals, ns, ks):
            if n == 0:
                ax.text(xi, 2, '—', ha='center', fontsize=7, color=TX2)
                continue
            if vv == 0:  # 0% 有資料：畫短實線，與無資料區分
                ax.plot([xi - w / 2, xi + w / 2], [0.6, 0.6], color='#191919', lw=1.6, zorder=4, solid_capstyle='butt')
            ax.text(xi, vv + 2, f'{kk}/{n}', ha='center', fontsize=6.3, color=TX2)
    ax.axhline(50, color='#bbbbbb', lw=0.8, ls='--'); ax.set_ylim(0, 105)
    ax.set_xticks(x, [o[1] for o in order], fontsize=8); ax.set_ylabel(L('加入高程倍率或 KED 後改善的案例比例（%）', 'Cases improved by elevation\nmultiplier or KED (%)'))
    ax.legend(frameon=False, fontsize=7.5, loc='upper right'); ax.grid(axis='x', visible=False)
    save(fig, 'Fig09_高程涵蓋與上方站距離', 'Fig09_elevation_support_and_upper_gauge')


def fig10():
    b = pd.read_csv(RUNS / '20261208-ked-benchmark-v1/B_2008_2014_scores.csv'); b = b[b.target.isin(['紅石', '紅葉山', '摩天'])]
    var = [('r0', L('OK（不加倍率）', 'OK (R0)')), ('ked', 'KED'), ('ked_guarded', L('涵蓋防護 KED', 'Guarded KED')), ('coverage_r0', L('涵蓋防護局部倍率', 'Guarded local multiplier'))]
    tg = ['紅石', '紅葉山', '摩天']
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    for ax, net in zip(axs, ['no_wulu', 'no_xiangyang']):
        m = b[b.network == net].groupby(['target', 'variant']).daily_rmse.mean()
        for k, (v, vl) in enumerate(var):
            ax.bar(np.arange(3) + (k - 1.5) * 0.2, [m[(t, v)] for t in tg], 0.18, color=C[k], label=vl, zorder=3)
        ax.set_xticks(range(3), [S(t) for t in tg]); ax.grid(axis='x', visible=False)
        ax.set_title(L('缺霧鹿（有高程涵蓋）', 'Without Wulu (supported)') if net == 'no_wulu' else L('缺向陽（無高程涵蓋）', 'Without Xiangyang (unsupported)'), fontsize=8.5)
    axs[0].set_ylabel(L('逐日 RMSE（mm/day），2008–2014 平均', 'Daily RMSE (mm/day), 2008–2014 mean'))
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=7.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.05))
    save(fig, 'Fig10_KED基準比較', 'Fig10_KED_benchmark')


def fig11():
    s = pd.read_csv(RUNS / '20261208-upper-gauge-test-v1/station_level.csv')
    import json
    pm = json.loads((RUNS / '20261208-upper-gauge-test-v1/station_permutation.json').read_text())
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for gk, col, lab in [('near', C[0], L('上方站 ≤12 km', 'D ≤ 12 km')), ('far', C[1], L('上方站 >20 km', 'D > 20 km'))]:
        g = s[s.group == gk]; ax.scatter(g.upper_km, g.med_daily, s=34, color=col, edgecolor='white', linewidth=0.6, label=lab, zorder=3)
        for _, r in g.iterrows(): ax.annotate(L('賓朗', 'Binlang') if r.station == '東改賓朗果園' else S(r.station), (r.upper_km, r.med_daily), xytext=((4, -9) if r.station=='瑞和' else (4, 3)), textcoords='offset points', fontsize=7)
    ax.axhline(0, color='#191919', lw=0.8); ax.axvspan(12, 20, color='#f2f2f2', zorder=0)
    ax.set_xlabel(L('上方站距離（km）', 'Distance to the nearest higher-elevation gauge, D (km)'))
    ax.set_ylabel(L('逐日 RMSE 變化中位數（%）', 'Median change in daily RMSE (%)'))
    ax.text(0.02, 0.95, L(f'站層級排列檢定 p = {pm["perm_p_daily"]:.3f}（逐日）', f'Gauge-level permutation p = {pm["perm_p_daily"]:.3f} (daily)'), transform=ax.transAxes, fontsize=7.5, va='top')
    ax.legend(frameon=False, fontsize=7.5, loc='lower right')
    save(fig, 'Fig11_上方站距離獨立檢驗', 'Fig11_upper_gauge_independent_test')


def fig12():
    # 2026-12-18: larger fonts and group headers placed inside the first panel, so the figure stays legible at 6 in width.
    b = pd.read_csv(RUNS / '20261124-event-robustness-v1/bootstrap_intervals.csv'); b = b[b.method == 'distance']
    rows = [(n, t) for n in ['no_wulu', 'no_xiangyang'] for t in ['摩天', '紅石', '紅葉山']]
    mets = [('daily_rmse', L('逐日 RMSE（mm/day）', 'Daily RMSE (mm/day)')), ('event_rmse', L('事件 RMSE（mm/場）', 'Event-total RMSE (mm/event)')),
            ('annual_abs_bias', L('全年絕對偏差（百分點）', 'Annual cumulative |bias| (pp)'))]
    con = [('r1_vs_r0', L('高程倍率 − 不加倍率', 'Multiplier − R0'), C[0], 'o'), ('coverage_vs_local', L('涵蓋防護 − 未防護局部倍率', 'Local multiplier: guarded − unguarded'), C[1], 's')]
    YP = [1, 2, 3, 5, 6, 7]  # 0 and 4 hold the group headers
    FS = 9.5
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 4.4), sharey=True)
    for ax, (m, ml) in zip(axs, mets):
        for j, (cn, cl, col, mk) in enumerate(con):
            for i, (n, t) in enumerate(rows):
                r = b[(b.network == n) & (b.target == t) & (b.contrast == cn) & (b.metric == m)]
                if r.empty: continue
                y = YP[i] + (j - 0.5) * 0.3; r = r.iloc[0]
                ax.plot([r.lower_95, r.upper_95], [y, y], color=col, lw=1.6, zorder=3)
                ax.scatter(r.difference, y, s=30, color=col, marker=mk, edgecolor='white', linewidth=0.5, zorder=4, label=cl if i == 0 else None)
        ax.axvline(0, color='#191919', lw=0.8); ax.set_title(ml, fontsize=FS); ax.grid(axis='y', visible=False)
        ax.axhline(3.6, color='#cccccc', lw=0.6); ax.tick_params(axis='x', labelsize=FS - 1)
    upk = {'摩天': 6.9, '紅石': 24.5, '紅葉山': 36.8}
    labs = [S(t) + (L(f'（上方站 {upk[t]} km）', f'\n(D = {upk[t]} km)') if n == 'no_wulu' else '') for n, t in rows]
    axs[0].set_yticks(YP, labs, fontsize=FS - 0.5); axs[0].set_ylim(7.6, -0.6)
    for yy, txt in [(0, L('缺霧鹿：有涵蓋', 'Without Wulu: covered')), (4, L('缺向陽(2)：無涵蓋', 'Without Xiangyang(2): not covered'))]:
        axs[0].annotate(txt, xy=(0, yy), xycoords=('figure fraction', 'data'), ha='left', va='center', fontsize=FS, fontweight='bold',
                        bbox=dict(facecolor='white', edgecolor='none', pad=1.0), zorder=10)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=FS, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.06))
    save(fig, 'Fig12_涵蓋防護與重抽樣區間', 'Fig12_guard_rule_bootstrap')


def fig13():
    # 2026-12-15: legend/subtitle labels renamed to 可試用／過渡區／高風險 (Usable/Transition/High risk) to match the text.
    """Failure map: where terrain-only estimation is safe, risky or unsupported (rules from Figs 9, 11, 12)."""
    import rasterio, shapefile
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from scipy.ndimage import uniform_filter
    from matplotlib.path import Path as MPath
    from matplotlib.colors import ListedColormap
    F = pd.read_csv(RUNS / '20261208-expanded-stations-v1/station_terrain_features_all.csv'); F = F[F.set == 'original']
    shp = HERE.parent.parent / '1-1測站不足_第一篇' / 'RawData' / 'RawData(claude整理)' / 'gis' / 'Shapes' / 'subs1.shp'
    with shapefile.Reader(str(shp)) as r: shapes = r.shapes()
    allp = np.vstack([np.array(s.points) for s in shapes])
    x0, y0 = allp.min(0) - 3000; x1, y1 = allp.max(0) + 3000; res = 200
    with rasterio.open(glob.glob(str(HERE.parent / '原始資料' / '不分幅*' / '*.tif'))[0]) as ds:
        # pad 5 km for the TPI window
        win = from_bounds(x0 - 5000, y0 - 5000, x1 + 5000, y1 + 5000, ds.transform)
        z = ds.read(1, window=win, out_shape=(int(round(win.height * 20 / res)), int(round(win.width * 20 / res))),
                    resampling=Resampling.average, masked=True).astype(float).filled(np.nan)
    z = np.where(z < -100, np.nan, z)
    ny, nx = z.shape; xs = (x0 - 5000) + (np.arange(nx) + 0.5) * res; ys = (y1 + 5000) - (np.arange(ny) + 0.5) * res
    tpi5 = disk_tpi(z, res)
    XX, YY = np.meshgrid(xs, ys); pts = np.c_[XX.ravel(), YY.ravel()]
    inside = np.zeros(pts.shape[0], bool)
    for s in shapes:
        P = np.array(s.points); parts = list(s.parts) + [len(P)]
        for a, b in zip(parts[:-1], parts[1:]): inside |= MPath(P[a:b]).contains_points(pts)
    inside = inside.reshape(ny, nx) & np.isfinite(z)
    nets = [(L('(a) 水利署 9 站來源站網', '(a) WRA 9-gauge source network'), F[F.station.isin(WRA9)]),
            (L('(b) 全部 32 站', '(b) All 32 gauges'), F)]
    cmap = ListedColormap([C[2], C[3], C[7]])
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 5.4), sharey=True)
    rows = []
    for ax, (title, G) in zip(axs, nets):
        gz = G.z.values; gx = G.x.values; gy = G.y.values
        zi = z[inside]; xi = XX[inside]; yi = YY[inside]
        d = np.full(zi.shape, np.inf)
        for k in range(len(G)):
            ok = gz[k] >= zi; dk = np.hypot(xi - gx[k], yi - gy[k]) / 1000; d = np.where(ok & (dk < d), dk, d)
        cls = np.where(d <= 12, 0, np.where(d <= 20, 1, 2)).astype(float)
        ridge = tpi5[inside] >= 400
        M = np.full(z.shape, np.nan); M[inside] = cls
        R = np.zeros(z.shape, bool); R[inside] = ridge
        ax.imshow(np.where(np.isfinite(z), z, np.nan), extent=[xs[0], xs[-1], ys[-1], ys[0]], cmap='Greys', vmin=-800, vmax=4200, alpha=0.5)
        ax.imshow(M, extent=[xs[0], xs[-1], ys[-1], ys[0]], cmap=cmap, vmin=-0.5, vmax=2.5, alpha=0.75, interpolation='nearest')
        ax.contourf(xs, ys, R.astype(float), levels=[0.5, 1.5], colors='none', hatches=['////'], zorder=4)
        ax.contour(xs, ys, R.astype(float), levels=[0.5], colors='#191919', linewidths=0.4, zorder=4)
        for s in shapes:
            P = np.array(s.points); parts = list(s.parts) + [len(P)]
            for a, b in zip(parts[:-1], parts[1:]): ax.plot(P[a:b, 0], P[a:b, 1], color='#191919', lw=0.3, alpha=0.5, zorder=3)
        ax.scatter(gx, gy, s=16, marker='o', color='white', edgecolor='#191919', linewidth=0.7, zorder=5)
        n = cls.size; frac = [np.mean(cls == k) * 100 for k in range(3)]; fr = ridge.mean() * 100
        rows.append(dict(network='wra9' if len(G) == 9 else 'all32', safe_pct=frac[0], caution_pct=frac[1], unsafe_pct=frac[2], ridge_pct=fr,
                         unsafe_or_ridge_pct=np.mean((cls == 2) | ridge) * 100, cells=n))
        ax.set_title(title + '\n' + L(f'可試用 {frac[0]:.0f}%｜過渡區 {frac[1]:.0f}%｜高風險 {frac[2]:.0f}%｜脊頂 {fr:.0f}%',
                                        f'low risk {frac[0]:.0f}% | transitional {frac[1]:.0f}%\nhigh risk {frac[2]:.0f}% | ridge-top {fr:.0f}%'), fontsize=8)
        ax.set_aspect('equal'); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.grid(False)
        xt = np.arange(np.ceil(x0 / 10000) * 10000, x1, 10000); yt = np.arange(np.ceil(y0 / 10000) * 10000, y1, 10000)
        ax.set_xticks(xt, [f'{v/1000:.0f}' for v in xt], fontsize=7); ax.set_yticks(yt, [f'{v/1000:.0f}' for v in yt], fontsize=7)
        ax.set_xlabel(L('TWD97 東距（km）', 'TWD97 easting (km)'))
    axs[0].set_ylabel(L('TWD97 北距（km）', 'TWD97 northing (km)'))
    from matplotlib.patches import Patch
    hd = [Patch(color=C[2], alpha=0.75, label=L('可試用：上方站 ≤12 km', 'Low risk: D ≤ 12 km')),
          Patch(color=C[3], alpha=0.75, label=L('過渡區：上方站 12–20 km', 'Transitional: D = 12–20 km')),
          Patch(color=C[7], alpha=0.75, label=L('高風險：上方站 >20 km 或無上方站', 'High risk: D > 20 km or no higher-elevation gauge')),
          Patch(facecolor='none', edgecolor='#191919', hatch='////', label=L('脊頂（TPI5 ≥ 400 m）：需現地查核', 'Ridge-top site (TPI$_5$ ≥ 400 m): verify in field'))]
    fig.subplots_adjust(top=0.84, wspace=0.08)
    fig.legend(handles=hd, frameon=False, fontsize=7.5, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 0.99))
    out = RUNS / '20261211-failure-map-disk-v1'; out.mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(out / 'area_fractions.csv', index=False)
    save(fig, 'Fig13_地形推估失效地圖', 'Fig13_terrain_estimation_failure_map')  # = 地形倍率風險分區圖 (renamed in text 2026-12-11; file name kept)


def fig15():
    """Rule switch applied a priori on the 10 independent gauges (E4 part b; runs/20261209-rule-switch-v1)."""
    S = pd.read_csv(RUNS / '20261209-rule-switch-v1' / 'strategy_summary.csv'); S = S[S.set == 'primary_10_stations'].set_index('strategy')
    B = pd.read_csv(RUNS / '20261209-rule-switch-v1' / 'by_family.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw=dict(width_ratios=[1.15, 1]))
    order = ['always', 'coverage_guard', 'full_rule', 'never']
    lab = {'always': L('一律加', 'Always'), 'coverage_guard': L('只看涵蓋', 'Coverage only'), 'full_rule': L('完整規則', 'Full rule'), 'never': L('一律不加', 'Never')}
    x = np.arange(len(order)); w = 0.38
    a.bar(x - w / 2, [S.loc[k, 'daily_mean'] for k in order], w, color=C[0], label=L('逐日 RMSE 平均變化', 'Mean daily RMSE change'))
    a.bar(x + w / 2, [S.loc[k, 'event_mean'] for k in order], w, color=C[1], label=L('事件 RMSE 平均變化', 'Mean event RMSE change'))
    a2 = a.twinx(); a2.plot(x, [S.loc[k, 'daily_worst'] for k in order], 'o--', color='#191919', ms=4, lw=0.8, label=L('最差一例（逐日，右軸）', 'Worst case, daily (right)'))
    for i, k in enumerate(order): a2.text(i, S.loc[k, 'daily_worst'] + 1.2, f"{S.loc[k, 'daily_n_worse']:.0f}/120", ha='center', fontsize=6.5, color=TX2)
    a.axhline(0, color='#191919', lw=0.7); a.set_xticks(x, [lab[k] for k in order], fontsize=7.5)
    a.set_ylabel(L('相對不加地形的變化（%）', 'Change vs. no terrain (%)')); a2.set_ylabel(L('最差一例（%）', 'Worst case (%)')); a2.set_ylim(-2, 32)
    a2.spines['right'].set_visible(True); a2.grid(False)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.5, loc='upper right')
    a.set_title(L('(a) 四種策略（10 個外部站，120 例；數字為逐日變差例數）', '(a) Four strategies (10 gauges, 120 cases; n worse daily)'), fontsize=8)
    fam = ['R1_IDW', 'R1_OK', 'R1_distance', 'KED_vs_OK']; flab = ['IDW', 'OK', L('距離', 'Distance'), 'KED']
    U = B[B.rule == 'use'].set_index('family')
    xb = np.arange(len(fam))
    b.bar(xb - w / 2, [U.loc[f, 'pct_daily'] for f in fam], w, color=C[0]); b.bar(xb + w / 2, [U.loc[f, 'pct_event'] for f in fam], w, color=C[1])
    b.axhline(0, color='#191919', lw=0.7); b.set_xticks(xb, flab, fontsize=7.5)
    b.set_title(L('(b) 規則允許加地形時，各方法的平均變化', '(b) Where the rule allows terrain, by method'), fontsize=8)
    b.text(0.02, 0.96, L('負值＝改善；高程倍率三族改善，KED 仍變差', 'Negative = better; multipliers improve, KED does not'), transform=b.transAxes, fontsize=6.5, va='top', color=TX2)
    a.grid(axis='x', visible=False); b.grid(axis='x', visible=False); fig.tight_layout()
    save(fig, 'Fig15_規則開關策略比較', 'Fig15_rule_switch_strategies')


def fig16():
    """Placement vs. number of added gauges for the failure map (E13; runs/20261209-station-placement-v1)."""
    G = pd.read_csv(RUNS / '20261209-station-placement-v1' / 'single_gauge_contribution.csv'); G = G[G.far_km == 20].sort_values('reduction_pts', ascending=False)
    K = pd.read_csv(RUNS / '20261209-station-placement-v1' / 'addition_curves.csv'); K = K[K.far_km == 20]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(width_ratios=[1.1, 1]))
    EXTRA = {'利嘉林道': 'Lijia Forest Rd', '延平': 'Yanping', '茶改東部分場': 'TRES East', '東改班鳩分場': 'Bankiu', '都蘭': 'Dulan',
             '臺東': 'Taitung', '東改賓朗果園': 'Binlang', '檳榔四格山': 'Binlangsige'}
    nm = lambda b: b if ZH else STN.get(b, EXTRA.get(b, b))
    names = [nm(n.split('(')[0]) + ('' if n.split('(')[0] not in ('向陽', '下馬', '都蘭') else ' ' + n.split('(')[1].rstrip(')')) for n in G.station]
    col = [C[7] if z >= 1000 else (C[3] if z >= 500 else '#b4b2a9') for z in G.elev_m]
    y = np.arange(len(G))[::-1]
    a.barh(y, G.reduction_pts, color=col, height=0.7)
    for yi, r, z in zip(y, G.reduction_pts, G.elev_m):
        a.text(r + 0.3, yi, f'{z:.0f} m', va='center', fontsize=5.6, color=TX2)
    a.set_yticks(y, names, fontsize=5.8); a.set_xlabel(L('單站加入 9 站後，失效面積減少（百分點）', 'Unsafe area reduced by one added gauge (pts)'), fontsize=7.5)
    a.set_xlim(0, 28); a.grid(axis='y', visible=False)
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=C[7], label='≥1,000 m'), Patch(color=C[3], label='500–1,000 m'), Patch(color='#b4b2a9', label='<500 m')],
             frameon=False, fontsize=6.5, loc='lower right')
    a.set_title(L('(a) 23 個新增站各自的貢獻', '(a) Contribution of each of 23 added gauges'), fontsize=8)
    n = K.n_added
    b.fill_between(n, K.random_p05, K.random_p95, color=C[0], alpha=0.15, lw=0, label=L('隨機順序 5–95%', 'Random order 5-95%'))
    b.plot(n, K.random_median, color=C[0], lw=1.2, label=L('隨機順序中位數', 'Random order, median'))
    b.plot(n, K.greedy, color=C[7], lw=1.6, marker='o', ms=2.5, label=L('貢獻最大者先加', 'Largest gain first'))
    b.plot(n, K.highest_first, color=C[3], lw=1.0, ls='--', label=L('最高者先加', 'Highest first'))
    b.plot(n, K.lowest_first, color='#888780', lw=1.0, ls=':', label=L('最低者先加', 'Lowest first'))
    b.set_xlabel(L('加入的測站數', 'Gauges added'), fontsize=7.5); b.set_ylabel(L('失效面積（%）', 'Unsafe area (%)'), fontsize=7.5)
    b.set_xlim(0, 23); b.set_ylim(28, 61); b.legend(frameon=False, fontsize=6.3, loc='upper right')
    b.set_title(L('(b) 9 站加到 32 站：3 站就達到 23 站的效果', '(b) 9 to 32 gauges: 3 well-placed gauges do it all'), fontsize=8)
    fig.tight_layout(); save(fig, 'Fig16_補站位置與失效面積', 'Fig16_gauge_placement_and_unsafe_area')


if __name__ == '__main__':
    which = sys.argv[2:] or [str(i) for i in range(1, 13)]
    for w in which: globals()[f'fig{w}']()
