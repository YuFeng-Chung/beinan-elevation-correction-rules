"""Graphical abstract draft for JHRS (2026-12-15, claude-chat).
Left: risk map panel (a) from plot_paper2_figures.fig13 (EN). Right: decision rules and key numbers.
Usage: python3 make_graphical_abstract.py <map_png> <out_stem> [en|zh]"""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
mp, out = sys.argv[1], sys.argv[2]
ZH = len(sys.argv) > 3 and sys.argv[3] == 'zh'
L = lambda en, zh: zh if ZH else en
G, Y, R, INK, MUTED = '#00b894', '#f2a600', '#ec4647', '#191919', '#666666'
plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'] if ZH else 'DejaVu Sans', 'font.size': 7.5})
fig = plt.figure(figsize=(7.0, 3.3))
fig.text(0.5, 0.965, L('Check the gauge network before correcting daily mountain rainfall for elevation', '先查站網，再決定山區日雨量是否做高程修正'),
         ha='center', va='top', fontsize=9.5, weight='bold', color=INK)
fig.text(0.5, 0.905, L('Beinan River basin, Taiwan  ·  32 rain gauges  ·  daily rainfall 2008–2024  ·  D = distance to the nearest higher-elevation gauge', '臺灣卑南溪流域 · 32 個雨量站 · 2008–2024 年日雨量 · D＝最近上方站距離'),
         ha='center', va='top', fontsize=7, color=MUTED)
axm = fig.add_axes([0.0, 0.20, 0.31, 0.66]); axm.imshow(Image.open(mp)); axm.axis('off')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=G, alpha=0.75, label=L('Low risk: D ≤ 12 km','D ≤ 12 km：可試用')), Patch(color=Y, alpha=0.75, label=L('Transitional: 12–20 km','12–20 km：過渡區')),
                    Patch(color=R, alpha=0.75, label=L('High risk: > 20 km or none','> 20 km 或無上方站：高風險')), Patch(facecolor='none', edgecolor=INK, hatch='////', label=L('Ridge-top site: needs a gauge','脊頂：需實測'))],
           loc='lower left', bbox_to_anchor=(0.005, 0.0), ncol=1, frameon=False, fontsize=6.3, handlelength=1.2, title=L('Current 9-gauge network','現有水利署 9 站'), title_fontsize=6.8, alignment='left')
ax = fig.add_axes([0.34, 0.02, 0.66, 0.84]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
def box(x, y, w, h, txt, fc='white', ec=INK, fs=7.5, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.5', fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal', color=tc, linespacing=1.25)
def arrow(x0, y0, x1, y1, lab=None, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, lw=0.9, color=INK))
    if lab: ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, lab, fontsize=6.8, color=MUTED, ha='center', va='center')
box(2, 80, 40, 15, L('Rule 1  Is the target within the\nelevation range of the gauges?', '規則一　目標高程是否在\n測站高程範圍內？'), bold=True)
box(56, 80, 41, 15, L('Outside the range:\nno elevation correction', '超出範圍：\n不做高程修正'), fc='#fdecec', ec=R)
arrow(42.5, 87.5, 55.5, 87.5, L('no','否'), ly=3)
arrow(22, 79.5, 22, 66.5, L('yes','是'), lx=4)
box(2, 51, 40, 15, L('Rule 2  Distance to the nearest\nhigher-elevation gauge (D)', '規則二　最近上方站距離（D）'), bold=True)
box(57, 61, 40, 10, L('≤ 12 km: use the elevation\nmultiplier (not KED)', '≤ 12 km：試用高程倍率\n（不建議 KED）'), fc='#e6f7f2', ec=G, fs=7)
box(57, 49, 40, 8, L('12–20 km: keep uncorrected', '12–20 km：沿用未修正'), fc='#fef5df', ec=Y, fs=7)
box(57, 37, 40, 8, L('> 20 km: high risk, add a gauge', '> 20 km：高風險，優先補站'), fc='#fdecec', ec=R, fs=7)
for yy in (66, 53, 41): arrow(42.5, 58.5, 56, yy)
box(2, 2, 46, 26, L('Rules as a switch\n(10 independent gauges)\nworst daily RMSE increase\n25.3% → 9.2%', '規則作為推估前開關（外部 10 站）\n逐日 RMSE 最大增幅\n25.3% → 9.2%'), fs=7.5)
box(52, 2, 45, 26, L('High-risk area: 59% → 31%\nwith 3 key gauges (= all 32),\nyet 1/3 of the daily-error gain', '高風險面積 59% → 31%\n補 3 個關鍵站即等同全部 32 站，\n逐日誤差改善僅約三分之一'), fs=7.5)
fig.savefig(out + '.png', dpi=400); fig.savefig(out + '.pdf')
print(Image.open(out + '.png').size)
