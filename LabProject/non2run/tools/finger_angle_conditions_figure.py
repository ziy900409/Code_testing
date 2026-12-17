"""Two-panel figure: M–R angle and little-finger MCP angle across I/B/HS/DA (angle-only, n from data).

Reads two sealed angle-only stages, draws per-subject paired lines plus condition means with
within-subject Cousineau–Morey 95% CI, and writes PNG/PDF/plot_data into a NEW sealed stage.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from finger_angle_statistics import CONDITIONS
from finger_mr_score_run import reference, save
from heading_analysis import cousineau_morey
from reproduction_io import load, new_archive, provenance, seal

INK, INK2, GRID, SUBJ, ACCENT = '#191919', '#666666', '#e6e6e6', '#b3b3b3', '#257de0'


def panel_data(stage):
    table = pd.DataFrame(load(stage / 'subject_condition.json'))
    wide = table.pivot(index='subject', columns='condition', values='mean_angle').loc[:, list(CONDITIONS)]
    systems = table.groupby('subject').system.first().loc[wide.index]
    means, half = cousineau_morey(wide.to_numpy(float))
    stat = load(stage / 'condition_statistics.json')
    return dict(wide=wide, systems=systems, means=np.asarray(means), half=np.asarray(half), stat=stat)


def fmt_p(p):
    return 'p < .001' if p < .001 else f'p = {p:.2f}'


def draw(ax, d, title):
    x = np.arange(len(CONDITIONS))
    for subject, row in d['wide'].iterrows():
        ax.plot(x, row.to_numpy(float), color=SUBJ, lw=0.9, zorder=1,
                ls='-' if d['systems'][subject] == 'Vicon' else (0, (3, 2)))
    ax.errorbar(x, d['means'], yerr=d['half'], color=ACCENT, lw=2, marker='o', ms=8, mfc=ACCENT,
                mec='white', mew=1.5, capsize=4, capthick=2, elinewidth=2, zorder=3)
    a = d['stat']['anova']['table']
    p_min_bonf = min(c['p_bonf'] for c in d['stat']['contrasts'])
    ax.set_title(title, loc='left', fontsize=12.5, color=INK, pad=22, fontweight='bold')
    ax.text(0, 1.02, f"RM-ANOVA F({a[0]['DF']},{a[1]['DF']}) = {a[0]['F']:.2f}, {fmt_p(a[0]['p-unc'])}；"
            f"六組兩兩比較 Bonferroni p ≥ {p_min_bonf:.2f}", transform=ax.transAxes, fontsize=9, color=INK2)
    ax.set_xticks(x, CONDITIONS, fontsize=11, color=INK)
    ax.set_xlim(-0.35, len(CONDITIONS) - 0.65)
    ax.set_ylabel('角度（°）', color=INK2, fontsize=10)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bdbdbd')
    ax.tick_params(colors=INK2, labelsize=9)


def run(root, mr, mr_seal, pmcp, pmcp_seal, out):
    root = Path(root).absolute(); mr = Path(mr).absolute(); pmcp = Path(pmcp).absolute()
    refs = dict(mr=reference(root, mr, mr_seal), pmcp=reference(root, pmcp, pmcp_seal))
    a, b = panel_data(mr), panel_data(pmcp)
    if list(a['wide'].index) != list(b['wide'].index):
        raise SystemExit('SUBJECT_SETS_DIFFER')
    n = len(a['wide'])
    out = new_archive(root, out)
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    draw(axes[0], a, '中指–無名指夾角（M–R）')
    draw(axes[1], b, '小指掌指關節角度')
    fig.suptitle(f'SmallFlick 四種滑鼠條件下的手指角度（n = {n}，每人每條件 3 試次平均）',
                 x=0.01, ha='left', fontsize=14, color=INK, fontweight='bold')
    handles = [Line2D([], [], color=SUBJ, lw=1.2, label='個人（Vicon）'),
               Line2D([], [], color=SUBJ, lw=1.2, ls=(0, (3, 2)), label='個人（Cortex）'),
               Line2D([], [], color=ACCENT, lw=2, marker='o', ms=8, mec='white', label='條件平均 ± 人內 95% CI')]
    fig.legend(handles=handles, loc='upper right', ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.995, 0.965))
    fig.text(0.01, 0.015,
             '角度＝任務起點後 20 秒時間平均。M–R：R.M.Finger1→2 與 R.R.Finger1→2 的 3D 夾角；'
             '小指 MCP：腕中點→P.Finger1 與 P.Finger1→P.Finger2 的 3D 夾角（0°＝成直線，屈伸與側偏混合）。\n'
             '誤差棒為 Cousineau–Morey 受試者內 95% CI；各面板 y 軸獨立。Vicon 100 Hz／Cortex 200 Hz 混合；'
             '同資料探索性再分析，非因果推論。', fontsize=8, color=INK2, va='bottom')
    fig.tight_layout(rect=(0, 0.07, 1, 0.93), w_pad=3)
    fig.savefig(out / 'finger_angle_conditions.png', dpi=300, facecolor='white')
    fig.savefig(out / 'finger_angle_conditions.pdf', facecolor='white')
    plt.close(fig)
    plot = {k: dict(subjects=list(d['wide'].index), conditions=list(CONDITIONS),
                    subject_means=d['wide'].to_numpy(float).tolist(), systems=d['systems'].tolist(),
                    condition_means=d['means'].tolist(), cm95_half_width=d['half'].tolist(),
                    anova=d['stat']['anova']['table'][0], contrasts=d['stat']['contrasts'])
            for k, d in (('mr', a), ('pmcp', b))}
    save(out / 'plot_data.json', plot)
    save(out / 'run.json', dict(purpose='Figure of angle-only condition comparisons', upstream=refs,
                                errorbars='within-subject Cousineau-Morey 95% CI (heading_analysis.cousineau_morey)',
                                provenance=provenance(), causal_claim=False))
    print('FIGURE_SEALED', seal(out), out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'mr', 'mr-seal', 'pmcp', 'pmcp-seal', 'output'):
        p.add_argument('--' + k, required=True)
    a = p.parse_args(argv)
    run(a.root, a.mr, a.mr_seal, a.pmcp, a.pmcp_seal, a.output)


if __name__ == '__main__':
    main()
