"""Standalone condition figures; raw amplitudes are faceted by participant."""
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'codex-emg-conditions-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from emg_cohort import MUSCLES, TASK_SECONDS
from emg_condition_activity import CONDITIONS, CONTRASTS

SHORT = ('ECR', 'FCR', 'TRI', 'ECU', 'FDI', 'ADM', 'EI', 'BIC')
ZH = ('橈側伸腕肌', '橈側屈腕肌', '肱三頭肌', '尺側伸腕肌', '第一背側骨間肌', '小指外展肌', '示指伸肌', '肱二頭肌')
COLORS = dict(B='#343a40', I='#0072B2', DA='#D55E00', HS='#009E73')
LABELS = dict(zip(MUSCLES, SHORT))


def save(fig, folder, name):
    fig.savefig(folder/(name+'.png'), dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(folder/(name+'.svg'), bbox_inches='tight', facecolor='white')
    fig.clear()


def make_figures(cells, pairs, effects, common, folder):
    matplotlib.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'svg.fonttype': 'none',
                                'axes.spines.top': False, 'axes.spines.right': False})
    people = sorted(cells.subject.unique(), key=lambda s: s.split(':')[-1])
    all_effects = effects[effects.system == 'All']
    limit = max(.01, float(all_effects.mean_log2_ratio.abs().max()), float(common.mean_log2_ratio.abs().max()))
    individual_limit = max(.01, float(pairs.log2_ratio.abs().max()))
    diverging = matplotlib.colormaps['RdBu_r'].copy()
    diverging.set_bad('#e6e6e6')
    pd.DataFrame([dict(figure='group_pattern_all_tasks', vmin=-limit, vmax=limit, unit='log2(C/B)'),
                  dict(figure='individual_all_tasks', vmin=-individual_limit, vmax=individual_limit, unit='log2(C/B)')]).to_csv(folder/'color_scales.csv', index=False)
    for task in TASK_SECONDS:
        f = all_effects[all_effects.task == task]
        fig = Figure(figsize=(12, 6), layout='constrained')
        axes = fig.subplots(1, 3, sharey=True)
        for k, contrast in enumerate(CONTRASTS):
            ax = axes[k]
            for i, muscle in enumerate(MUSCLES):
                row = f[(f.muscle == muscle) & (f.contrast == contrast)].iloc[0]
                if row.n >= 3:
                    ax.errorbar(row.mean_log2_ratio, i, xerr=[[row.mean_log2_ratio-row.ci_low], [row.ci_high-row.mean_log2_ratio]],
                                fmt='o', color=COLORS[contrast[:-2]], capsize=3)
                ax.annotate(f'n={int(row.n)}', (1, i), xycoords=('axes fraction', 'data'), ha='right', va='center', fontsize=8,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1))
            ax.axvline(0, color='#333', lw=1)
            ax.set_yticks(range(8), SHORT)
            ax.invert_yaxis() if k == 0 else None
            ax.set_title(contrast+' | mean and pointwise 95% t CI')
            ax.set_xlabel('Within-person log2(C/B); zero = no difference')
            ax.grid(axis='x', alpha=.2)
        fig.suptitle(task+' | exploratory relative activity; NOT %MVC percentage points', fontsize=13)
        fig.supxlabel('Each observation is one participant after equal-weight trial averaging. C = I, DA or HS; no cross-muscle interaction test.', fontsize=9)
        save(fig, folder, task+'_effects')

        fig = Figure(figsize=(12, 6), layout='constrained')
        axes = fig.subplots(1, 2)
        for ax, data, title in [(axes[0], f, 'Available pairs per muscle'),
                                (axes[1], common[common.task == task], 'Same participants across all 8 muscles')]:
            matrix = data.pivot(index='muscle', columns='contrast', values='mean_log2_ratio').reindex(index=MUSCLES, columns=CONTRASTS)
            counts = data.pivot(index='muscle', columns='contrast', values='n').reindex(index=MUSCLES, columns=CONTRASTS)
            im = ax.imshow(np.ma.masked_invalid(matrix), cmap=diverging, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect='auto')
            ax.set_xticks(range(3), CONTRASTS)
            ax.set_yticks(range(8), SHORT)
            ax.set_title(title)
            for i in range(8):
                for j in range(3):
                    value, n = matrix.iloc[i, j], counts.iloc[i, j]
                    label = f'{value:+.2f}\nn={int(n)}' if np.isfinite(value) else 'NA'
                    ax.text(j, i, label, ha='center', va='center', fontsize=9,
                            color='white' if np.isfinite(value) and abs(value) > .6*limit else 'black')
        fig.colorbar(im, ax=list(axes), label=f'Mean within-person log2(C/B); ALL tasks: [{-limit:.3f}, {limit:.3f}]', shrink=.85)
        fig.suptitle(task+' | descriptive muscle directions; zero-centred shared scale', fontsize=13)
        fig.supxlabel('Different signs are descriptive patterns, not a test of between-muscle differences. Grey/NA = unavailable.', fontsize=9)
        save(fig, folder, task+'_patterns')

        fig = Figure(figsize=(15, 8), layout='constrained')
        axes = fig.subplots(1, 3)
        for ax, contrast in zip(axes, CONTRASTS):
            p = pairs[(pairs.task == task) & (pairs.contrast == contrast)]
            matrix = p.pivot(index='subject', columns='muscle', values='log2_ratio').reindex(index=people, columns=MUSCLES)
            im = ax.imshow(np.ma.masked_invalid(matrix), cmap=diverging, norm=TwoSlopeNorm(vmin=-individual_limit, vcenter=0, vmax=individual_limit), aspect='auto')
            ax.set_xticks(range(8), SHORT, rotation=45)
            ax.set_yticks(range(len(people)), people, fontsize=8)
            ax.set_title(contrast)
            for i in range(len(people)):
                for j in range(8):
                    v = matrix.iloc[i, j]
                    ax.text(j, i, f'{v:+.1f}' if np.isfinite(v) else 'NA', fontsize=7, ha='center', va='center',
                            color='white' if np.isfinite(v) and abs(v) > .6*individual_limit else 'black')
        fig.colorbar(im, ax=list(axes), label=f'Individual log2(C/B); ALL tasks: [{-individual_limit:.2f}, {individual_limit:.2f}]', shrink=.7)
        fig.suptitle(task+' | individual directions; grey/NA = no valid pair', fontsize=13)
        fig.supxlabel('Cells are descriptive paired values; participants are independent, muscle cells are not. +1 = twice B; -1 = half B.', fontsize=9)
        save(fig, folder, task+'_individual')

        for muscle, short in zip(MUSCLES, SHORT):
            fig = Figure(figsize=(13, 9), layout='constrained')
            axes = fig.subplots(3, 4).flat
            for ax, person in zip(axes, people):
                one = cells[(cells.task == task) & (cells.muscle == muscle) & (cells.subject == person)].set_index('condition').reindex(CONDITIONS)
                y = one.activity_microvolt.to_numpy(float)
                ax.plot(range(4), y, color='#aaa', lw=.8, zorder=1)
                for i, condition in enumerate(CONDITIONS):
                    if np.isfinite(y[i]):
                        ax.scatter(i, y[i], color=COLORS[condition], s=28, zorder=2)
                        ax.annotate(f'n={int(one.loc[condition].n_valid_trials)}', (i, y[i]), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=7)
                    else:
                        ax.text(i, .08, 'NA', transform=ax.get_xaxis_transform(), ha='center', fontsize=8)
                ax.set_xticks(range(4), CONDITIONS)
                ax.set_title(person, fontsize=10)
                ax.set_ylabel('Task RMS (microvolt)')
                finite_y = y[np.isfinite(y)]
                ax.set_ylim(0, float(finite_y.max())*1.25 if len(finite_y) else 1.)
                ax.set_xlim(-.3, 3.3)
                ax.grid(axis='y', alpha=.15)
            fig.suptitle(f'{task} | {short}: {muscle}\nRaw activity within each participant; independent y scales; NOT normalized', fontsize=13)
            fig.supxlabel('B grey; I blue; DA orange; HS green. Points = mean of valid trial RMS; n = trials. Compare only within the same panel.', fontsize=9)
            save(fig, folder, task+'_absolute_'+short)

        fig = Figure(figsize=(15, 11), layout='constrained')
        axes = fig.subplots(3, 4).flat
        for ax, person in zip(axes, people):
            p = pairs[(pairs.task == task) & (pairs.subject == person)]
            for k, contrast in enumerate(CONTRASTS):
                vals = p[p.contrast == contrast].set_index('muscle').raw_difference_microvolt.reindex(MUSCLES)
                ax.scatter(vals, np.arange(8)+(k-1)*.18, s=14, label=contrast, color=COLORS[contrast[:-2]])
            ax.axvline(0, color='#333', lw=.7)
            ax.set_yticks(range(8), SHORT, fontsize=7)
            ax.invert_yaxis()
            ax.set_title(person)
            ax.set_xlabel('C - B (microvolt)', fontsize=8)
            ax.grid(axis='x', alpha=.2)
        fig.suptitle(task+' | individual raw differences; no across-person or across-muscle magnitude inference', fontsize=13)
        fig.supxlabel('I-B blue; DA-B orange; HS-B green. Each point compares the same person and muscle. Independent x scales; missing pairs omitted.', fontsize=9)
        save(fig, folder, task+'_raw_differences')
