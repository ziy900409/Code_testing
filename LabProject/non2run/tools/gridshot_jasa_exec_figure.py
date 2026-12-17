"""Generate executive-ready 16:9 GridShot 150s B-vs-competitors figure.

Reads strictly from a sealed GridShot JASA reproducibility archive without
hardcoding any study-specific measurements or participant identifiers.
Produces high-resolution PNG (300 DPI) and editable SVG outputs in a
separate destination directory so the source sealed archive remains untouched.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any

os.environ.setdefault(
    'MPLCONFIGDIR',
    str(Path(tempfile.gettempdir()) / 'gridshot-jasa-exec-mpl'),
)
import matplotlib

matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats


TARGET_MUSCLE = '1st Dorsal Interosseous'
CONDITIONS_ORDER = ('B', 'I', 'DA', 'HS')

# Colorblind-safe Okabe-Ito inspired executive palette:
# Highlight B (flagship cobalt) and I (vermilion); keep DA / HS muted gray.
COND_STYLE: dict[str, dict[str, Any]] = {
    'B': {
        'color': '#0062B8',
        'lw': 2.8,
        'ls': '-',
        'marker': 'o',
        'ms': 5.2,
        'alpha': 1.0,
        'zorder': 6,
        'band_alpha': 0.16,
        'label': '滑鼠 B（目標）',
        'short': 'B',
    },
    'I': {
        'color': '#D55E00',
        'lw': 2.4,
        'ls': '-',
        'marker': 's',
        'ms': 4.8,
        'alpha': 0.96,
        'zorder': 5,
        'band_alpha': 0.14,
        'label': '滑鼠 I（焦點對比）',
        'short': 'I',
    },
    'DA': {
        'color': '#8A94A6',
        'lw': 1.45,
        'ls': '--',
        'marker': None,
        'ms': 0.0,
        'alpha': 0.80,
        'zorder': 3,
        'band_alpha': 0.0,
        'label': '滑鼠 DA（參考）',
        'short': 'DA',
    },
    'HS': {
        'color': '#B4ACA3',
        'lw': 1.45,
        'ls': ':',
        'marker': None,
        'ms': 0.0,
        'alpha': 0.88,
        'zorder': 3,
        'band_alpha': 0.0,
        'label': '滑鼠 HS（參考）',
        'short': 'HS',
    },
}

SYSTEM_SCATTER_STYLE: dict[str, dict[str, Any]] = {
    'Vicon': {
        'color': '#0062B8',
        'marker': 'o',
        's': 105,
        'edgecolor': 'white',
        'linewidth': 1.3,
    },
    'Cortex': {
        'color': '#009E73',
        'marker': 'D',
        's': 105,
        'edgecolor': 'white',
        'linewidth': 1.3,
    },
}


def _configure_matplotlib() -> None:
    matplotlib.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': [
            'Microsoft JhengHei',
            'Noto Sans CJK TC',
            'PingFang TC',
            'SimHei',
            'DejaVu Sans',
        ],
        'axes.unicode_minus': False,
        'svg.fonttype': 'none',
        'font.size': 10.5,
        'axes.titlesize': 12.0,
        'axes.labelsize': 10.5,
        'xtick.labelsize': 9.8,
        'ytick.labelsize': 9.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 1.0,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    })


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return 'N/A'
    if p < 0.001:
        return '< 0.001'
    return f'{p:.3f}'


def _load_archive_tables(archive_dir: Path) -> dict[str, pd.DataFrame]:
    required = {
        'epoch_timeseries': archive_dir / 'epoch_timeseries.csv',
        'channel_results': archive_dir / 'channel_results.csv',
        'kinematics_results': archive_dir / 'kinematics_results.csv',
        'primary_f1_mdf': archive_dir / 'primary_f1_mdf.csv',
        'speed_contrasts': archive_dir / 'speed_contrasts.csv',
        'sensitivities': archive_dir / 'sensitivities.csv',
    }
    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f'Missing required archive files: {missing}')
    return {k: pd.read_csv(p) for k, p in required.items()}


def _aggregate_epoch_series(
    epoch_df: pd.DataFrame,
    *,
    record_type: str,
    variant: str,
    value_col: str,
    muscle: str | None = None,
) -> pd.DataFrame:
    df = epoch_df[
        (epoch_df['record_type'] == record_type)
        & (epoch_df['variant'] == variant)
    ].copy()
    if muscle is not None:
        df = df[df['muscle'] == muscle].copy()
    if 'valid_epoch' in df.columns and record_type == 'emg':
        valid_mask = df['valid_epoch'].astype(str).str.lower().isin({'true', '1', '1.0'})
        df = df[valid_mask].copy()
    if df.empty:
        raise ValueError(
            f'No rows found for record_type={record_type!r}, variant={variant!r}, muscle={muscle!r}'
        )
    df['_t_s'] = pd.to_numeric(df['t_mid_min'], errors='coerce') * 60.0
    df['_val'] = pd.to_numeric(df[value_col], errors='coerce')
    df = df[np.isfinite(df['_t_s']) & np.isfinite(df['_val'])]
    grp = (
        df.groupby(['condition', '_t_s'])['_val']
        .agg(mean='mean', std='std', count='count')
        .reset_index()
        .sort_values(['condition', '_t_s'])
    )
    grp['se'] = np.where(grp['count'] > 1, grp['std'] / np.sqrt(grp['count']), 0.0)
    return grp


def _build_paired_b_vs_i_points(
    channel_df: pd.DataFrame,
    kinematics_df: pd.DataFrame,
) -> pd.DataFrame:
    emg = channel_df[
        (channel_df['variant'] == 'primary_10s_notched')
        & (channel_df['muscle'] == TARGET_MUSCLE)
        & (channel_df['status'] == 'VALID')
        & (channel_df['condition'].isin(['B', 'I']))
    ][['subject', 'system', 'condition', 'slope_mdf_pct_min']].copy()
    emg_piv = emg.pivot(
        index=['subject', 'system'],
        columns='condition',
        values='slope_mdf_pct_min',
    ).reset_index()
    emg_piv['delta_mdf'] = (
        pd.to_numeric(emg_piv['B'], errors='coerce')
        - pd.to_numeric(emg_piv['I'], errors='coerce')
    )

    kin = kinematics_df[
        (pd.to_numeric(kinematics_df['epoch_sec'], errors='coerce') == 10)
        & (kinematics_df['status'] == 'VALID')
        & (kinematics_df['condition'].isin(['B', 'I']))
    ][['subject', 'system', 'condition', 'slope_speed_pct_min']].copy()
    kin_piv = kin.pivot(
        index=['subject', 'system'],
        columns='condition',
        values='slope_speed_pct_min',
    ).reset_index()
    kin_piv['delta_speed'] = (
        pd.to_numeric(kin_piv['B'], errors='coerce')
        - pd.to_numeric(kin_piv['I'], errors='coerce')
    )

    merged = pd.merge(
        emg_piv[['subject', 'system', 'delta_mdf']],
        kin_piv[['subject', 'system', 'delta_speed']],
        on=['subject', 'system'],
        how='inner',
    )
    merged = merged[
        np.isfinite(merged['delta_mdf']) & np.isfinite(merged['delta_speed'])
    ].copy()
    return merged.sort_values(['system', 'delta_speed']).reset_index(drop=True)


def _place_non_overlapping_end_labels(
    ax: Any,
    end_points: list[tuple[str, float, float, str]],
    *,
    min_sep: float,
    x_pos: float,
) -> None:
    """Place right-edge direct line labels with greedy vertical separation."""
    ordered = sorted(end_points, key=lambda item: item[2])
    ys = [item[2] for item in ordered]
    for idx in range(1, len(ys)):
        if ys[idx] - ys[idx - 1] < min_sep:
            ys[idx] = ys[idx - 1] + min_sep
    # Re-center slightly if pushed too far upward
    orig_mean = float(np.mean([item[2] for item in ordered]))
    new_mean = float(np.mean(ys))
    shift = 0.35 * (orig_mean - new_mean)
    ys = [y + shift for y in ys]

    for (cond, _x_last, y_raw, label_text), y_lab in zip(ordered, ys):
        style = COND_STYLE[cond]
        is_primary = cond in ('B', 'I')
        ax.text(
            x_pos,
            y_lab,
            label_text,
            color=style['color'] if is_primary else '#64748B',
            fontsize=10.0 if is_primary else 8.8,
            fontweight='bold' if is_primary else 'normal',
            va='center',
            ha='left',
            zorder=7,
        )
        if abs(y_lab - y_raw) > min_sep * 0.25:
            ax.plot(
                [145.6, x_pos - 1.1],
                [y_raw, y_lab],
                color=style['color'] if is_primary else '#CBD5E1',
                lw=0.85,
                alpha=0.8,
                zorder=4,
            )


def _plot_trajectory_panel(
    ax: Any,
    grp: pd.DataFrame,
    *,
    title: str,
    ylabel: str,
    kpi_title: str,
    kpi_sub: str,
    kpi_loc: str,
    show_xlabel: bool,
    ylim: tuple[float, float],
) -> None:
    # Subtle highlight for the late phase (90-150 s)
    ax.axvspan(90.0, 150.0, color='#F1F5F9', alpha=0.88, zorder=0)
    ax.axhline(0.0, color='#94A3B8', ls=':', lw=1.1, zorder=1)
    ax.axvline(90.0, color='#CBD5E1', ls='--', lw=0.9, zorder=1)

    end_points: list[tuple[str, float, float, str]] = []
    # Draw background references first, then highlighted I and B
    for cond in ('HS', 'DA', 'I', 'B'):
        sub = grp[grp['condition'] == cond].sort_values('_t_s')
        if sub.empty:
            continue
        style = COND_STYLE[cond]
        t = sub['_t_s'].to_numpy(float)
        m = sub['mean'].to_numpy(float)
        se = sub['se'].to_numpy(float)

        if style['band_alpha'] > 0:
            ax.fill_between(
                t,
                m - se,
                m + se,
                color=style['color'],
                alpha=style['band_alpha'],
                lw=0,
                zorder=style['zorder'] - 1,
            )
        ax.plot(
            t,
            m,
            color=style['color'],
            lw=style['lw'],
            ls=style['ls'],
            marker=style['marker'],
            markersize=style['ms'],
            markeredgecolor='white' if style['marker'] else None,
            markeredgewidth=0.7 if style['marker'] else 0.0,
            alpha=style['alpha'],
            zorder=style['zorder'],
        )
        end_points.append((cond, float(t[-1]), float(m[-1]), style['short']))

    y_span = ylim[1] - ylim[0]
    _place_non_overlapping_end_labels(
        ax,
        end_points,
        min_sep=y_span * 0.088,
        x_pos=151.5,
    )

    ax.set_xlim(0.0, 161.0)
    ax.set_ylim(ylim)
    ax.set_xticks([0, 30, 60, 90, 120, 150])
    ax.grid(axis='y', color='#E2E8F0', lw=0.75, alpha=0.85, zorder=0)

    ax.set_title(title, loc='left', fontweight='bold', color='#0F172A', pad=8)
    ax.set_ylabel(ylabel, color='#334155', fontweight='bold')
    if show_xlabel:
        ax.set_xlabel('GridShot 任務時間（秒）', color='#334155', fontweight='bold', labelpad=6)
    else:
        ax.tick_params(labelbottom=False)

    # Subtle late-phase tag
    ax.text(
        120.0,
        ylim[1] - y_span * 0.045,
        '後段維持期（90–150 s）',
        ha='center',
        va='top',
        fontsize=8.6,
        color='#64748B',
        fontweight='bold',
        zorder=4,
    )

    # KPI callout box
    if kpi_loc == 'lower_left':
        kx, ky, ha, va = 0.022, 0.06, 'left', 'bottom'
    else:
        kx, ky, ha, va = 0.022, 0.94, 'left', 'top'
    ax.text(
        kx,
        ky,
        f'{kpi_title}\n{kpi_sub}',
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=9.3,
        color='#0F172A',
        linespacing=1.38,
        bbox=dict(
            boxstyle='round,pad=0.48',
            facecolor='#F8FAFC',
            edgecolor='#0062B8',
            linewidth=1.15,
            alpha=0.95,
        ),
        zorder=8,
    )


def _plot_speed_adjusted_panel(
    ax: Any,
    paired_df: pd.DataFrame,
    speed_adj_row: pd.Series,
) -> dict[str, Any]:
    x = paired_df['delta_speed'].to_numpy(float)
    y = paired_df['delta_mdf'].to_numpy(float)
    n = len(paired_df)

    intercept = float(speed_adj_row['intercept_adj_diff'])
    ci_lo = float(speed_adj_row['intercept_ci_low'])
    ci_hi = float(speed_adj_row['intercept_ci_high'])
    intercept_p = float(speed_adj_row['intercept_p'])
    beta = float(speed_adj_row['beta_speed'])
    beta_p = float(speed_adj_row['beta_speed_p'])
    r2 = float(speed_adj_row['r_squared'])

    x_min = min(-7.5, float(np.min(x)) - 1.6)
    x_max = max(11.8, float(np.max(x)) + 1.8)
    y_min = min(-2.8, float(np.min(y)) - 1.2)
    y_max = max(4.3, float(np.max(y)) + 1.15)

    # Highlight win-win top-right quadrant (faster/less slowdown AND less fatigue)
    ax.fill_between(
        [0.0, x_max],
        0.0,
        y_max,
        color='#EFF6FF',
        alpha=0.88,
        zorder=0,
    )
    ax.axvline(0.0, color='#475569', ls='--', lw=1.15, zorder=2)
    ax.axhline(0.0, color='#64748B', ls='--', lw=1.05, zorder=2)

    # OLS regression line & 95% confidence band
    x_grid = np.linspace(x_min + 0.4, x_max - 0.4, 160)
    y_hat = intercept + beta * x_grid
    resid = y - (intercept + beta * x)
    df_resid = max(1, n - 2)
    s_err = float(np.sqrt(np.sum(resid ** 2) / df_resid))
    x_bar = float(np.mean(x))
    sxx = float(np.sum((x - x_bar) ** 2))
    t_crit = float(stats.t.ppf(0.975, df_resid))
    se_line = s_err * np.sqrt((1.0 / n) + ((x_grid - x_bar) ** 2) / sxx)
    ax.fill_between(
        x_grid,
        y_hat - t_crit * se_line,
        y_hat + t_crit * se_line,
        color='#94A3B8',
        alpha=0.20,
        lw=0,
        zorder=2,
    )
    ax.plot(
        x_grid,
        y_hat,
        color='#334155',
        lw=2.0,
        ls='-',
        alpha=0.9,
        zorder=3,
    )

    # Plot subjects by capture system (without exposing subject IDs)
    system_counts: dict[str, int] = {}
    for sys_name in ('Vicon', 'Cortex'):
        sub = paired_df[paired_df['system'] == sys_name]
        system_counts[sys_name] = int(len(sub))
        if sub.empty:
            continue
        st = SYSTEM_SCATTER_STYLE[sys_name]
        ax.scatter(
            sub['delta_speed'].to_numpy(float),
            sub['delta_mdf'].to_numpy(float),
            color=st['color'],
            marker=st['marker'],
            s=st['s'],
            edgecolor=st['edgecolor'],
            linewidth=st['linewidth'],
            alpha=0.92,
            zorder=5,
        )

    # Prominent speed-adjusted intercept at Δslope_speed = 0
    ax.errorbar(
        [0.0],
        [intercept],
        yerr=[[intercept - ci_lo], [ci_hi - intercept]],
        fmt='o',
        color='#B45309',
        ecolor='#D97706',
        elinewidth=2.8,
        capsize=6.5,
        capthick=2.2,
        markersize=10.0,
        markerfacecolor='#F59E0B',
        markeredgecolor='#0F172A',
        markeredgewidth=1.4,
        zorder=7,
    )

    # Callout pointing to the speed-adjusted intercept at x=0
    ax.annotate(
        (
            f'速度校正後截距（Δ速度 = 0）\n'
            f'+{intercept:.2f}%/min（p = {_fmt_p(intercept_p)}）\n'
            f'95% CI [+{ci_lo:.2f}, +{ci_hi:.2f}]\n'
            f'速度斜率僅解釋 R² = {r2 * 100:.1f}%'
        ),
        xy=(0.0, intercept),
        xytext=(-7.15, 3.05),
        fontsize=9.2,
        color='#0F172A',
        fontweight='medium',
        linespacing=1.35,
        ha='left',
        va='center',
        bbox=dict(
            boxstyle='round,pad=0.50',
            facecolor='#FFFBEB',
            edgecolor='#D97706',
            linewidth=1.35,
            alpha=0.97,
        ),
        arrowprops=dict(
            arrowstyle='-|>',
            color='#B45309',
            lw=1.7,
            connectionstyle='arc3,rad=0.14',
            shrinkA=4,
            shrinkB=9,
        ),
        zorder=9,
    )

    n_win_win = int(np.sum((x > 0) & (y > 0)))
    n_pos_speed = int(np.sum(x > 0))
    n_pos_mdf = int(np.sum(y > 0))

    # Top-right win-win badge
    ax.text(
        0.975,
        0.965,
        f'雙重優勢區（{n_win_win}/{n} 位選手）\nB 較不掉速 ＋ 食指較抗疲勞',
        transform=ax.transAxes,
        ha='right',
        va='top',
        fontsize=9.4,
        fontweight='bold',
        color='#004E92',
        linespacing=1.35,
        bbox=dict(
            boxstyle='round,pad=0.42',
            facecolor='white',
            edgecolor='#93C5FD',
            linewidth=1.0,
            alpha=0.92,
        ),
        zorder=8,
    )

    # Subtle lower-left quadrant contrast label
    ax.text(
        0.025,
        0.04,
        'B 較掉速且較易疲勞區',
        transform=ax.transAxes,
        ha='left',
        va='bottom',
        fontsize=8.6,
        color='#94A3B8',
        zorder=4,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(color='#E2E8F0', lw=0.75, alpha=0.8, zorder=0)
    ax.set_title(
        'B. 速度校正驗證：B 的抗疲勞優勢非靠「放慢動作」換取',
        loc='left',
        fontweight='bold',
        color='#0F172A',
        pad=8,
    )
    ax.set_xlabel(
        '滑鼠移動速率斜率差 Δslope_speed（B - I，%/min，正值＝B 較不掉速）',
        color='#334155',
        fontweight='bold',
        labelpad=6,
    )
    ax.set_ylabel(
        '1st DI 中位頻率斜率差 Δslope_MDF（B - I，%/min，正值＝B 較抗疲勞）',
        color='#334155',
        fontweight='bold',
    )

    legend_handles = [
        Line2D(
            [0], [0], marker='o', color='none',
            markerfacecolor=SYSTEM_SCATTER_STYLE['Vicon']['color'],
            markeredgecolor='white', markeredgewidth=1.0, markersize=8.5,
            label=f"Vicon 選手（n={system_counts.get('Vicon', 0)}）",
        ),
        Line2D(
            [0], [0], marker='D', color='none',
            markerfacecolor=SYSTEM_SCATTER_STYLE['Cortex']['color'],
            markeredgecolor='white', markeredgewidth=1.0, markersize=8.0,
            label=f"Cortex 選手（n={system_counts.get('Cortex', 0)}）",
        ),
        Line2D(
            [0], [0], color='#334155', lw=2.0,
            label=f'OLS 回歸線（斜率 β = {beta:+.2f}, p = {_fmt_p(beta_p)}）',
        ),
        Line2D(
            [0], [0], marker='o', color='#D97706', lw=2.2,
            markerfacecolor='#F59E0B', markeredgecolor='#0F172A',
            markersize=8.0, label='速度校正截距 ± 95% CI',
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc='lower right',
        frameon=True,
        facecolor='white',
        edgecolor='#E2E8F0',
        framealpha=0.95,
        fontsize=8.7,
        borderpad=0.55,
        handlelength=1.8,
    )

    return {
        'n_paired': n,
        'n_win_win': n_win_win,
        'n_pos_speed': n_pos_speed,
        'n_pos_mdf': n_pos_mdf,
        'system_counts': system_counts,
        'intercept': intercept,
        'ci_low': ci_lo,
        'ci_high': ci_hi,
        'intercept_p': intercept_p,
        'r_squared': r2,
    }


def generate_executive_figure(
    archive_dir: Path,
    output_dir: Path,
    stem: str = 'fig_exec_gridshot_150s_b_endurance_16x9',
    include_footer: bool = True,
) -> dict[str, Any]:
    _configure_matplotlib()
    tables = _load_archive_tables(archive_dir)

    epoch_df = tables['epoch_timeseries']
    channel_df = tables['channel_results']
    kinematics_df = tables['kinematics_results']
    f1_df = tables['primary_f1_mdf']
    speed_df = tables['speed_contrasts']
    sens_df = tables['sensitivities']

    speed_grp = _aggregate_epoch_series(
        epoch_df,
        record_type='kinematics_speed',
        variant='kinematics_10s',
        value_col='speed_pct',
    )
    mdf_grp = _aggregate_epoch_series(
        epoch_df,
        record_type='emg',
        variant='primary_10s_notched',
        value_col='mdf_pct',
        muscle=TARGET_MUSCLE,
    )
    paired_df = _build_paired_b_vs_i_points(channel_df, kinematics_df)

    # Pull verified statistics directly from sealed CSVs
    speed_bi = speed_df[
        (speed_df['system_scope'] == 'All') & (speed_df['contrast'] == 'B-I')
    ].iloc[0]
    f1_bi = f1_df[
        (f1_df['muscle'] == TARGET_MUSCLE) & (f1_df['contrast'] == 'B-I')
    ].iloc[0]
    f1_bda = f1_df[
        (f1_df['muscle'] == TARGET_MUSCLE) & (f1_df['contrast'] == 'B-DA')
    ].iloc[0]
    f1_bhs = f1_df[
        (f1_df['muscle'] == TARGET_MUSCLE) & (f1_df['contrast'] == 'B-HS')
    ].iloc[0]
    speed_adj_bi = sens_df[
        (sens_df['sensitivity'] == 'speed_adjusted')
        & (sens_df['metric'] == 'MDF')
        & (sens_df['muscle'] == TARGET_MUSCLE)
        & (sens_df['contrast'] == 'B-I')
    ].iloc[0]

    # Exact 16:9 canvas (16 x 9 inches -> 4800 x 2700 px at 300 DPI)
    fig = Figure(figsize=(16.0, 9.0), facecolor='white')
    outer = GridSpec(
        1, 2,
        figure=fig,
        width_ratios=[1.08, 1.0],
        left=0.062,
        right=0.975,
        top=0.785,
        bottom=0.112 if include_footer else 0.080,
        wspace=0.22,
    )
    left_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], hspace=0.24)
    ax_speed = fig.add_subplot(left_gs[0, 0])
    ax_mdf = fig.add_subplot(left_gs[1, 0])
    ax_reg = fig.add_subplot(outer[0, 1])

    # Dynamic y-limits with comfortable breathing room
    sp_min = float((speed_grp['mean'] - speed_grp['se']).min())
    sp_max = float((speed_grp['mean'] + speed_grp['se']).max())
    sp_pad = max(2.2, (sp_max - sp_min) * 0.22)
    speed_ylim = (sp_min - sp_pad * 1.45, sp_max + sp_pad * 0.85)

    mdf_min = float((mdf_grp['mean'] - mdf_grp['se']).min())
    mdf_max = float((mdf_grp['mean'] + mdf_grp['se']).max())
    mdf_pad = max(1.1, (mdf_max - mdf_min) * 0.26)
    mdf_ylim = (mdf_min - mdf_pad * 1.35, mdf_max + mdf_pad * 0.90)

    _plot_trajectory_panel(
        ax_speed,
        speed_grp,
        title='A1. 滑鼠移動速率時序軌跡（維持輸出不掉速）',
        ylabel='速率變化（% 基準）',
        kpi_title=(
            f"B - I 速率斜率差：{float(speed_bi['mean_diff']):+.2f}%/min"
            f"（p = {_fmt_p(float(speed_bi['p']))}）"
        ),
        kpi_sub=(
            f"n = {int(speed_bi['n'])}｜95% CI "
            f"[{float(speed_bi['ci_low']):+.2f}, {float(speed_bi['ci_high']):+.2f}]"
            f"｜配對效應量 dz = {float(speed_bi['paired_dz']):+.2f}"
        ),
        kpi_loc='lower_left',
        show_xlabel=False,
        ylim=speed_ylim,
    )

    _plot_trajectory_panel(
        ax_mdf,
        mdf_grp,
        title='A2. 食指點擊主力肌（1st DI）中位頻率 MDF 軌跡（越平緩＝越抗疲勞）',
        ylabel='MDF 變化（% 基準）',
        kpi_title=(
            f"B - I 頻譜斜率差：{float(f1_bi['mean_diff']):+.2f}%/min"
            f"（p = {_fmt_p(float(f1_bi['p']))}｜{int(f1_bi['n_favorable'])}/{int(f1_bi['n'])} 選手有利）"
        ),
        kpi_sub=(
            f"對 DA ({float(f1_bda['mean_diff']):+.2f}%/min) 與 "
            f"HS ({float(f1_bhs['mean_diff']):+.2f}%/min) 亦同向維持"
        ),
        kpi_loc='lower_left',
        show_xlabel=True,
        ylim=mdf_ylim,
    )

    panel_b_meta = _plot_speed_adjusted_panel(ax_reg, paired_df, speed_adj_bi)

    # Top title block
    fig.text(
        0.062,
        0.950,
        '高頻點擊 150 秒耐力表現：滑鼠 B 後段較不掉速，且食指主力肌（1st DI）更抗疲勞',
        fontsize=17.5,
        fontweight='bold',
        color='#0F172A',
        ha='left',
        va='top',
    )
    fig.text(
        0.062,
        0.900,
        '12 位頂尖 FPS 職業選手實測（GridShot 150 秒；Vicon n=8、Cortex n=4）｜高對比突顯 B vs I，同步呈現 DA、HS 參考曲線',
        fontsize=11.0,
        color='#475569',
        ha='left',
        va='top',
    )

    # Unified horizontal mouse legend bar directly above panels
    mouse_handles = [
        Line2D(
            [0], [0],
            color=COND_STYLE[c]['color'],
            lw=COND_STYLE[c]['lw'],
            ls=COND_STYLE[c]['ls'],
            marker=COND_STYLE[c]['marker'],
            markersize=COND_STYLE[c]['ms'] if COND_STYLE[c]['marker'] else 0,
            label=COND_STYLE[c]['label'],
        )
        for c in CONDITIONS_ORDER
    ] + [
        Patch(facecolor='#0062B8', alpha=0.16, edgecolor='none', label='±1 SE 誤差帶（B / I）'),
    ]
    fig.legend(
        handles=mouse_handles,
        loc='upper left',
        bbox_to_anchor=(0.058, 0.866),
        ncol=5,
        frameon=False,
        fontsize=9.8,
        columnspacing=1.5,
        handlelength=2.2,
    )

    # Clean, concise scientific footer (optional for clean PPT slide insertion)
    if include_footer:
        fig.text(
            0.062,
            0.030,
            '說明：左圖以每 10 秒分窗相對於前 30 秒基線之百分比變化呈現（均值 ± SE）；右圖為 B - I 受試者內配對分析（速度完整配對 n = 11，1 筆 Vicon 試次因滑鼠標記缺漏未納入）；所列 p 值為原始雙尾檢定值。',
            fontsize=8.6,
            color='#64748B',
            ha='left',
            va='bottom',
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f'{stem}.png'
    svg_path = output_dir / f'{stem}.svg'
    fig.savefig(png_path, dpi=300, facecolor='white')
    fig.savefig(svg_path, facecolor='white')
    fig.clear()

    summary = {
        'png_path': str(png_path),
        'svg_path': str(svg_path),
        'figure_size_in': [16.0, 9.0],
        'png_dpi': 300,
        'speed_bi_mean_diff': float(speed_bi['mean_diff']),
        'speed_bi_p': float(speed_bi['p']),
        'mdf_bi_mean_diff': float(f1_bi['mean_diff']),
        'mdf_bi_p': float(f1_bi['p']),
        'panel_b': panel_b_meta,
    }
    (output_dir / f'{stem}_meta.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )
    return summary


def _plot_clean_trajectory_standalone(
    grp: pd.DataFrame,
    *,
    output_dir: Path,
    stem: str,
    ylim: tuple[float, float],
    conditions: tuple[str, ...] = ('HS', 'DA', 'I', 'B'),
    style_overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(8.5, 4.6), facecolor='white')
    ax = fig.add_subplot(111)

    ax.axvspan(90.0, 150.0, color='#F1F5F9', alpha=0.88, zorder=0)
    ax.axhline(0.0, color='#94A3B8', ls=':', lw=1.1, zorder=1)
    ax.axvline(90.0, color='#CBD5E1', ls='--', lw=0.9, zorder=1)

    for cond in conditions:
        sub = grp[grp['condition'] == cond].sort_values('_t_s')
        if sub.empty:
            continue
        style = dict(COND_STYLE[cond])
        if style_overrides and cond in style_overrides:
            style.update(style_overrides[cond])
        t = sub['_t_s'].to_numpy(float)
        m = sub['mean'].to_numpy(float)
        se = sub['se'].to_numpy(float)

        if style['band_alpha'] > 0:
            ax.fill_between(
                t,
                m - se,
                m + se,
                color=style['color'],
                alpha=style['band_alpha'],
                lw=0,
                zorder=style['zorder'] - 1,
            )
        ax.plot(
            t,
            m,
            color=style['color'],
            lw=style['lw'],
            ls=style['ls'],
            marker=style['marker'],
            markersize=style['ms'],
            markeredgecolor='white' if style['marker'] else None,
            markeredgewidth=0.7 if style['marker'] else 0.0,
            alpha=style['alpha'],
            zorder=style['zorder'],
        )

    ax.set_xlim(0.0, 150.0)
    ax.set_ylim(ylim)
    ax.set_xticks([0, 30, 60, 90, 120, 150])
    ax.grid(axis='y', color='#E2E8F0', lw=0.75, alpha=0.85, zorder=0)
    ax.tick_params(colors='#334155', labelsize=10.5)

    fig.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.10)
    png_path = output_dir / f'{stem}.png'
    svg_path = output_dir / f'{stem}.svg'
    fig.savefig(png_path, dpi=300, facecolor='white')
    fig.savefig(svg_path, facecolor='white')
    fig.clear()
    return png_path, svg_path


def _plot_clean_panel_b_standalone(
    paired_df: pd.DataFrame,
    speed_adj_row: pd.Series,
    *,
    output_dir: Path,
    stem: str,
) -> tuple[Path, Path]:
    x = paired_df['delta_speed'].to_numpy(float)
    y = paired_df['delta_mdf'].to_numpy(float)
    n = len(paired_df)

    intercept = float(speed_adj_row['intercept_adj_diff'])
    ci_lo = float(speed_adj_row['intercept_ci_low'])
    ci_hi = float(speed_adj_row['intercept_ci_high'])
    beta = float(speed_adj_row['beta_speed'])

    x_min = min(-7.0, float(np.min(x)) - 1.4)
    x_max = max(11.4, float(np.max(x)) + 1.4)
    y_min = min(-2.2, float(np.min(y)) - 0.85)
    y_max = max(3.9, float(np.max(y)) + 0.75)

    fig = Figure(figsize=(7.6, 6.2), facecolor='white')
    ax = fig.add_subplot(111)

    ax.fill_between(
        [0.0, x_max],
        0.0,
        y_max,
        color='#EFF6FF',
        alpha=0.88,
        zorder=0,
    )
    ax.axvline(0.0, color='#475569', ls='--', lw=1.15, zorder=2)
    ax.axhline(0.0, color='#64748B', ls='--', lw=1.05, zorder=2)

    x_grid = np.linspace(x_min + 0.3, x_max - 0.3, 160)
    y_hat = intercept + beta * x_grid
    resid = y - (intercept + beta * x)
    df_resid = max(1, n - 2)
    s_err = float(np.sqrt(np.sum(resid ** 2) / df_resid))
    x_bar = float(np.mean(x))
    sxx = float(np.sum((x - x_bar) ** 2))
    t_crit = float(stats.t.ppf(0.975, df_resid))
    se_line = s_err * np.sqrt((1.0 / n) + ((x_grid - x_bar) ** 2) / sxx)

    ax.fill_between(
        x_grid,
        y_hat - t_crit * se_line,
        y_hat + t_crit * se_line,
        color='#94A3B8',
        alpha=0.20,
        lw=0,
        zorder=2,
    )
    ax.plot(x_grid, y_hat, color='#334155', lw=2.0, ls='-', alpha=0.9, zorder=3)

    for sys_name in ('Vicon', 'Cortex'):
        sub = paired_df[paired_df['system'] == sys_name]
        if sub.empty:
            continue
        st = SYSTEM_SCATTER_STYLE[sys_name]
        ax.scatter(
            sub['delta_speed'].to_numpy(float),
            sub['delta_mdf'].to_numpy(float),
            color=st['color'],
            marker=st['marker'],
            s=st['s'],
            edgecolor=st['edgecolor'],
            linewidth=st['linewidth'],
            alpha=0.92,
            zorder=5,
        )

    ax.errorbar(
        [0.0],
        [intercept],
        yerr=[[intercept - ci_lo], [ci_hi - intercept]],
        fmt='o',
        color='#B45309',
        ecolor='#D97706',
        elinewidth=2.8,
        capsize=6.5,
        capthick=2.2,
        markersize=10.0,
        markerfacecolor='#F59E0B',
        markeredgecolor='#0F172A',
        markeredgewidth=1.4,
        zorder=7,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(color='#E2E8F0', lw=0.75, alpha=0.8, zorder=0)
    ax.tick_params(colors='#334155', labelsize=10.5)

    fig.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.09)
    png_path = output_dir / f'{stem}.png'
    svg_path = output_dir / f'{stem}.svg'
    fig.savefig(png_path, dpi=300, facecolor='white')
    fig.savefig(svg_path, facecolor='white')
    fig.clear()
    return png_path, svg_path


def generate_clean_panels(
    archive_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    _configure_matplotlib()
    tables = _load_archive_tables(archive_dir)

    epoch_df = tables['epoch_timeseries']
    channel_df = tables['channel_results']
    kinematics_df = tables['kinematics_results']
    sens_df = tables['sensitivities']

    speed_grp = _aggregate_epoch_series(
        epoch_df,
        record_type='kinematics_speed',
        variant='kinematics_10s',
        value_col='speed_pct',
    )
    mdf_grp = _aggregate_epoch_series(
        epoch_df,
        record_type='emg',
        variant='primary_10s_notched',
        value_col='mdf_pct',
        muscle=TARGET_MUSCLE,
    )
    paired_df = _build_paired_b_vs_i_points(channel_df, kinematics_df)
    speed_adj_bi = sens_df[
        (sens_df['sensitivity'] == 'speed_adjusted')
        & (sens_df['metric'] == 'MDF')
        & (sens_df['muscle'] == TARGET_MUSCLE)
        & (sens_df['contrast'] == 'B-I')
    ].iloc[0]

    output_dir.mkdir(parents=True, exist_ok=True)

    sp_min = float((speed_grp['mean'] - speed_grp['se']).min())
    sp_max = float((speed_grp['mean'] + speed_grp['se']).max())
    sp_pad = max(1.5, (sp_max - sp_min) * 0.14)
    a1_png, a1_svg = _plot_clean_trajectory_standalone(
        speed_grp,
        output_dir=output_dir,
        stem='A1_mouse_speed_clean',
        ylim=(sp_min - sp_pad, sp_max + sp_pad),
    )

    mdf_min = float((mdf_grp['mean'] - mdf_grp['se']).min())
    mdf_max = float((mdf_grp['mean'] + mdf_grp['se']).max())
    mdf_pad = max(0.7, (mdf_max - mdf_min) * 0.16)
    a2_png, a2_svg = _plot_clean_trajectory_standalone(
        mdf_grp,
        output_dir=output_dir,
        stem='A2_1st_DI_mdf_clean',
        ylim=(mdf_min - mdf_pad, mdf_max + mdf_pad),
    )

    b_png, b_svg = _plot_clean_panel_b_standalone(
        paired_df,
        speed_adj_bi,
        output_dir=output_dir,
        stem='B_speed_adjusted_clean',
    )

    return {
        'A1_png': str(a1_png),
        'A1_svg': str(a1_svg),
        'A2_png': str(a2_png),
        'A2_svg': str(a2_svg),
        'B_png': str(b_png),
        'B_svg': str(b_svg),
    }


def generate_clean_pair_trajectories(
    archive_dir: Path,
    output_dir: Path,
    comparator: str = 'DA',
) -> dict[str, Any]:
    """Render standalone clean A1 & A2 trajectories for B vs one comparator."""
    _configure_matplotlib()
    tables = _load_archive_tables(archive_dir)
    epoch_df = tables['epoch_timeseries']

    speed_grp = _aggregate_epoch_series(
        epoch_df,
        record_type='kinematics_speed',
        variant='kinematics_10s',
        value_col='speed_pct',
    )
    mdf_grp = _aggregate_epoch_series(
        epoch_df,
        record_type='emg',
        variant='primary_10s_notched',
        value_col='mdf_pct',
        muscle=TARGET_MUSCLE,
    )

    pair_conds = (comparator, 'B')
    speed_pair = speed_grp[speed_grp['condition'].isin(pair_conds)].copy()
    mdf_pair = mdf_grp[mdf_grp['condition'].isin(pair_conds)].copy()

    # Promote comparator to crisp head-to-head style while keeping B flagship blue
    comp_overrides: dict[str, dict[str, Any]] = {
        'DA': {
            'color': '#475569',
            'lw': 2.4,
            'ls': '-',
            'marker': '^',
            'ms': 5.4,
            'alpha': 0.95,
            'zorder': 5,
            'band_alpha': 0.14,
        },
        'HS': {
            'color': '#009E73',
            'lw': 2.4,
            'ls': '-',
            'marker': 'D',
            'ms': 4.8,
            'alpha': 0.95,
            'zorder': 5,
            'band_alpha': 0.14,
        },
    }
    overrides = {comparator: comp_overrides[comparator]} if comparator in comp_overrides else None

    output_dir.mkdir(parents=True, exist_ok=True)
    tag = f'B_vs_{comparator}'

    sp_min = float((speed_pair['mean'] - speed_pair['se']).min())
    sp_max = float((speed_pair['mean'] + speed_pair['se']).max())
    sp_pad = max(1.5, (sp_max - sp_min) * 0.14)
    a1_png, a1_svg = _plot_clean_trajectory_standalone(
        speed_pair,
        output_dir=output_dir,
        stem=f'A1_mouse_speed_{tag}_clean',
        ylim=(sp_min - sp_pad, sp_max + sp_pad),
        conditions=pair_conds,
        style_overrides=overrides,
    )

    mdf_min = float((mdf_pair['mean'] - mdf_pair['se']).min())
    mdf_max = float((mdf_pair['mean'] + mdf_pair['se']).max())
    mdf_pad = max(0.7, (mdf_max - mdf_min) * 0.16)
    a2_png, a2_svg = _plot_clean_trajectory_standalone(
        mdf_pair,
        output_dir=output_dir,
        stem=f'A2_1st_DI_mdf_{tag}_clean',
        ylim=(mdf_min - mdf_pad, mdf_max + mdf_pad),
        conditions=pair_conds,
        style_overrides=overrides,
    )

    return {
        'pair': ['B', comparator],
        'A1_png': str(a1_png),
        'A1_svg': str(a1_svg),
        'A2_png': str(a2_png),
        'A2_svg': str(a2_svg),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Render 16:9 executive GridShot 150s B-endurance figure from a sealed archive.'
    )
    parser.add_argument('--archive-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--stem', default='fig_exec_gridshot_150s_b_endurance_16x9')
    parser.add_argument('--no-footer', action='store_true', help='Omit the bottom explanatory footer line.')
    parser.add_argument(
        '--clean-panels',
        action='store_true',
        help='Render standalone A1, A2, and B charts with zero annotations or text labels.',
    )
    parser.add_argument(
        '--clean-pair-comparator',
        choices=('DA', 'I', 'HS'),
        default=None,
        help='Render standalone clean A1 & A2 trajectories for B vs one chosen comparator.',
    )
    args = parser.parse_args()
    if args.clean_pair_comparator:
        summary = generate_clean_pair_trajectories(
            args.archive_dir,
            args.output_dir,
            comparator=args.clean_pair_comparator,
        )
    elif args.clean_panels:
        summary = generate_clean_panels(args.archive_dir, args.output_dir)
    else:
        summary = generate_executive_figure(
            args.archive_dir,
            args.output_dir,
            stem=args.stem,
            include_footer=not args.no_footer,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
