"""GridShot 150s JASA fatigue figures and Traditional Chinese exploratory reports.

Generates 5 publication-quality figure pairs (PNG @ 180 dpi + SVG) and paired
REPORT.md / REPORT.html documents with explicit PROVISIONAL status and honest
substantiation boundaries per verification/gridshot_jasa_fatigue/SPEC.md.
"""
from __future__ import annotations

import html
import os
from pathlib import Path
import tempfile
from typing import Any

os.environ.setdefault(
    'MPLCONFIGDIR',
    str(Path(tempfile.gettempdir()) / 'gridshot-jasa-mpl'),
)
import matplotlib

matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from gridshot_jasa_signal import ALL_MUSCLES, PRIMARY_MUSCLES, SECONDARY_MUSCLES
from gridshot_jasa_stats import CONTRASTS, PRIMARY_FAMILY_SIZE

CONDITIONS = ('B', 'I', 'DA', 'HS')
CONDITION_COLORS = {
    'B': '#343a40',
    'I': '#0072B2',
    'DA': '#D55E00',
    'HS': '#009E73',
}
CONDITION_MARKERS = {
    'B': 'o',
    'I': 's',
    'DA': '^',
    'HS': 'D',
}
SYSTEM_ORDER = ('All', 'Vicon', 'Cortex')
SYSTEM_COLORS = {
    'All': '#1f2937',
    'Vicon': '#0072B2',
    'Cortex': '#D55E00',
}
SYSTEM_MARKERS = {
    'All': 'o',
    'Vicon': 's',
    'Cortex': '^',
}

MUSCLE_SHORT = {
    'Extensor Carpi Radialis': 'ECR',
    'Extensor Carpi Ulnaris': 'ECU',
    'Flexor Carpi Radialis': 'FCR',
    '1st Dorsal Interosseous': '1st DI',
    'Abductor Digiti Quinti': 'ADQ',
    'Extensor Indicis': 'EI',
    'Biceps Brachii': 'BIC',
    'Triceps Brachii': 'TRI',
}
MUSCLE_ZH = {
    'Extensor Carpi Radialis': '橈側伸腕肌',
    'Extensor Carpi Ulnaris': '尺側伸腕肌',
    'Flexor Carpi Radialis': '橈側屈腕肌',
    '1st Dorsal Interosseous': '第一背側骨間肌',
    'Abductor Digiti Quinti': '小指外展肌',
    'Extensor Indicis': '示指伸肌',
    'Biceps Brachii': '肱二頭肌',
    'Triceps Brachii': '肱三頭肌',
}

FIGURE_SPECS = (
    ('fig01_f1_f2_forest', '圖 1：主分析家族 F1（Δslope_MDF）與 F2（Δslope_RMS）受試者內 B − C 配對森林圖'),
    ('fig02_jasa_quadrants', '圖 2：六條主力肌 JASA 四象限散佈圖（slope_RMS vs slope_MDF）'),
    ('fig03_trajectories_150s', '圖 3：六條主力肌 150 秒正規化時序軌跡（MDF_pct 與 RMS_pct，均值 ± SE）'),
    ('fig04_mouse_speed_150s', '圖 4：滑鼠水平移動速率 150 秒正規化軌跡與跨系統 Δslope_speed 對比'),
    ('fig05_system_sensitivity', '圖 5：跨系統分層敏感度（All vs Vicon vs Cortex）— F1 Δslope_MDF 與 F2 Δslope_RMS'),
)


def _configure_matplotlib() -> None:
    matplotlib.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Microsoft JhengHei', 'Noto Sans CJK TC', 'SimHei', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'svg.fonttype': 'none',
        'font.size': 9.5,
        'axes.titlesize': 10.5,
        'axes.labelsize': 9.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    })


def _save_fig(fig: Figure, fig_dir: Path, stem: str) -> tuple[Path, Path]:
    png_path = fig_dir / f'{stem}.png'
    svg_path = fig_dir / f'{stem}.svg'
    fig.savefig(png_path, dpi=180, bbox_inches='tight', facecolor='white')
    fig.savefig(svg_path, bbox_inches='tight', facecolor='white')
    fig.clear()
    return png_path, svg_path


def _pick_col(df: pd.DataFrame | None, candidates: tuple[str, ...]) -> str | None:
    if df is None or df.empty:
        return None
    for name in candidates:
        if name in df.columns:
            return name
    return None


def _contrast_comparator(contrast: Any) -> str:
    if isinstance(contrast, (tuple, list)) and len(contrast) == 2:
        return str(contrast[1]).strip()
    text = str(contrast).replace('−', '-').replace(' ', '')
    for cond in ('I', 'DA', 'HS'):
        if text.endswith('-' + cond) or text.startswith(cond + '-'):
            return cond
    return 'I'


def _contrast_plot_label(contrast: Any) -> str:
    comp = _contrast_comparator(contrast)
    return f'B - {comp}'


def _contrast_label(contrast: Any) -> str:
    comp = _contrast_comparator(contrast)
    return f'B − {comp}'


def _muscle_label(muscle: str) -> str:
    short = MUSCLE_SHORT.get(muscle, muscle)
    zh = MUSCLE_ZH.get(muscle, '')
    return f'{short} {zh}'.strip()


def _as_df(obj: Any) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj.copy()
    if isinstance(obj, list):
        return pd.DataFrame(obj)
    return pd.DataFrame()


def _filter_primary_channels(channel_df: pd.DataFrame) -> pd.DataFrame:
    df = _as_df(channel_df)
    if df.empty:
        return df
    if 'variant' in df.columns:
        primary = df[df['variant'] == 'primary_10s_notched']
        if not primary.empty:
            df = primary
    if 'status' in df.columns:
        valid = df[df['status'].astype(str).str.upper().isin({'VALID', 'OK', 'VALID_JASA', 'VALID_EXPLORATORY'})]
        if not valid.empty:
            df = valid
    return df


def _filter_primary_epochs(epoch_df: pd.DataFrame) -> pd.DataFrame:
    df = _as_df(epoch_df)
    if df.empty:
        return df
    if 'variant' in df.columns:
        primary = df[df['variant'] == 'primary_10s_notched']
        if not primary.empty:
            df = primary
    elif 'epoch_sec' in df.columns:
        primary = df[np.isclose(pd.to_numeric(df['epoch_sec'], errors='coerce'), 10.0)]
        if not primary.empty:
            df = primary
    return df


def _extract_stat_row(
    df: pd.DataFrame,
    muscle: str | None,
    contrast: Any,
    system: str = 'All',
    sens_df: pd.DataFrame | None = None,
    metric_tag: str | None = None,
) -> pd.Series | None:
    target_comp = _contrast_comparator(contrast)

    def _match(frame: pd.DataFrame | None, require_sys: bool = True) -> pd.Series | None:
        if frame is None or frame.empty:
            return None
        sub = frame
        if require_sys:
            sys_col = _pick_col(sub, ('system_scope', 'system'))
            if sys_col is not None:
                sub = sub[sub[sys_col] == system]
            elif system != 'All':
                return None
        if muscle is not None and 'muscle' in sub.columns:
            sub = sub[sub['muscle'] == muscle]
        if 'contrast' in sub.columns:
            mask = sub['contrast'].astype(str).apply(lambda c: _contrast_comparator(c) == target_comp)
            sub = sub[mask]
        elif 'cond_c' in sub.columns:
            sub = sub[sub['cond_c'].astype(str) == target_comp]
        if sub.empty:
            return None
        return sub.iloc[0]

    hit = _match(df, require_sys=True)
    if hit is not None:
        return hit

    if system in ('Vicon', 'Cortex') and sens_df is not None and not sens_df.empty:
        sens_name = 'system_vicon' if system == 'Vicon' else 'system_cortex'
        sub = sens_df
        if 'sensitivity' in sub.columns:
            sub = sub[sub['sensitivity'] == sens_name]
        if metric_tag is not None and 'metric' in sub.columns:
            sub = sub[sub['metric'].astype(str).str.upper() == metric_tag.upper()]
        return _match(sub, require_sys=False)
    return None


def _get_val(row: pd.Series | None, candidates: tuple[str, ...]) -> float:
    if row is None:
        return float('nan')
    for key in candidates:
        if key in row.index:
            val = row[key]
            try:
                fval = float(val)
                if np.isfinite(fval):
                    return fval
            except (TypeError, ValueError):
                continue
    return float('nan')


def _get_int(row: pd.Series | None, candidates: tuple[str, ...]) -> int:
    val = _get_val(row, candidates)
    return int(round(val)) if np.isfinite(val) else 0


def _fmt_num(val: Any, digits: int = 2, signed: bool = False) -> str:
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return '—'
    if not np.isfinite(fval):
        return '—'
    fmt = f'{{:{("+" if signed else "")}.{digits}f}}'
    return fmt.format(fval)


def _fmt_p(val: Any) -> str:
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return '—'
    if not np.isfinite(fval):
        return '—'
    if fval < 0.001:
        return '<0.001'
    return f'{fval:.3f}'


def _plot_fig01_f1_f2_forest(
    fig_dir: Path,
    f1_df: pd.DataFrame,
    f2_df: pd.DataFrame,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(13.8, 6.4), layout='constrained')
    axes = fig.subplots(1, 2, sharey=True)
    contrasts = list(CONTRASTS)
    offsets = np.linspace(-0.22, 0.22, len(contrasts))
    muscles = list(PRIMARY_MUSCLES)

    panels = [
        (
            axes[0],
            f1_df,
            '主家族 F1：Δslope_MDF (B - C, %/min)',
            'Δslope_MDF (%/min)\n正值 (> 0) = B 中位頻率下降較緩（較抗疲勞方向）',
            True,
        ),
        (
            axes[1],
            f2_df,
            '主家族 F2：Δslope_RMS (B - C, %/min)',
            'Δslope_RMS (%/min)\n負值 (< 0) = B 振幅上升較緩（較省力方向）',
            False,
        ),
    ]

    mean_keys = ('mean_diff', 'mean', 'diff_mean', 'estimate')
    lo_keys = ('ci_low', 'ci_lo', 'ci95_low')
    hi_keys = ('ci_high', 'ci_hi', 'ci95_high')
    p_bonf_keys = ('p_bonf', 'p_bonferroni', 'p_adj')
    n_keys = ('n', 'n_pairs')

    for ax_idx, (ax, df, title, xlabel, positive_is_favorable) in enumerate(panels):
        xs_all: list[float] = [0.0]
        annotations: list[tuple[float, str]] = []
        for m_idx, muscle in enumerate(muscles):
            for c_idx, contrast in enumerate(contrasts):
                row = _extract_stat_row(df, muscle, contrast, system='All')
                y_pos = m_idx + offsets[c_idx]
                comp = _contrast_comparator(contrast)
                color = CONDITION_COLORS[comp]
                mean_v = _get_val(row, mean_keys)
                lo_v = _get_val(row, lo_keys)
                hi_v = _get_val(row, hi_keys)
                p_bonf = _get_val(row, p_bonf_keys)
                n_val = _get_int(row, n_keys)

                if np.isfinite(mean_v):
                    xs_all.append(mean_v)
                    if np.isfinite(lo_v) and np.isfinite(hi_v) and n_val >= 3:
                        xs_all.extend([lo_v, hi_v])
                        ax.errorbar(
                            mean_v,
                            y_pos,
                            xerr=[[max(0.0, mean_v - lo_v)], [max(0.0, hi_v - mean_v)]],
                            fmt='o',
                            color=color,
                            markersize=5.2,
                            capsize=2.8,
                            lw=1.3,
                            zorder=4,
                        )
                    else:
                        ax.plot(mean_v, y_pos, 'o', color=color, markersize=5.0, zorder=4)
                    label_txt = f'n={n_val}, p_b={_fmt_p(p_bonf)}' if n_val >= 3 else f'n={n_val} (<3)'
                else:
                    label_txt = 'NA'
                annotations.append((y_pos, label_txt))

        span = max(2.0, float(np.max(np.abs(xs_all))) * 1.25)
        ax.set_xlim(-span, span * 1.48)
        if positive_is_favorable:
            ax.axvspan(0, span * 1.48, color='#e8f5e9', alpha=0.35, zorder=0)
        else:
            ax.axvspan(-span, 0, color='#e8f5e9', alpha=0.35, zorder=0)
        ax.axvline(0.0, color='#222222', ls='--', lw=1.0, zorder=2)

        for y_pos, txt in annotations:
            ax.text(
                span * 1.44,
                y_pos,
                txt,
                ha='right',
                va='center',
                fontsize=7.6,
                color='#333333',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.78, pad=0.6),
                zorder=5,
            )

        for m_idx in range(len(muscles) - 1):
            ax.axhline(m_idx + 0.5, color='#dddddd', lw=0.7, zorder=1)

        ax.set_yticks(range(len(muscles)), [_muscle_label(m) for m in muscles])
        if ax_idx == 0:
            ax.invert_yaxis()
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', alpha=0.22)

    handles = [
        Line2D([0], [0], marker='o', color=CONDITION_COLORS[_contrast_comparator(c)],
               lw=1.4, markersize=6, label=_contrast_plot_label(c))
        for c in contrasts
    ]
    fig.legend(
        handles=handles,
        loc='upper center',
        ncol=len(contrasts),
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.suptitle(
        f'GridShot 150 s JASA 主分析配對森林圖（All；Bonferroni × {PRIMARY_FAMILY_SIZE}；PROVISIONAL 探索性）',
        fontsize=12.5,
        fontweight='bold',
        y=1.08,
    )
    return _save_fig(fig, fig_dir, 'fig01_f1_f2_forest')


def _plot_fig02_jasa_quadrants(fig_dir: Path, channel_df: pd.DataFrame) -> tuple[Path, Path]:
    df = _filter_primary_channels(channel_df)
    fig = Figure(figsize=(13.6, 8.2), layout='constrained')
    axes = fig.subplots(2, 3)

    for ax, muscle in zip(axes.flat, PRIMARY_MUSCLES):
        sub = df[df['muscle'] == muscle] if (not df.empty and 'muscle' in df.columns) else pd.DataFrame()
        x_vals: list[float] = []
        y_vals: list[float] = []

        if not sub.empty and {'slope_rms_pct_min', 'slope_mdf_pct_min', 'condition'}.issubset(sub.columns):
            for cond in CONDITIONS:
                c_sub = sub[sub['condition'] == cond]
                xs = pd.to_numeric(c_sub['slope_rms_pct_min'], errors='coerce').to_numpy(float)
                ys = pd.to_numeric(c_sub['slope_mdf_pct_min'], errors='coerce').to_numpy(float)
                ok = np.isfinite(xs) & np.isfinite(ys)
                if not np.any(ok):
                    continue
                xs_ok, ys_ok = xs[ok], ys[ok]
                x_vals.extend(xs_ok.tolist())
                y_vals.extend(ys_ok.tolist())
                ax.scatter(
                    xs_ok,
                    ys_ok,
                    color=CONDITION_COLORS[cond],
                    marker=CONDITION_MARKERS[cond],
                    s=30,
                    alpha=0.68,
                    zorder=3,
                )
                ax.scatter(
                    float(np.mean(xs_ok)),
                    float(np.mean(ys_ok)),
                    color=CONDITION_COLORS[cond],
                    marker=CONDITION_MARKERS[cond],
                    edgecolor='black',
                    linewidth=1.1,
                    s=88,
                    zorder=5,
                )

        x_lim = max(5.0, float(np.max(np.abs(x_vals))) * 1.18) if x_vals else 20.0
        y_lim = max(5.0, float(np.max(np.abs(y_vals))) * 1.18) if y_vals else 20.0
        ax.set_xlim(-x_lim, x_lim)
        ax.set_ylim(-y_lim, y_lim)

        # Lower-right quadrant = Fatigue (RMS ↑, MDF ↓)
        ax.fill_between([0.0, x_lim], -y_lim, 0.0, color='#fdecea', alpha=0.55, zorder=0)
        ax.axvline(0.0, color='#444444', ls='--', lw=0.9, zorder=2)
        ax.axhline(0.0, color='#444444', ls='--', lw=0.9, zorder=2)

        ax.text(0.97, 0.04, 'Fatigue 疲勞\n(RMS↑, MDF↓)', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=7.8, color='#a61c1c', fontweight='bold')
        ax.text(0.97, 0.96, 'Force↑ 負荷增\n(RMS↑, MDF↑)', transform=ax.transAxes,
                ha='right', va='top', fontsize=7.4, color='#555555')
        ax.text(0.03, 0.96, 'Force↓ 負荷降\n(RMS↓, MDF↑)', transform=ax.transAxes,
                ha='left', va='top', fontsize=7.4, color='#555555')
        ax.text(0.03, 0.04, 'Recovery 恢復\n(RMS↓, MDF↓)', transform=ax.transAxes,
                ha='left', va='bottom', fontsize=7.4, color='#555555')

        ax.set_title(_muscle_label(muscle), fontweight='bold')
        ax.set_xlabel('slope_RMS (%/min)')
        ax.set_ylabel('slope_MDF (%/min)')
        ax.grid(alpha=0.18)

    handles = [
        Line2D([0], [0], marker=CONDITION_MARKERS[c], color='none',
               markerfacecolor=CONDITION_COLORS[c], markeredgecolor='black',
               markersize=7.5, label=f'條件 {c}')
        for c in CONDITIONS
    ]
    fig.legend(
        handles=handles,
        loc='upper center',
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.suptitle(
        'GridShot 150 s JASA 四象限分佈（小點 = 個別受試者，黑框大點 = 條件均值；PROVISIONAL）',
        fontsize=12.2,
        fontweight='bold',
        y=1.07,
    )
    return _save_fig(fig, fig_dir, 'fig02_jasa_quadrants')


def _plot_fig03_trajectories_150s(fig_dir: Path, epoch_df: pd.DataFrame) -> tuple[Path, Path]:
    df = _filter_primary_epochs(epoch_df)
    t_col = _pick_col(df, ('t_mid_min', 't_min', 'time_min', 'center_min'))
    mdf_col = _pick_col(df, ('mdf_pct', 'MDF_pct'))
    rms_col = _pick_col(df, ('rms_pct', 'RMS_pct'))

    fig = Figure(figsize=(14.2, 9.6))
    outer = GridSpec(2, 3, figure=fig, wspace=0.26, hspace=0.32, top=0.89, bottom=0.07, left=0.06, right=0.98)

    for idx, muscle in enumerate(PRIMARY_MUSCLES):
        inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[idx // 3, idx % 3], hspace=0.14)
        ax_mdf = fig.add_subplot(inner[0])
        ax_rms = fig.add_subplot(inner[1], sharex=ax_mdf)

        sub = df[df['muscle'] == muscle] if (not df.empty and 'muscle' in df.columns) else pd.DataFrame()
        for ax, y_col, y_label in (
            (ax_mdf, mdf_col, 'MDF %'),
            (ax_rms, rms_col, 'RMS %'),
        ):
            ax.axhline(0.0, color='#666666', ls=':', lw=0.9, zorder=1)
            if not sub.empty and t_col and y_col and 'condition' in sub.columns:
                for cond in CONDITIONS:
                    c_sub = sub[sub['condition'] == cond].copy()
                    if c_sub.empty:
                        continue
                    c_sub['_t'] = pd.to_numeric(c_sub[t_col], errors='coerce')
                    c_sub['_y'] = pd.to_numeric(c_sub[y_col], errors='coerce')
                    c_sub = c_sub[np.isfinite(c_sub['_t']) & np.isfinite(c_sub['_y'])]
                    if c_sub.empty:
                        continue
                    grp = c_sub.groupby('_t')['_y'].agg(['mean', 'std', 'count']).reset_index().sort_values('_t')
                    t_arr = grp['_t'].to_numpy(float)
                    m_arr = grp['mean'].to_numpy(float)
                    se_arr = np.where(
                        grp['count'].to_numpy(float) > 1,
                        grp['std'].to_numpy(float) / np.sqrt(grp['count'].to_numpy(float)),
                        0.0,
                    )
                    color = CONDITION_COLORS[cond]
                    ax.plot(t_arr, m_arr, color=color, lw=1.6, marker=CONDITION_MARKERS[cond], markersize=3.2, label=cond)
                    ax.fill_between(t_arr, m_arr - se_arr, m_arr + se_arr, color=color, alpha=0.13, lw=0)
            ax.set_ylabel(y_label, fontsize=8.5)
            ax.set_xlim(0.0, 2.5)
            ax.grid(alpha=0.18)

        ax_mdf.set_title(_muscle_label(muscle), fontweight='bold', fontsize=10.0)
        ax_mdf.tick_params(labelbottom=False)
        ax_rms.set_xlabel('時間 (min)', fontsize=8.5)

    handles = [
        Line2D([0], [0], color=CONDITION_COLORS[c], marker=CONDITION_MARKERS[c],
               lw=1.8, markersize=5, label=f'條件 {c}')
        for c in CONDITIONS
    ]
    fig.legend(
        handles=handles,
        loc='upper center',
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.945),
    )
    fig.suptitle(
        'GridShot 150 秒六條主力肌正規化時序軌跡（相對於前 30 秒基線中位數；均值 ± SE；PROVISIONAL）',
        fontsize=12.2,
        fontweight='bold',
        y=0.98,
    )
    return _save_fig(fig, fig_dir, 'fig03_trajectories_150s')


def _extract_speed_epochs(epoch_df: pd.DataFrame, kinematics_df: pd.DataFrame) -> pd.DataFrame:
    edf = _as_df(epoch_df)
    if not edf.empty:
        speed_col = _pick_col(edf, ('speed_pct', 'speed_pct_change'))
        t_col = _pick_col(edf, ('t_mid_min', 't_min', 'time_min', 'center_min'))
        if speed_col and t_col and 'condition' in edf.columns:
            sub = edf.copy()
            if 'variant' in sub.columns:
                prim = sub[sub['variant'].astype(str).isin({'primary_10s_notched', 'kinematics_10s', '10s'})]
                if not prim.empty:
                    sub = prim
            elif 'epoch_sec' in sub.columns:
                prim = sub[np.isclose(pd.to_numeric(sub['epoch_sec'], errors='coerce'), 10.0)]
                if not prim.empty:
                    sub = prim
            if 'muscle' in sub.columns:
                kin_rows = sub[sub['muscle'].astype(str) == '__MOUSE_SPEED__']
                if not kin_rows.empty:
                    sub = kin_rows
                elif 'trial' in sub.columns:
                    sub = sub.drop_duplicates(subset=['trial', t_col])
            sub = sub[['condition', t_col, speed_col]].rename(columns={t_col: 't_min', speed_col: 'speed_pct'})
            sub['t_min'] = pd.to_numeric(sub['t_min'], errors='coerce')
            sub['speed_pct'] = pd.to_numeric(sub['speed_pct'], errors='coerce')
            sub = sub[np.isfinite(sub['t_min']) & np.isfinite(sub['speed_pct'])]
            if not sub.empty:
                return sub

    kdf = _as_df(kinematics_df)
    if not kdf.empty and 'epochs' in kdf.columns and 'condition' in kdf.columns:
        if 'epoch_sec' in kdf.columns:
            prim = kdf[np.isclose(pd.to_numeric(kdf['epoch_sec'], errors='coerce'), 10.0)]
            if not prim.empty:
                kdf = prim
        rows = []
        for _, r in kdf.iterrows():
            ep_list = r['epochs']
            if not isinstance(ep_list, list):
                continue
            for ep in ep_list:
                if not isinstance(ep, dict):
                    continue
                t_val = ep.get('t_mid_min', ep.get('t_min', ep.get('time_min')))
                s_val = ep.get('speed_pct')
                if t_val is not None and s_val is not None:
                    rows.append(dict(condition=r['condition'], t_min=float(t_val), speed_pct=float(s_val)))
        if rows:
            out = pd.DataFrame(rows)
            return out[np.isfinite(out['t_min']) & np.isfinite(out['speed_pct'])]
    return pd.DataFrame(columns=['condition', 't_min', 'speed_pct'])


def _plot_fig04_mouse_speed_150s(
    fig_dir: Path,
    epoch_df: pd.DataFrame,
    kinematics_df: pd.DataFrame,
    speed_contrasts_df: pd.DataFrame,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(12.8, 5.2), layout='constrained')
    ax_traj, ax_forest = fig.subplots(1, 2)

    # Left: speed_pct(t) trajectory
    sp_ep = _extract_speed_epochs(epoch_df, kinematics_df)
    ax_traj.axhline(0.0, color='#666666', ls=':', lw=1.0)
    if not sp_ep.empty:
        for cond in CONDITIONS:
            c_sub = sp_ep[sp_ep['condition'] == cond]
            if c_sub.empty:
                continue
            grp = c_sub.groupby('t_min')['speed_pct'].agg(['mean', 'std', 'count']).reset_index().sort_values('t_min')
            t_arr = grp['t_min'].to_numpy(float)
            m_arr = grp['mean'].to_numpy(float)
            se_arr = np.where(
                grp['count'].to_numpy(float) > 1,
                grp['std'].to_numpy(float) / np.sqrt(grp['count'].to_numpy(float)),
                0.0,
            )
            color = CONDITION_COLORS[cond]
            ax_traj.plot(t_arr, m_arr, color=color, lw=1.8, marker=CONDITION_MARKERS[cond], markersize=4.2, label=f'條件 {cond}')
            ax_traj.fill_between(t_arr, m_arr - se_arr, m_arr + se_arr, color=color, alpha=0.14, lw=0)
        ax_traj.legend(frameon=False, loc='best')
    else:
        ax_traj.text(0.5, 0.5, '無可用 10 s 速度時序窗', transform=ax_traj.transAxes,
                     ha='center', va='center', color='#666666')
    ax_traj.set_xlim(0.0, 2.5)
    ax_traj.set_xlabel('時間 (min)')
    ax_traj.set_ylabel('滑鼠移動速率變化 speed_pct (%)')
    ax_traj.set_title('150 秒滑鼠水平移動速率軌跡（均值 ± SE）', fontweight='bold')
    ax_traj.grid(alpha=0.2)

    # Right: Δslope_speed by system
    contrasts = list(CONTRASTS)
    offsets = np.linspace(-0.22, 0.22, len(SYSTEM_ORDER))
    xs_all = [0.0]
    mean_keys = ('mean_diff', 'mean', 'diff_mean', 'estimate')
    lo_keys = ('ci_low', 'ci_lo', 'ci95_low')
    hi_keys = ('ci_high', 'ci_hi', 'ci95_high')
    n_keys = ('n', 'n_pairs')

    annots: list[tuple[float, str]] = []
    for c_idx, contrast in enumerate(contrasts):
        for s_idx, system in enumerate(SYSTEM_ORDER):
            row = _extract_stat_row(speed_contrasts_df, None, contrast, system=system)
            y_pos = c_idx + offsets[s_idx]
            mean_v = _get_val(row, mean_keys)
            lo_v = _get_val(row, lo_keys)
            hi_v = _get_val(row, hi_keys)
            n_val = _get_int(row, n_keys)
            color = SYSTEM_COLORS[system]
            marker = SYSTEM_MARKERS[system]

            if np.isfinite(mean_v):
                xs_all.append(mean_v)
                if np.isfinite(lo_v) and np.isfinite(hi_v) and n_val >= 3:
                    xs_all.extend([lo_v, hi_v])
                    ax_forest.errorbar(
                        mean_v,
                        y_pos,
                        xerr=[[max(0.0, mean_v - lo_v)], [max(0.0, hi_v - mean_v)]],
                        fmt=marker,
                        color=color,
                        markersize=5.8,
                        capsize=3.0,
                        lw=1.4,
                        zorder=4,
                    )
                else:
                    ax_forest.plot(mean_v, y_pos, marker, color=color, markersize=5.5, zorder=4)
                annots.append((y_pos, f'{system} n={n_val}'))
            else:
                annots.append((y_pos, f'{system} NA'))

    span = max(2.0, float(np.max(np.abs(xs_all))) * 1.25)
    ax_forest.set_xlim(-span, span * 1.42)
    ax_forest.axvline(0.0, color='#222222', ls='--', lw=1.0)
    for y_pos, txt in annots:
        ax_forest.text(span * 1.38, y_pos, txt, ha='right', va='center', fontsize=8.0, color='#333333')
    for c_idx in range(len(contrasts) - 1):
        ax_forest.axhline(c_idx + 0.5, color='#dddddd', lw=0.7)
    ax_forest.set_yticks(range(len(contrasts)), [_contrast_plot_label(c) for c in contrasts])
    ax_forest.invert_yaxis()
    ax_forest.set_xlabel('Δslope_speed (B - C, %/min)')
    ax_forest.set_title('跨系統 Δslope_speed（運動學協變量檢核）', fontweight='bold')
    ax_forest.grid(axis='x', alpha=0.2)

    sys_handles = [
        Line2D([0], [0], marker=SYSTEM_MARKERS[s], color=SYSTEM_COLORS[s], lw=1.4, markersize=6, label=s)
        for s in SYSTEM_ORDER
    ]
    ax_forest.legend(handles=sys_handles, frameon=False, loc='lower left', fontsize=8.5)

    fig.suptitle(
        'GridShot 150 秒動態運動學協變量：滑鼠移動速率軌跡與 B - C 速度斜率差（PROVISIONAL）',
        fontsize=12.0,
        fontweight='bold',
    )
    return _save_fig(fig, fig_dir, 'fig04_mouse_speed_150s')


def _plot_fig05_system_sensitivity(
    fig_dir: Path,
    f1_df: pd.DataFrame,
    f2_df: pd.DataFrame,
    sens_df: pd.DataFrame | None = None,
) -> tuple[Path, Path]:
    contrasts = list(CONTRASTS)
    muscles = list(PRIMARY_MUSCLES)
    offsets = np.linspace(-0.24, 0.24, len(SYSTEM_ORDER))

    fig = Figure(figsize=(13.8, 10.2), layout='constrained')
    axes = fig.subplots(len(contrasts), 2, sharey=True)
    if len(contrasts) == 1:
        axes = np.asarray([axes])

    mean_keys = ('mean_diff', 'mean', 'diff_mean', 'estimate')
    lo_keys = ('ci_low', 'ci_lo', 'ci95_low')
    hi_keys = ('ci_high', 'ci_hi', 'ci95_high')
    n_keys = ('n', 'n_pairs')

    for col_idx, (df, metric_tag, col_title, xlabel) in enumerate((
        (f1_df, 'MDF', 'F1：Δslope_MDF (B - C, %/min)', 'Δslope_MDF (%/min；>0 利於 B)'),
        (f2_df, 'RMS', 'F2：Δslope_RMS (B - C, %/min)', 'Δslope_RMS (%/min；<0 利於 B)'),
    )):
        for row_idx, contrast in enumerate(contrasts):
            ax = axes[row_idx, col_idx]
            xs_all = [0.0]
            for m_idx, muscle in enumerate(muscles):
                for s_idx, system in enumerate(SYSTEM_ORDER):
                    row = _extract_stat_row(
                        df, muscle, contrast, system=system,
                        sens_df=sens_df, metric_tag=metric_tag,
                    )
                    y_pos = m_idx + offsets[s_idx]
                    mean_v = _get_val(row, mean_keys)
                    lo_v = _get_val(row, lo_keys)
                    hi_v = _get_val(row, hi_keys)
                    n_val = _get_int(row, n_keys)
                    color = SYSTEM_COLORS[system]
                    marker = SYSTEM_MARKERS[system]
                    if np.isfinite(mean_v):
                        xs_all.append(mean_v)
                        if np.isfinite(lo_v) and np.isfinite(hi_v) and n_val >= 3:
                            xs_all.extend([lo_v, hi_v])
                            ax.errorbar(
                                mean_v,
                                y_pos,
                                xerr=[[max(0.0, mean_v - lo_v)], [max(0.0, hi_v - mean_v)]],
                                fmt=marker,
                                color=color,
                                markersize=4.8,
                                capsize=2.4,
                                lw=1.2,
                                zorder=4,
                            )
                        else:
                            ax.plot(mean_v, y_pos, marker, color=color, markersize=4.8, zorder=4)

            span = max(2.0, float(np.max(np.abs(xs_all))) * 1.18)
            ax.set_xlim(-span, span)
            ax.axvline(0.0, color='#222222', ls='--', lw=0.95)
            for m_idx in range(len(muscles) - 1):
                ax.axhline(m_idx + 0.5, color='#e0e0e0', lw=0.65)
            ax.set_yticks(range(len(muscles)), [_muscle_label(m) for m in muscles])
            if col_idx == 0 and row_idx == 0:
                ax.invert_yaxis()
            ax.set_title(f'{col_title}｜{_contrast_plot_label(contrast)}', fontweight='bold', fontsize=9.8)
            if row_idx == len(contrasts) - 1:
                ax.set_xlabel(xlabel)
            ax.grid(axis='x', alpha=0.2)

    handles = [
        Line2D([0], [0], marker=SYSTEM_MARKERS[s], color=SYSTEM_COLORS[s], lw=1.4, markersize=6,
               label={'All': 'All (全體)', 'Vicon': 'Vicon 分層', 'Cortex': 'Cortex 分層'}[s])
        for s in SYSTEM_ORDER
    ]
    fig.legend(
        handles=handles,
        loc='upper center',
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.suptitle(
        '跨系統分層敏感度對照（All vs Vicon vs Cortex；方向一致性檢核；PROVISIONAL）',
        fontsize=12.4,
        fontweight='bold',
        y=1.055,
    )
    return _save_fig(fig, fig_dir, 'fig05_system_sensitivity')


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 80) -> str:
    if df is None or df.empty:
        return '_（無可用資料列）_'
    sub = df.head(max_rows).copy()
    cols = [str(c) for c in sub.columns]
    header = '| ' + ' | '.join(cols) + ' |'
    sep = '| ' + ' | '.join(['---'] * len(cols)) + ' |'
    lines = [header, sep]
    for _, row in sub.iterrows():
        cells = []
        for col in sub.columns:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                cells.append('—' if not np.isfinite(val) else f'{val:.4g}')
            elif pd.isna(val):
                cells.append('—')
            else:
                cells.append(str(val).replace('|', '/').replace('\n', ' '))
        lines.append('| ' + ' | '.join(cells) + ' |')
    if len(df) > max_rows:
        lines.append(f'\n_（僅顯示前 {max_rows} 列，完整資料請見對應 CSV 檔案）_')
    return '\n'.join(lines)


def _df_to_html(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return '<p class="muted">（無可用資料列）</p>'
    return (
        '<div class="scroll">'
        + df.to_html(
            index=False,
            border=0,
            escape=True,
            na_rep='—',
            float_format=lambda x: f'{x:.4g}',
        )
        + '</div>'
    )


def _format_primary_table(df: pd.DataFrame, system: str = 'All') -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    sys_col = _pick_col(df, ('system_scope', 'system'))
    sub = df[df[sys_col] == system].copy() if sys_col else df.copy()
    if sub.empty:
        return pd.DataFrame()
    preferred = [
        'muscle', 'contrast', 'system_scope', 'system', 'n', 'mean_diff', 'ci_low', 'ci_high',
        'median_diff', 'q1_diff', 'q3_diff', 'q1', 'q3', 'paired_dz', 'dz',
        'p', 'p_perm', 'p_bonferroni', 'p_bonf',
        'n_favorable', 'favorable_n', 'favorable_fraction',
        'loo_min', 'loo_max', 'loo_sign_flip', 'loo_flips_sign',
    ]
    keep = [c for c in preferred if c in sub.columns]
    if not keep:
        keep = list(sub.columns)
    return sub[keep].reset_index(drop=True)


def _coverage_summary(channel_df: pd.DataFrame, kinematics_df: pd.DataFrame) -> pd.DataFrame:
    cdf = _as_df(channel_df)
    kdf = _as_df(kinematics_df)
    if 'variant' in cdf.columns:
        prim = cdf[cdf['variant'] == 'primary_10s_notched']
        if not prim.empty:
            cdf = prim
    if 'epoch_sec' in kdf.columns:
        prim_k = kdf[np.isclose(pd.to_numeric(kdf['epoch_sec'], errors='coerce'), 10.0)]
        if not prim_k.empty:
            kdf = prim_k

    rows = []
    for sys_label in SYSTEM_ORDER:
        c_sub = cdf if sys_label == 'All' else (cdf[cdf['system'] == sys_label] if 'system' in cdf.columns else pd.DataFrame())
        k_sub = kdf if sys_label == 'All' else (kdf[kdf['system'] == sys_label] if 'system' in kdf.columns else pd.DataFrame())
        n_subj = int(c_sub['subject'].nunique()) if (not c_sub.empty and 'subject' in c_sub.columns) else 0
        n_ch = len(c_sub)
        if not c_sub.empty and 'status' in c_sub.columns:
            valid_mask = c_sub['status'].astype(str).str.upper().isin({'VALID', 'OK', 'VALID_JASA', 'VALID_EXPLORATORY'})
            n_valid = int(valid_mask.sum())
        else:
            n_valid = n_ch
        n_low_snr = int(c_sub['low_snr_flag'].eq(True).sum()) if (not c_sub.empty and 'low_snr_flag' in c_sub.columns) else 0
        n_kin_total = len(k_sub)
        if not k_sub.empty and 'status' in k_sub.columns:
            n_kin_valid = int(k_sub['status'].astype(str).str.upper().isin({'VALID', 'OK', 'VALID_KINEMATICS'}).sum())
        else:
            n_kin_valid = n_kin_total
        rows.append({
            '系統分層': sys_label,
            '受試者數': n_subj,
            '總通道試次數': n_ch,
            '有效通道數': n_valid,
            '拒絕通道數': n_ch - n_valid,
            '低訊噪旗標 (LOW_SNR)': n_low_snr,
            '有效速度協變量試次': f'{n_kin_valid}/{n_kin_total}',
        })
    return pd.DataFrame(rows)


def _system_strat_table(
    f1_df: pd.DataFrame,
    f2_df: pd.DataFrame,
    sens_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    mean_keys = ('mean_diff', 'mean', 'diff_mean', 'estimate')
    n_keys = ('n', 'n_pairs')
    for metric_name, metric_tag, df in (
        ('F1 Δslope_MDF', 'MDF', f1_df),
        ('F2 Δslope_RMS', 'RMS', f2_df),
    ):
        for muscle in PRIMARY_MUSCLES:
            for contrast in CONTRASTS:
                r_all = _extract_stat_row(df, muscle, contrast, 'All', sens_df=sens_df, metric_tag=metric_tag)
                r_vic = _extract_stat_row(df, muscle, contrast, 'Vicon', sens_df=sens_df, metric_tag=metric_tag)
                r_cor = _extract_stat_row(df, muscle, contrast, 'Cortex', sens_df=sens_df, metric_tag=metric_tag)
                m_all = _get_val(r_all, mean_keys)
                m_vic = _get_val(r_vic, mean_keys)
                m_cor = _get_val(r_cor, mean_keys)
                same_dir = (
                    '一致' if (np.isfinite(m_vic) and np.isfinite(m_cor) and m_vic * m_cor > 0)
                    else ('反向' if (np.isfinite(m_vic) and np.isfinite(m_cor) and m_vic * m_cor < 0) else '待定/缺值')
                )
                rows.append({
                    '家族指標': metric_name,
                    '肌群': _muscle_label(muscle),
                    '對比': _contrast_label(contrast),
                    'All 均值 (n)': f'{_fmt_num(m_all, 2, signed=True)} (n={_get_int(r_all, n_keys)})',
                    'Vicon 均值 (n)': f'{_fmt_num(m_vic, 2, signed=True)} (n={_get_int(r_vic, n_keys)})',
                    'Cortex 均值 (n)': f'{_fmt_num(m_cor, 2, signed=True)} (n={_get_int(r_cor, n_keys)})',
                    '跨系統方向': same_dir,
                })
    return pd.DataFrame(rows)


def _loo_summary_table(f1_df: pd.DataFrame, f2_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for family_name, df in (('F1 Δslope_MDF', f1_df), ('F2 Δslope_RMS', f2_df)):
        if df.empty:
            continue
        sys_col = _pick_col(df, ('system_scope', 'system'))
        sub = df[df[sys_col] == 'All'] if sys_col else df
        for _, r in sub.iterrows():
            flip_val = r.get('loo_sign_flip', r.get('loo_flips_sign', r.get('loo_direction_reversed', '—')))
            rows.append({
                '家族': family_name,
                '肌群': _muscle_label(str(r.get('muscle', ''))),
                '對比': _contrast_label(str(r.get('contrast', ''))),
                'n': _get_int(r, ('n', 'n_pairs')),
                '主均值差': _fmt_num(_get_val(r, ('mean_diff', 'mean', 'diff_mean')), 2, signed=True),
                'LOO 最小': _fmt_num(_get_val(r, ('loo_min',)), 2, signed=True),
                'LOO 最大': _fmt_num(_get_val(r, ('loo_max',)), 2, signed=True),
                'LOO 翻向': str(flip_val),
            })
    return pd.DataFrame(rows)


def _render_report_md(
    coverage_df: pd.DataFrame,
    f1_table: pd.DataFrame,
    f2_table: pd.DataFrame,
    quad_df: pd.DataFrame,
    speed_df: pd.DataFrame,
    sys_strat_df: pd.DataFrame,
    loo_df: pd.DataFrame,
    sens_df: pd.DataFrame,
    cortex_summary_df: pd.DataFrame,
    cortex_meta_df: pd.DataFrame,
    sec_prox_df: pd.DataFrame,
    sec_met_df: pd.DataFrame,
    run_meta: dict[str, Any],
) -> str:
    n_f1_sig = int((pd.to_numeric(f1_table.get('p_bonf', f1_table.get('p_bonferroni', pd.Series(dtype=float))), errors='coerce') < 0.05).sum()) if not f1_table.empty else 0
    n_f2_sig = int((pd.to_numeric(f2_table.get('p_bonf', f2_table.get('p_bonferroni', pd.Series(dtype=float))), errors='coerce') < 0.05).sum()) if not f2_table.empty else 0
    n_short_rest = int(cortex_meta_df['short_rest_flag'].eq(True).sum()) if (not cortex_meta_df.empty and 'short_rest_flag' in cortex_meta_df.columns) else 0
    n_extra_retake_subj = int(cortex_meta_df.loc[cortex_meta_df['has_extra_retake_subject'].eq(True), 'subject'].nunique()) if (
        not cortex_meta_df.empty and {'has_extra_retake_subject', 'subject'}.issubset(cortex_meta_df.columns)
    ) else 0
    run_date = str(run_meta.get('analysis_date') or run_meta.get('completed_at') or 'N/A')

    parts = [
        '# GridShot 150 秒 EMG 疲勞斜率（JASA）探索性分析報告',
        '',
        '> **【PROVISIONAL｜事後探索性支線】**  ',
        '> 本報告之方法層狀態維持 **`PROVISIONAL`**（探索性）。所有指標與統計檢定用於辨識值得投入 Phase 2 確認性實驗之肌群與疲勞指標，**不得**逕行宣稱為獨立驗證之臨床或對外行銷實證，亦不取代既有四任務主分析。',
        '',
        f'- 執行標記：`{run_date}`｜主校正家族規模：F1（MDF）= `{PRIMARY_FAMILY_SIZE}`、F2（RMS）= `{PRIMARY_FAMILY_SIZE}`（固定家族，不可估不縮減）',
        f'- 初步計數：F1 `p_bonf < 0.05` 共 **{n_f1_sig}/{PRIMARY_FAMILY_SIZE}** 項；F2 `p_bonf < 0.05` 共 **{n_f2_sig}/{PRIMARY_FAMILY_SIZE}** 項。',
        '',
        '## 1. 樣本覆蓋與資料品質摘要',
        '',
        _df_to_markdown(coverage_df),
        '',
        '## 2. 主分析家族 F1（Δslope_MDF）與 F2（Δslope_RMS）',
        '',
        '- **方向約定（防誤讀）**：',
        '  - `Δslope_MDF = slope_MDF(B) − slope_MDF(C)`：**正值（> 0）**表示條件 B 的中位頻率下降較平緩（相對抗疲勞方向）。',
        '  - `Δslope_RMS = slope_RMS(B) − slope_RMS(C)`：**負值（< 0）**表示條件 B 的振幅隨時間上升較緩（相對省力／抗疲勞方向）。',
        '',
        f'![{FIGURE_SPECS[0][1]}](figures/{FIGURE_SPECS[0][0]}.png)',
        '',
        '### 2.1 主家族 F1：Δslope_MDF（All，Bonferroni × 18）',
        '',
        _df_to_markdown(f1_table),
        '',
        '### 2.2 主家族 F2：Δslope_RMS（All，Bonferroni × 18）',
        '',
        _df_to_markdown(f2_table),
        '',
        '## 3. JASA 四象限分佈與 150 秒正規化軌跡',
        '',
        f'![{FIGURE_SPECS[1][1]}](figures/{FIGURE_SPECS[1][0]}.png)',
        '',
        _df_to_markdown(quad_df),
        '',
        f'![{FIGURE_SPECS[2][1]}](figures/{FIGURE_SPECS[2][0]}.png)',
        '',
        '## 4. 動態任務運動學協變量（滑鼠移動速率斜率）',
        '',
        'GridShot 屬動態非等長目標點擊任務；EMG 斜率若完全可由後段加速／減速節奏解釋，則禁止宣稱生理抗疲勞優勢。',
        '',
        f'![{FIGURE_SPECS[3][1]}](figures/{FIGURE_SPECS[3][0]}.png)',
        '',
        _df_to_markdown(speed_df),
        '',
        '## 5. 跨系統分層敏感度（All vs Vicon vs Cortex）',
        '',
        f'![{FIGURE_SPECS[4][1]}](figures/{FIGURE_SPECS[4][0]}.png)',
        '',
        _df_to_markdown(sys_strat_df),
        '',
        '## 6. 逐人留一（LOO）與固定敏感度分析',
        '',
        '### 6.1 逐人留一穩定性（All）',
        '',
        _df_to_markdown(loo_df),
        '',
        '### 6.2 事前固定敏感度總表（無陷波、5 s 分窗、Theil–Sen、排除低訊噪、速度調整）',
        '',
        _df_to_markdown(sens_df, max_rows=120),
        '',
        '## 7. 施測順序與休息間隔檢核（Cortex RecordingDate vs Vicon ORDER_UNVERIFIED）',
        '',
        '- **Vicon 系統**：數位檔 `mtime` 為事後匯出時間，不可作為施測順序；本階段標記為 **`ORDER_UNVERIFIED`**。',
        f'- **Cortex 系統**：自原生 `.hpf` XML header 讀取 `RecordingDate` 並盤點同資料夾所有 `*GridShot*` 錄影；偵測到短休息（`< 60 s`）試次數 = **{n_short_rest}**，具額外重錄受試者數 = **{n_extra_retake_subj}**。',
        '',
        _df_to_markdown(cortex_summary_df),
        '',
        '## 8. 次要附錄（近端肌群與輔助疲勞指標）',
        '',
        '以下指標不併入主推論家族，僅作探索性描述：',
        '',
        '### 8.1 近端附錄肌群（Biceps Brachii、Triceps Brachii）',
        '',
        _df_to_markdown(sec_prox_df),
        '',
        '### 8.2 次要疲勞指標（Δslope_MNF、ΔJASA_fatigue_index）',
        '',
        _df_to_markdown(sec_met_df),
        '',
        '## 9. 判讀紅線與對外行銷實證界線',
        '',
        '1. **事後探索定位（`PROVISIONAL`）**：本支線為既有資料集之事後探索性分析，不具確認性臨床或對外行銷實證效力。',
        '2. **Vicon 順序未補齊**：Vicon 組缺少經研究者簽核之實驗施測順序表（`ORDER_UNVERIFIED`），無法排除條件順序或累積疲勞混淆。',
        '3. **Cortex 同步暫定**：Cortex 觸發延遲與時鐘漂移未有硬體紀錄，時間對齊維持 `provisional`，不宣稱毫秒級跨模態同步驗證。',
        '4. **單試次設計與缺口成因**：GridShot 每條件僅單一 150 秒試次，且 `.hpf` 內部零值成因未由官方工具重匯驗證。',
        '5. **動態速率混淆護欄**：任何條件差異均須對照 `Δslope_speed` 與速度調整後截距；若可由操作速率變化解釋，嚴禁宣稱生理抗疲勞優勢。',
        '6. **Phase 2 建議**：本報告結果僅用於篩選 Phase 2 確認性實驗（含平衡隨機化順序、硬體同步驗證、充足休息間隔與預先註冊樣本數）之候選肌群與指標。',
        '',
    ]
    return '\n'.join(parts)


def _render_report_html(
    coverage_df: pd.DataFrame,
    f1_table: pd.DataFrame,
    f2_table: pd.DataFrame,
    quad_df: pd.DataFrame,
    speed_df: pd.DataFrame,
    sys_strat_df: pd.DataFrame,
    loo_df: pd.DataFrame,
    sens_df: pd.DataFrame,
    cortex_summary_df: pd.DataFrame,
    cortex_meta_df: pd.DataFrame,
    sec_prox_df: pd.DataFrame,
    sec_met_df: pd.DataFrame,
    run_meta: dict[str, Any],
) -> str:
    def fig_html(idx: int) -> str:
        stem, caption = FIGURE_SPECS[idx]
        safe = html.escape(stem)
        cap = html.escape(caption)
        return (
            f'<figure>'
            f'<a href="figures/{safe}.svg">'
            f'<img loading="lazy" src="figures/{safe}.png" alt="{cap}">'
            f'</a>'
            f'<figcaption>{cap}（點擊圖片可開啟向量 SVG）</figcaption>'
            f'</figure>'
        )

    n_f1_sig = int((pd.to_numeric(f1_table.get('p_bonf', f1_table.get('p_bonferroni', pd.Series(dtype=float))), errors='coerce') < 0.05).sum()) if not f1_table.empty else 0
    n_f2_sig = int((pd.to_numeric(f2_table.get('p_bonf', f2_table.get('p_bonferroni', pd.Series(dtype=float))), errors='coerce') < 0.05).sum()) if not f2_table.empty else 0
    n_short_rest = int(cortex_meta_df['short_rest_flag'].eq(True).sum()) if (not cortex_meta_df.empty and 'short_rest_flag' in cortex_meta_df.columns) else 0
    n_extra_retake_subj = int(cortex_meta_df.loc[cortex_meta_df['has_extra_retake_subject'].eq(True), 'subject'].nunique()) if (
        not cortex_meta_df.empty and {'has_extra_retake_subject', 'subject'}.issubset(cortex_meta_df.columns)
    ) else 0
    run_date = html.escape(str(run_meta.get('analysis_date') or run_meta.get('completed_at') or 'N/A'))

    css = (
        'body{font-family:"Microsoft JhengHei","Noto Sans CJK TC",sans-serif;'
        'max-width:1360px;margin:32px auto;padding:0 24px;color:#19232d;line-height:1.75}'
        'h1{font-size:28px;margin-bottom:6px}'
        'h2{border-bottom:2px solid #d5e0e8;padding-top:24px;margin-top:28px}'
        'h3{color:#2c3e50;margin-top:18px}'
        '.notice{border-left:6px solid #c47b18;background:#fff7e6;padding:16px 22px;margin:18px 0}'
        '.boundary{border-left:6px solid #b91c1c;background:#fef2f2;padding:16px 22px;margin:18px 0}'
        '.scroll{overflow-x:auto;margin:14px 0}'
        'table{border-collapse:collapse;font-size:13px;width:100%}'
        'th,td{border-bottom:1px solid #d5e0e8;padding:8px 10px;text-align:left;white-space:nowrap}'
        'th{background:#edf3f7;font-weight:600}'
        'img{max-width:100%;height:auto;border:1px solid #e5e7eb}'
        'figure{margin:24px 0}'
        'figcaption{font-size:13px;color:#435362;margin-top:6px}'
        'details{margin:14px 0}summary{cursor:pointer;font-weight:bold;padding:8px 12px;background:#edf3f7}'
        '.muted{color:#6b7280;font-style:italic}'
        'nav{background:#edf3f7;padding:12px 16px;margin:16px 0}nav a{margin-right:14px;color:#0065a3;text-decoration:none}'
    )

    body = [
        '<h1>GridShot 150 秒 EMG 疲勞斜率（JASA）探索性分析報告</h1>',
        f'<p>繁體中文報告｜執行標記：{run_date}｜主校正家族規模：F1 = {PRIMARY_FAMILY_SIZE}、F2 = {PRIMARY_FAMILY_SIZE}</p>',
        '<div class="notice"><strong>方法層狀態：PROVISIONAL（事後探索性支線）</strong>'
        '<p>本分析依事前固定規格評估 150 秒 GridShot 任務之肌電疲勞斜率（JASA：RMS 與 MDF）。'
        '工程與統計驗收通過不代表確認性臨床或對外行銷實證核可，亦不取代既有四任務主分析。'
        f'本階段 F1（Δslope_MDF）Bonferroni 校正後 p &lt; 0.05 共 {n_f1_sig}/{PRIMARY_FAMILY_SIZE} 項；'
        f'F2（Δslope_RMS）Bonferroni 校正後 p &lt; 0.05 共 {n_f2_sig}/{PRIMARY_FAMILY_SIZE} 項。</p></div>',
        '<nav>'
        '<a href="#coverage">1. 樣本覆蓋</a>'
        '<a href="#primary">2. 主家族 F1/F2</a>'
        '<a href="#jasa">3. JASA 象限與軌跡</a>'
        '<a href="#kinematics">4. 滑鼠速度協變量</a>'
        '<a href="#system">5. 跨系統分層</a>'
        '<a href="#sensitivity">6. LOO 與敏感度</a>'
        '<a href="#order">7. 順序與休息</a>'
        '<a href="#secondary">8. 次要附錄</a>'
        '<a href="#boundaries">9. 判讀紅線</a>'
        '</nav>',
        '<section id="coverage"><h2>1. 樣本覆蓋與資料品質摘要</h2>',
        _df_to_html(coverage_df),
        '</section>',
        '<section id="primary"><h2>2. 主分析家族 F1（Δslope_MDF）與 F2（Δslope_RMS）</h2>',
        '<p><strong>方向約定：</strong>Δslope_MDF = slope_MDF(B) − slope_MDF(C)，正值（&gt; 0）代表 B 頻譜下降較平緩（較抗疲勞方向）；'
        'Δslope_RMS = slope_RMS(B) − slope_RMS(C)，負值（&lt; 0）代表 B 振幅上升較緩（較省力方向）。</p>',
        fig_html(0),
        '<h3>2.1 主家族 F1：Δslope_MDF（All，Bonferroni × 18）</h3>',
        _df_to_html(f1_table),
        '<h3>2.2 主家族 F2：Δslope_RMS（All，Bonferroni × 18）</h3>',
        _df_to_html(f2_table),
        '</section>',
        '<section id="jasa"><h2>3. JASA 四象限分佈與 150 秒正規化軌跡</h2>',
        fig_html(1),
        _df_to_html(quad_df),
        fig_html(2),
        '</section>',
        '<section id="kinematics"><h2>4. 動態任務運動學協變量（滑鼠移動速率斜率）</h2>',
        '<p>GridShot 為動態非等長點擊任務；任何 EMG 斜率差異皆須對照同群受試者之 Δslope_speed（B − C）。</p>',
        fig_html(3),
        _df_to_html(speed_df),
        '</section>',
        '<section id="system"><h2>5. 跨系統分層敏感度（All vs Vicon vs Cortex）</h2>',
        fig_html(4),
        _df_to_html(sys_strat_df),
        '</section>',
        '<section id="sensitivity"><h2>6. 逐人留一（LOO）與固定敏感度分析</h2>',
        '<h3>6.1 逐人留一穩定性（All）</h3>',
        _df_to_html(loo_df),
        '<details><summary>6.2 完整事前固定敏感度總表（無陷波、5 s 分窗、Theil–Sen、排除低訊噪、速度調整）</summary>',
        _df_to_html(sens_df),
        '</details></section>',
        '<section id="order"><h2>7. 施測順序與休息間隔檢核</h2>',
        '<p><strong>Vicon 系統：</strong>數位檔匯出時間不可作為施測順序，標記為 <code>ORDER_UNVERIFIED</code>。</p>',
        f'<p><strong>Cortex 系統：</strong>依原生 <code>.hpf</code> header <code>RecordingDate</code> 與同資料夾所有 GridShot 檔案盤點，'
        f'短休息（&lt; 60 s）試次數 = {n_short_rest}，具額外重錄受試者數 = {n_extra_retake_subj}。</p>',
        _df_to_html(cortex_summary_df),
        '</section>',
        '<section id="secondary"><h2>8. 次要附錄（近端肌群與輔助疲勞指標）</h2>',
        '<p>不併入主推論家族，僅作描述性參考。</p>',
        '<h3>8.1 近端附錄肌群（Biceps Brachii、Triceps Brachii）</h3>',
        _df_to_html(sec_prox_df),
        '<h3>8.2 次要疲勞指標（Δslope_MNF、ΔJASA_fatigue_index）</h3>',
        _df_to_html(sec_met_df),
        '</section>',
        '<section id="boundaries"><h2>9. 判讀紅線與對外行銷實證界線</h2>',
        '<div class="boundary"><ul>'
        '<li><strong>事後探索定位（PROVISIONAL）：</strong>本支線不構成獨立驗證之臨床或對外行銷實證。</li>'
        '<li><strong>Vicon 施測順序未補齊：</strong>標記為 <code>ORDER_UNVERIFIED</code>，無法排除順序／累積疲勞效應。</li>'
        '<li><strong>Cortex 時間同步暫定：</strong>未有觸發延遲與時鐘漂移硬體紀錄，不宣稱毫秒級同步驗證。</li>'
        '<li><strong>單試次設計與缺口成因：</strong>每條件單一 150 秒試次，且 HPF 內部零值未由官方工具重匯確認。</li>'
        '<li><strong>動態速率混淆護欄：</strong>若 EMG 差異可由滑鼠移動速率變化解釋，嚴禁宣稱生理抗疲勞優勢。</li>'
        '<li><strong>Phase 2 門檻：</strong>僅可作為下一階段預先註冊、平衡隨機化確認性實驗之設計參考。</li>'
        '</ul></div></section>',
    ]
    return (
        '<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>GridShot 150s JASA 疲勞斜率探索性分析報告（PROVISIONAL）</title>'
        f'<style>{css}</style></head><body>'
        + ''.join(body)
        + '</body></html>'
    )


def generate_report_and_figures(
    out_dir: str | Path,
    channel_df: pd.DataFrame,
    epoch_df: pd.DataFrame,
    kinematics_df: pd.DataFrame,
    stats_bundle: dict[str, Any],
    cortex_meta_df: pd.DataFrame | None = None,
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate all 5 PNG+SVG figures and Traditional Chinese REPORT.md / REPORT.html."""
    _configure_matplotlib()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_dir = out_path / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    f1_df = _as_df(stats_bundle.get('primary_f1_mdf'))
    f2_df = _as_df(stats_bundle.get('primary_f2_rms'))
    sec_prox_df = _as_df(stats_bundle.get('secondary_proximal'))
    sec_met_df = _as_df(stats_bundle.get('secondary_metrics'))
    quad_df = _as_df(stats_bundle.get('jasa_quadrant_counts'))
    speed_df = _as_df(stats_bundle.get('speed_contrasts'))
    sens_df = _as_df(stats_bundle.get('sensitivities'))
    cortex_summary_df = _as_df(stats_bundle.get('cortex_order_summary'))
    c_meta_df = _as_df(cortex_meta_df)
    meta = dict(run_meta or {})

    generated_figs: list[Path] = []
    generated_figs.extend(_plot_fig01_f1_f2_forest(fig_dir, f1_df, f2_df))
    generated_figs.extend(_plot_fig02_jasa_quadrants(fig_dir, channel_df))
    generated_figs.extend(_plot_fig03_trajectories_150s(fig_dir, epoch_df))
    generated_figs.extend(_plot_fig04_mouse_speed_150s(fig_dir, epoch_df, kinematics_df, speed_df))
    generated_figs.extend(_plot_fig05_system_sensitivity(fig_dir, f1_df, f2_df, sens_df=sens_df))

    coverage_df = _coverage_summary(channel_df, kinematics_df)
    f1_table = _format_primary_table(f1_df, system='All')
    f2_table = _format_primary_table(f2_df, system='All')
    sys_strat_df = _system_strat_table(f1_df, f2_df, sens_df=sens_df)
    loo_df = _loo_summary_table(f1_df, f2_df)

    report_md = out_path / 'REPORT.md'
    report_html = out_path / 'REPORT.html'

    md_text = _render_report_md(
        coverage_df=coverage_df,
        f1_table=f1_table,
        f2_table=f2_table,
        quad_df=quad_df,
        speed_df=speed_df,
        sys_strat_df=sys_strat_df,
        loo_df=loo_df,
        sens_df=sens_df,
        cortex_summary_df=cortex_summary_df,
        cortex_meta_df=c_meta_df,
        sec_prox_df=sec_prox_df,
        sec_met_df=sec_met_df,
        run_meta=meta,
    )
    html_text = _render_report_html(
        coverage_df=coverage_df,
        f1_table=f1_table,
        f2_table=f2_table,
        quad_df=quad_df,
        speed_df=speed_df,
        sys_strat_df=sys_strat_df,
        loo_df=loo_df,
        sens_df=sens_df,
        cortex_summary_df=cortex_summary_df,
        cortex_meta_df=c_meta_df,
        sec_prox_df=sec_prox_df,
        sec_met_df=sec_met_df,
        run_meta=meta,
    )

    report_md.write_text(md_text, encoding='utf-8')
    report_html.write_text(html_text, encoding='utf-8')

    all_paths = [*generated_figs, report_md, report_html]
    for p in all_paths:
        if not p.is_file() or p.stat().st_size <= 0:
            raise ValueError(f'EMPTY_OR_MISSING_REPORT_ARTIFACT: {p.name}')

    return {
        'figures': [p.relative_to(out_path).as_posix() for p in generated_figs],
        'report_md': str(report_md),
        'report_html': str(report_html),
    }
