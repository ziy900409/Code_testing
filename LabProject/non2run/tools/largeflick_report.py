"""LargeFlick 20 s biomechanics publication-grade figures and Traditional Chinese reports.

Generates 6 paired figures (`.png` @ 220 dpi + `.svg`) and Traditional Chinese
`REPORT.md` / `REPORT.html` per `verification/largeflick_biomechanics/SPEC.md`:
1. `fig01_performance_and_kinematics_contrasts`
2. `fig02_f1_rms_and_f2_burst_forest`
3. `fig03_f3_wrist_balance_and_speed_efficiency`
4. `fig04_f4_within_subject_fe_partial`
5. `fig05_joint_concordance_and_vicon_phases`
6. `fig06_snr_loo_and_order_diagnostics`

Enforces zero Matplotlib warnings, >1024-byte artifact checks, and full local relative
link verification inside `out_dir`. Contains zero real participant IDs or study paths.
"""
from __future__ import annotations

import html
from html.parser import HTMLParser
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

os.environ.setdefault(
    'MPLCONFIGDIR',
    str(Path(tempfile.gettempdir()) / 'largeflick-biomech-mpl'),
)

import matplotlib

matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from largeflick_stats import (  # noqa: E402
    ALL_MUSCLES,
    CONDITIONS,
    CONTRASTS,
    FAMILY_SIZES,
    PRIMARY_MUSCLES,
    SECONDARY_MUSCLES,
    SYSTEM_SCOPES,
)

CANDIDATE_FONTS: tuple[str, ...] = (
    'Microsoft JhengHei',
    'Microsoft YaHei',
    'SimHei',
    'Arial Unicode MS',
    'DejaVu Sans',
)

CONTRAST_COLORS: dict[str, str] = {
    'B-I': '#0072B2',
    'B-DA': '#D55E00',
    'B-HS': '#009E73',
}

CONDITION_COLORS: dict[str, str] = {
    'B': '#1f2937',
    'I': '#0072B2',
    'DA': '#D55E00',
    'HS': '#009E73',
}

SYSTEM_COLORS: dict[str, str] = {
    'All': '#111827',
    'Vicon': '#0072B2',
    'Cortex': '#D55E00',
}

SYSTEM_MARKERS: dict[str, str] = {
    'All': 'o',
    'Vicon': 's',
    'Cortex': '^',
}

MUSCLE_SHORT: dict[str, str] = {
    'Extensor Carpi Radialis': 'ECR',
    'Extensor Carpi Ulnaris': 'ECU',
    'Flexor Carpi Radialis': 'FCR',
    '1st Dorsal Interosseous': '1st DI',
    'Abductor Digiti Quinti': 'ADQ',
    'Extensor Indicis': 'EI',
    'Biceps Brachii': 'BIC',
    'Triceps Brachii': 'TRI',
}

MUSCLE_ZH: dict[str, str] = {
    'Extensor Carpi Radialis': '橈側伸腕肌',
    'Extensor Carpi Ulnaris': '尺側伸腕肌',
    'Flexor Carpi Radialis': '橈側屈腕肌',
    '1st Dorsal Interosseous': '第一背側骨間肌',
    'Abductor Digiti Quinti': '小指外展肌',
    'Extensor Indicis': '示指伸肌',
    'Biceps Brachii': '肱二頭肌',
    'Triceps Brachii': '肱三頭肌',
}

BALANCE_LABELS: dict[str, str] = {
    'ext_flex_balance': '伸/屈腕平衡 0.5*(log2 ECR+log2 ECU)-log2 FCR',
    'rad_uln_balance': '橈/尺偏平衡 log2(ECR/ECU)',
}

FIGURE_SPECS: tuple[tuple[str, str], ...] = (
    (
        'fig01_performance_and_kinematics_contrasts',
        '圖 1：任務表現參考（Score / 命中率 / 擊殺數）與動態滑鼠運動學主家族 K1（B - C 配對差、Vicon/Cortex 個體點與 95% CI）',
    ),
    (
        'fig02_f1_rms_and_f2_burst_forest',
        '圖 2：遠端 6 主力肌主家族 F1（全窗 Δlog2_RMS, m=18）與 F2（50 ms 爆發峰值 Δlog2_P95env, m=18）配對森林圖（含 95% CI 與同時 Bonferroni CI）',
    ),
    (
        'fig03_f3_wrist_balance_and_speed_efficiency',
        '圖 3：主家族 F3 跨通道增益抵消腕部穩定平衡比（m=6）與單位速度神經肌肉代價 vs 速度協變量回歸校正截距（Δspeed = 0）',
    ),
    (
        'fig04_f4_within_subject_fe_partial',
        '圖 4：試次層級人內重複量測模型 F4a（Score, m=6）與 F4b（accuracy, m=6）部分迴歸圖（控制個人固定效應、條件與動態甩槍速度）',
    ),
    (
        'fig05_joint_concordance_and_vicon_phases',
        '圖 5：受試者層級 Δaccuracy(B-HS) 對 Δlog2_RMS / Δmean_speed 聯合吻合四象限（描述性非因果）與 Vicon 同源 C3D 彈道甩槍期 vs 急停微調期相位比較',
    ),
    (
        'fig06_snr_loo_and_order_diagnostics',
        '圖 6：8 肌群 LOW_SNR_FLAG 遠近端分層診斷、B-HS 逐人留一（LOO）穩定度區間與 Cortex .hpf 物理時間戳洗滌休息檢核',
    ),
)


def _configure_matplotlib() -> list[str]:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    active_fonts = [f for f in CANDIDATE_FONTS if f in installed]
    if 'DejaVu Sans' not in active_fonts:
        active_fonts.append('DejaVu Sans')

    plt.rcParams.update(
        {
            'font.family': 'sans-serif',
            'font.sans-serif': active_fonts,
            'axes.unicode_minus': False,
            'svg.fonttype': 'none',
            'font.size': 9.2,
            'axes.titlesize': 10.2,
            'axes.labelsize': 9.0,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'figure.facecolor': 'white',
            'axes.facecolor': 'white',
        }
    )
    return active_fonts


def _save_figure_pair(fig: Figure, fig_dir: Path, stem: str) -> tuple[Path, Path]:
    png_path = fig_dir / f'{stem}.png'
    svg_path = fig_dir / f'{stem}.svg'
    fig.savefig(png_path, dpi=220, bbox_inches='tight', facecolor='white')
    fig.savefig(svg_path, bbox_inches='tight', facecolor='white')
    fig.clear()
    return png_path, svg_path


def _as_df(obj: Any) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj.copy()
    if isinstance(obj, list):
        return pd.DataFrame(obj)
    return pd.DataFrame()


def _muscle_label(muscle: str) -> str:
    short = MUSCLE_SHORT.get(muscle, muscle)
    zh = MUSCLE_ZH.get(muscle, '')
    return f'{short} {zh}'.strip()


def _fmt_num(val: Any, digits: int = 3, signed: bool = False) -> str:
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return '—'
    if not np.isfinite(fval):
        return '—'
    sign_flag = '+' if signed else ''
    return f'{fval:{sign_flag}.{digits}f}'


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


def _match_row(
    df: pd.DataFrame,
    entity: str,
    contrast: str,
    scope: str = 'All',
) -> pd.Series | None:
    if df.empty:
        return None
    sub = df
    if 'system_scope' in sub.columns:
        sub = sub[sub['system_scope'] == scope]
    if 'entity' in sub.columns:
        sub = sub[sub['entity'] == entity]
    elif 'muscle' in sub.columns:
        sub = sub[sub['muscle'] == entity]
    elif 'metric' in sub.columns:
        sub = sub[sub['metric'] == entity]
    if 'contrast' in sub.columns:
        sub = sub[sub['contrast'] == contrast]
    if sub.empty:
        return None
    return sub.iloc[0]


def _plot_fig01_performance_and_kinematics(
    fig_dir: Path,
    perf_df: pd.DataFrame,
    k1_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(14.6, 8.6))
    gs = GridSpec(
        2, 3, figure=fig, left=0.07, right=0.98, top=0.88, bottom=0.08, wspace=0.28, hspace=0.34
    )

    panel_specs = (
        (0, 0, perf_df, 'PERF_reference', 'Score', '主表現端點：ΔScore (B - C)', 'ΔScore (分)'),
        (0, 1, perf_df, 'PERF_reference', 'accuracy', '表現命中率：Δaccuracy (B - C)', 'Δaccuracy (百分點 %)'),
        (0, 2, perf_df, 'PERF_reference', 'hittcount', '表現擊殺數：Δhittcount (B - C)', 'Δhittcount (次)'),
        (1, 0, k1_df, 'K1_kinematics', 'mean_speed_mm_s', 'K1 平均甩槍速率：Δmean_speed (B - C)', 'Δmean_speed (mm/s)'),
        (1, 1, k1_df, 'K1_kinematics', 'peak_speed_p95_mm_s', 'K1 彈道峰值速率：Δpeak_speed_p95 (B - C)', 'Δpeak_speed_p95 (mm/s)'),
        (1, 2, k1_df, 'K1_kinematics', 'low_speed_fraction_50', 'K1 低速微調停留占比：Δlow_speed_50 (B - C)', 'Δlow_speed_fraction (<50 mm/s)'),
    )

    c_tags = [f'{b}-{c}' for b, c in CONTRASTS]
    rng = np.random.default_rng(42)

    for r_idx, c_idx, sum_df, fam_key, ent, title, ylabel in panel_specs:
        ax = fig.add_subplot(gs[r_idx, c_idx])
        ax.axhline(0.0, color='#374151', ls='--', lw=1.0, zorder=1)
        ys_track: list[float] = [0.0]

        for x_pos, c_tag in enumerate(c_tags):
            if not pairs_df.empty and {'family', 'entity', 'contrast', 'diff'}.issubset(pairs_df.columns):
                p_sub = pairs_df[
                    (pairs_df['family'] == fam_key)
                    & (pairs_df['entity'] == ent)
                    & (pairs_df['contrast'] == c_tag)
                ]
            else:
                p_sub = pd.DataFrame()

            if not p_sub.empty:
                for sys_name, x_shift in (('Vicon', -0.14), ('Cortex', 0.14)):
                    s_pts = (
                        p_sub[p_sub['system'] == sys_name]
                        if 'system' in p_sub.columns
                        else (p_sub if sys_name == 'Vicon' else pd.DataFrame())
                    )
                    if s_pts.empty:
                        continue
                    d_vals = pd.to_numeric(s_pts['diff'], errors='coerce').to_numpy(dtype=float)
                    d_vals = d_vals[np.isfinite(d_vals)]
                    if len(d_vals) == 0:
                        continue
                    ys_track.extend(d_vals.tolist())
                    jitter = rng.uniform(-0.045, 0.045, size=len(d_vals))
                    ax.scatter(
                        np.full(len(d_vals), x_pos + x_shift) + jitter,
                        d_vals,
                        color=SYSTEM_COLORS[sys_name],
                        marker=SYSTEM_MARKERS[sys_name],
                        s=28,
                        alpha=0.68,
                        zorder=3,
                    )

            row = _match_row(sum_df, ent, c_tag, scope='All')
            if row is not None and pd.notna(row.get('mean_diff')):
                m_val = float(row['mean_diff'])
                lo_val = float(row.get('ci95_low', np.nan))
                hi_val = float(row.get('ci95_high', np.nan))
                n_val = int(row.get('n_pairs', 0))
                p_bonf = row.get('p_bonferroni', np.nan)
                ys_track.append(m_val)
                if np.isfinite(lo_val) and np.isfinite(hi_val) and n_val >= 3:
                    ys_track.extend([lo_val, hi_val])
                    ax.errorbar(
                        x_pos,
                        m_val,
                        yerr=[[max(0.0, m_val - lo_val)], [max(0.0, hi_val - m_val)]],
                        fmt='o',
                        color='#111827',
                        markersize=6.2,
                        capsize=4.0,
                        lw=1.8,
                        zorder=5,
                    )
                else:
                    ax.plot(x_pos, m_val, 'o', color='#111827', markersize=6.0, zorder=5)
                ax.text(
                    x_pos,
                    0.96,
                    f'n={n_val}\np_b={_fmt_p(p_bonf)}',
                    transform=ax.get_xaxis_transform(),
                    ha='center',
                    va='top',
                    fontsize=7.6,
                    color='#1f2937',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.80, pad=1.0),
                )

        span = max(0.05, float(np.max(np.abs(ys_track))) * 1.32)
        ax.set_ylim(-span, span * 1.25)
        ax.set_xlim(-0.55, len(c_tags) - 0.45)
        ax.set_xticks(range(len(c_tags)), [c.replace('-', ' - ') for c in c_tags])
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=0.22)

    handles = [
        Line2D([0], [0], marker='s', color='none', markerfacecolor=SYSTEM_COLORS['Vicon'], markersize=6.5, label='Vicon 個體差'),
        Line2D([0], [0], marker='^', color='none', markerfacecolor=SYSTEM_COLORS['Cortex'], markersize=6.5, label='Cortex 個體差'),
        Line2D([0], [0], marker='o', color='#111827', lw=1.8, markersize=6.5, label='All 均值 ± 95% CI'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle(
        'LargeFlick 20 秒任務表現參考對比與動態運動學主家族 K1（Bonferroni x 9；排查減速換準度假象；PROVISIONAL）',
        fontsize=12.2,
        fontweight='bold',
        y=0.985,
    )
    return _save_figure_pair(fig, fig_dir, 'fig01_performance_and_kinematics_contrasts')


def _plot_fig02_f1_f2_forest(
    fig_dir: Path,
    f1_df: pd.DataFrame,
    f2_df: pd.DataFrame,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(14.8, 7.2))
    gs = GridSpec(
        1, 2, figure=fig, left=0.14, right=0.98, top=0.85, bottom=0.11, wspace=0.16
    )
    ax_f1 = fig.add_subplot(gs[0, 0])
    ax_f2 = fig.add_subplot(gs[0, 1], sharey=ax_f1)

    c_tags = [f'{b}-{c}' for b, c in CONTRASTS]
    offsets = np.linspace(-0.24, 0.24, len(c_tags))
    muscles = list(PRIMARY_MUSCLES)

    for p_idx, (ax, df, title, xlabel) in enumerate(
        (
            (
                ax_f1,
                f1_df,
                '主家族 F1：全窗有效活化 Δlog2_RMS (B - C, m = 18)',
                'Δlog2(RMS_B / RMS_C)\n負值 (< 0) = B 全窗有效振幅較低',
            ),
            (
                ax_f2,
                f2_df,
                '主家族 F2：50 ms 爆發包絡峰值 Δlog2_P95env (B - C, m = 18)',
                'Δlog2(P95env_B / P95env_C)\n負值 (< 0) = B 瞬間彈道爆發峰值較低',
            ),
        )
    ):
        xs_all: list[float] = [0.0]
        annots: list[tuple[float, str]] = []
        for m_idx, muscle in enumerate(muscles):
            for c_idx, c_tag in enumerate(c_tags):
                y_pos = m_idx + offsets[c_idx]
                color = CONTRAST_COLORS[c_tag]
                row = _match_row(df, muscle, c_tag, scope='All')
                if row is not None and pd.notna(row.get('mean_diff')):
                    m_v = float(row['mean_diff'])
                    lo95 = float(row.get('ci95_low', np.nan))
                    hi95 = float(row.get('ci95_high', np.nan))
                    losim = float(row.get('sim_ci95_low', np.nan))
                    hisim = float(row.get('sim_ci95_high', np.nan))
                    n_v = int(row.get('n_pairs', 0))
                    p_b = row.get('p_bonferroni', np.nan)
                    xs_all.append(m_v)
                    if np.isfinite(losim) and np.isfinite(hisim) and n_v >= 3:
                        xs_all.extend([losim, hisim])
                        ax.plot([losim, hisim], [y_pos, y_pos], color=color, lw=1.0, alpha=0.48, zorder=3)
                    if np.isfinite(lo95) and np.isfinite(hi95) and n_v >= 3:
                        xs_all.extend([lo95, hi95])
                        ax.errorbar(
                            m_v,
                            y_pos,
                            xerr=[[max(0.0, m_v - lo95)], [max(0.0, hi95 - m_v)]],
                            fmt='o',
                            color=color,
                            markersize=5.2,
                            capsize=2.8,
                            lw=2.0,
                            zorder=4,
                        )
                    else:
                        ax.plot(m_v, y_pos, 'o', color=color, markersize=5.0, zorder=4)
                    annots.append((y_pos, f'n={n_v}, p_b={_fmt_p(p_b)}' if n_v >= 3 else f'n={n_v} (<3)'))
                else:
                    annots.append((y_pos, 'NA'))

        span = max(0.35, float(np.max(np.abs(xs_all))) * 1.24)
        ax.set_xlim(-span, span * 1.52)
        ax.axvspan(-span, 0.0, color='#e8f5e9', alpha=0.38, zorder=0)
        ax.axvline(0.0, color='#111827', ls='--', lw=1.0, zorder=2)

        for y_pos, txt in annots:
            ax.text(
                span * 1.48,
                y_pos,
                txt,
                ha='right',
                va='center',
                fontsize=7.5,
                color='#1f2937',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.80, pad=0.6),
                zorder=5,
            )

        for m_idx in range(len(muscles) - 1):
            ax.axhline(m_idx + 0.5, color='#e5e7eb', lw=0.8, zorder=1)

        if p_idx == 0:
            ax.set_yticks(range(len(muscles)), [_muscle_label(m) for m in muscles])
            ax.invert_yaxis()
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', alpha=0.22)

    handles = [
        Line2D([0], [0], marker='o', color=CONTRAST_COLORS[c], lw=2.0, markersize=6, label=c.replace('-', ' - '))
        for c in c_tags
    ] + [
        Line2D([0], [0], color='#4b5563', lw=2.2, label='粗線 = 單檢定 95% CI'),
        Line2D([0], [0], color='#4b5563', lw=1.0, alpha=0.55, label='細延伸線 = 同時 Bonferroni 95% CI (m=18)'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.54, 0.935))
    fig.suptitle(
        'LargeFlick 20 秒遠端主力肌群配對森林圖：F1 全窗有效 RMS 與 F2 50 ms 彈道爆發峰值（All；PROVISIONAL）',
        fontsize=12.4,
        fontweight='bold',
        y=0.98,
    )
    return _save_figure_pair(fig, fig_dir, 'fig02_f1_rms_and_f2_burst_forest')


def _plot_fig03_wrist_balance_and_speed_efficiency(
    fig_dir: Path,
    f3_df: pd.DataFrame,
    speed_eff_df: pd.DataFrame,
    f1_df: pd.DataFrame,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(15.0, 6.8))
    gs = GridSpec(
        1, 2, figure=fig, left=0.10, right=0.98, top=0.84, bottom=0.12, wspace=0.26
    )
    ax_bal = fig.add_subplot(gs[0, 0])
    ax_eff = fig.add_subplot(gs[0, 1])

    # Left: F3 Wrist Stabilization Balance across All / Vicon / Cortex
    c_tags = [f'{b}-{c}' for b, c in CONTRASTS]
    bal_rows: list[tuple[str, str, str]] = []
    for bm, bm_short in (
        ('ext_flex_balance', '伸/屈腕穩定比'),
        ('rad_uln_balance', '橈/尺偏導向比'),
    ):
        for ct in c_tags:
            bal_rows.append((bm, ct, f'{bm_short} ({ct.replace("-", " - ")})'))

    sys_offsets = np.linspace(-0.22, 0.22, len(SYSTEM_SCOPES))
    xs_bal: list[float] = [0.0]
    for r_idx, (bm, ct, _) in enumerate(bal_rows):
        for s_idx, scope in enumerate(SYSTEM_SCOPES):
            y_pos = r_idx + sys_offsets[s_idx]
            row = _match_row(f3_df, bm, ct, scope=scope)
            if row is not None and pd.notna(row.get('mean_diff')):
                mv = float(row['mean_diff'])
                lo = float(row.get('ci95_low', np.nan))
                hi = float(row.get('ci95_high', np.nan))
                los = float(row.get('sim_ci95_low', np.nan))
                his = float(row.get('sim_ci95_high', np.nan))
                nv = int(row.get('n_pairs', 0))
                xs_bal.append(mv)
                col = SYSTEM_COLORS[scope]
                mk = SYSTEM_MARKERS[scope]
                if np.isfinite(los) and np.isfinite(his) and nv >= 3 and scope == 'All':
                    xs_bal.extend([los, his])
                    ax_bal.plot([los, his], [y_pos, y_pos], color=col, lw=0.95, alpha=0.45, zorder=3)
                if np.isfinite(lo) and np.isfinite(hi) and nv >= 3:
                    xs_bal.extend([lo, hi])
                    ax_bal.errorbar(
                        mv,
                        y_pos,
                        xerr=[[max(0.0, mv - lo)], [max(0.0, hi - mv)]],
                        fmt=mk,
                        color=col,
                        markersize=5.2,
                        capsize=2.6,
                        lw=1.6,
                        zorder=4,
                    )
                else:
                    ax_bal.plot(mv, y_pos, mk, color=col, markersize=5.0, zorder=4)

    span_b = max(0.3, float(np.max(np.abs(xs_bal))) * 1.25)
    ax_bal.set_xlim(-span_b, span_b)
    ax_bal.axvline(0.0, color='#111827', ls='--', lw=1.0)
    for r_idx in range(len(bal_rows) - 1):
        ax_bal.axhline(r_idx + 0.5, color='#e5e7eb', lw=0.8)
    ax_bal.set_yticks(range(len(bal_rows)), [lbl for _, _, lbl in bal_rows])
    ax_bal.invert_yaxis()
    ax_bal.set_title('主家族 F3：跨通道固定增益抵消之腕部穩定平衡比 (m = 6)', fontweight='bold')
    ax_bal.set_xlabel('ΔBalance (B - C, log2 比值差；未知固定電極增益精確抵消)')
    ax_bal.grid(axis='x', alpha=0.22)
    bal_handles = [
        Line2D([0], [0], marker=SYSTEM_MARKERS[s], color=SYSTEM_COLORS[s], lw=1.6, markersize=5.5, label=s)
        for s in SYSTEM_SCOPES
    ]
    ax_bal.legend(handles=bal_handles, loc='lower right', frameon=True, facecolor='white', fontsize=8.2)

    # Right: Raw Δlog2_RMS vs Speed-Efficiency Δlog2(RMS/speed) vs OLS Speed-Adjusted (Δspeed=0) for B - HS (and B - I / B - DA summary)
    muscles = list(PRIMARY_MUSCLES)
    est_offsets = (-0.22, 0.0, 0.22)
    est_styles = (
        ('未校正 Δlog2_RMS (B - HS)', '#374151', 'o'),
        ('單位速度代價 Δlog2(RMS/speed) (B - HS)', '#0072B2', 's'),
        ('速度回歸校正截距 (Δmean_speed = 0, B - HS)', '#009E73', 'D'),
    )
    xs_eff: list[float] = [0.0]
    for m_idx, muscle in enumerate(muscles):
        r_raw = _match_row(f1_df, muscle, 'B-HS', scope='All')
        r_eff = _match_row(speed_eff_df, muscle, 'B-HS', scope='All')

        triplets = [
            (
                float(r_raw['mean_diff']) if (r_raw is not None and pd.notna(r_raw.get('mean_diff'))) else np.nan,
                float(r_raw['ci95_low']) if (r_raw is not None and pd.notna(r_raw.get('ci95_low'))) else np.nan,
                float(r_raw['ci95_high']) if (r_raw is not None and pd.notna(r_raw.get('ci95_high'))) else np.nan,
            ),
            (
                float(r_eff['eff_mean_diff']) if (r_eff is not None and pd.notna(r_eff.get('eff_mean_diff'))) else np.nan,
                float(r_eff['eff_ci95_low']) if (r_eff is not None and pd.notna(r_eff.get('eff_ci95_low'))) else np.nan,
                float(r_eff['eff_ci95_high']) if (r_eff is not None and pd.notna(r_eff.get('eff_ci95_high'))) else np.nan,
            ),
            (
                float(r_eff['adj_mean_speed_intercept'])
                if (r_eff is not None and pd.notna(r_eff.get('adj_mean_speed_intercept')))
                else np.nan,
                float(r_eff['adj_mean_speed_ci95_low'])
                if (r_eff is not None and pd.notna(r_eff.get('adj_mean_speed_ci95_low')))
                else np.nan,
                float(r_eff['adj_mean_speed_ci95_high'])
                if (r_eff is not None and pd.notna(r_eff.get('adj_mean_speed_ci95_high')))
                else np.nan,
            ),
        ]

        for e_idx, ((mv, lo, hi), (_, col, mk)) in enumerate(zip(triplets, est_styles)):
            y_pos = m_idx + est_offsets[e_idx]
            if np.isfinite(mv):
                xs_eff.append(mv)
                if np.isfinite(lo) and np.isfinite(hi):
                    xs_eff.extend([lo, hi])
                    ax_eff.errorbar(
                        mv,
                        y_pos,
                        xerr=[[max(0.0, mv - lo)], [max(0.0, hi - mv)]],
                        fmt=mk,
                        color=col,
                        markersize=5.4,
                        capsize=2.6,
                        lw=1.6,
                        zorder=4,
                    )
                else:
                    ax_eff.plot(mv, y_pos, mk, color=col, markersize=5.2, zorder=4)

    span_e = max(0.35, float(np.max(np.abs(xs_eff))) * 1.25)
    ax_eff.set_xlim(-span_e, span_e)
    ax_eff.axvspan(-span_e, 0.0, color='#e8f5e9', alpha=0.35, zorder=0)
    ax_eff.axvline(0.0, color='#111827', ls='--', lw=1.0)
    for m_idx in range(len(muscles) - 1):
        ax_eff.axhline(m_idx + 0.5, color='#e5e7eb', lw=0.8)
    ax_eff.set_yticks(range(len(muscles)), [MUSCLE_SHORT.get(m, m) for m in muscles])
    ax_eff.invert_yaxis()
    ax_eff.set_title('三層速度取捨排查（All, B - HS）：原始差 vs 單位速度代價 vs Δspeed=0 校正', fontweight='bold')
    ax_eff.set_xlabel('log2 倍率差（< 0 表示相同甩槍速度基準下 B 肌電代價較低）')
    ax_eff.grid(axis='x', alpha=0.22)
    eff_handles = [
        Line2D([0], [0], marker=mk, color=col, lw=1.6, markersize=5.5, label=lbl)
        for lbl, col, mk in est_styles
    ]
    ax_eff.legend(handles=eff_handles, loc='lower right', frameon=True, facecolor='white', fontsize=7.9)

    fig.suptitle(
        'LargeFlick 20 秒腕部穩定平衡偏移（F3）與速度正規化／速度協變量校正神經肌肉效率（PROVISIONAL）',
        fontsize=12.2,
        fontweight='bold',
        y=0.96,
    )
    return _save_figure_pair(fig, fig_dir, 'fig03_f3_wrist_balance_and_speed_efficiency')


def _plot_fig04_within_subject_fe_partial(
    fig_dir: Path,
    fe_models_df: pd.DataFrame,
    fe_partials_df: pd.DataFrame,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(17.8, 7.2))
    gs = GridSpec(
        2, 6, figure=fig, left=0.055, right=0.985, top=0.84, bottom=0.10, wspace=0.26, hspace=0.36
    )

    rows_cfg = (
        ('F4a_fe_score', 'Score', 'F4a Score 殘差'),
        ('F4b_fe_accuracy', 'accuracy', 'F4b accuracy 殘差 (%)'),
    )

    for r_idx, (fam_code, _, y_lbl) in enumerate(rows_cfg):
        for m_idx, muscle in enumerate(PRIMARY_MUSCLES):
            ax = fig.add_subplot(gs[r_idx, m_idx])
            ax.axhline(0.0, color='#9ca3af', ls=':', lw=0.8, zorder=1)
            ax.axvline(0.0, color='#9ca3af', ls=':', lw=0.8, zorder=1)

            if not fe_partials_df.empty and {'family', 'entity', 'system_scope'}.issubset(fe_partials_df.columns):
                p_sub = fe_partials_df[
                    (fe_partials_df['family'] == fam_code)
                    & (fe_partials_df['entity'] == muscle)
                    & (fe_partials_df['system_scope'] == 'All')
                ]
            else:
                p_sub = pd.DataFrame()

            if not fe_models_df.empty and {'family', 'entity', 'system_scope'}.issubset(fe_models_df.columns):
                m_sub = fe_models_df[
                    (fe_models_df['family'] == fam_code)
                    & (fe_models_df['entity'] == muscle)
                    & (fe_models_df['system_scope'] == 'All')
                ]
                m_row = m_sub.iloc[0] if not m_sub.empty else None
            else:
                m_row = None

            if not p_sub.empty and {'emg_partial', 'outcome_partial'}.issubset(p_sub.columns):
                for cond in CONDITIONS:
                    c_pts = p_sub[p_sub['condition'] == cond] if 'condition' in p_sub.columns else p_sub
                    if c_pts.empty:
                        continue
                    xp = pd.to_numeric(c_pts['emg_partial'], errors='coerce').to_numpy(dtype=float)
                    yp = pd.to_numeric(c_pts['outcome_partial'], errors='coerce').to_numpy(dtype=float)
                    ok = np.isfinite(xp) & np.isfinite(yp)
                    if np.any(ok):
                        ax.scatter(
                            xp[ok],
                            yp[ok],
                            color=CONDITION_COLORS[cond],
                            s=16,
                            alpha=0.65,
                            zorder=3,
                        )

                x_all = pd.to_numeric(p_sub['emg_partial'], errors='coerce').to_numpy(dtype=float)
                x_all = x_all[np.isfinite(x_all)]
                beta_w = float(m_row['beta_emg']) if (m_row is not None and pd.notna(m_row.get('beta_emg'))) else np.nan
                p_bonf = m_row.get('p_bonferroni', np.nan) if m_row is not None else np.nan
                if len(x_all) >= 2 and np.isfinite(beta_w):
                    x_line = np.linspace(float(np.min(x_all)), float(np.max(x_all)), 40)
                    ax.plot(x_line, beta_w * x_line, color='#b91c1c', lw=1.7, zorder=4)
                ax.text(
                    0.04,
                    0.95,
                    f'beta_W={_fmt_num(beta_w, 2, signed=True)}\np_bonf={_fmt_p(p_bonf)}',
                    transform=ax.transAxes,
                    ha='left',
                    va='top',
                    fontsize=7.4,
                    color='#111827',
                    bbox=dict(facecolor='white', edgecolor='#e5e7eb', alpha=0.88, pad=1.8),
                )
            else:
                reason_val = m_row.get('reason') if m_row is not None else None
                status_txt = (
                    str(reason_val)
                    if isinstance(reason_val, str) and reason_val.strip()
                    else 'NOT_ESTIMABLE'
                )
                ax.text(
                    0.5,
                    0.5,
                    f'不可估\n({status_txt})',
                    transform=ax.transAxes,
                    ha='center',
                    va='center',
                    fontsize=8.0,
                    color='#6b7280',
                )

            if r_idx == 0:
                ax.set_title(_muscle_label(muscle), fontweight='bold', fontsize=9.4)
            if r_idx == 1:
                ax.set_xlabel('log2(RMS)_partial', fontsize=8.3)
            if m_idx == 0:
                ax.set_ylabel(y_lbl, fontsize=8.6)
            ax.grid(alpha=0.18)

    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=CONDITION_COLORS[c], markersize=6, label=f'條件 {c}')
        for c in CONDITIONS
    ] + [
        Line2D([0], [0], color='#b91c1c', lw=1.8, label='FE + CR1 部分迴歸斜率 beta_W'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.935))
    fig.suptitle(
        'LargeFlick 20 秒試次層級人內重複量測模型 F4a（Score, m=6）與 F4b（accuracy, m=6）：控制受試者 FE、滑鼠條件與平均速度（PROVISIONAL）',
        fontsize=12.0,
        fontweight='bold',
        y=0.985,
    )
    return _save_figure_pair(fig, fig_dir, 'fig04_f4_within_subject_fe_partial')


def _plot_fig05_concordance_and_vicon_phases(
    fig_dir: Path,
    pairs_df: pd.DataFrame,
    concordance_df: pd.DataFrame,
    sec_df: pd.DataFrame,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(15.4, 5.8))
    gs = GridSpec(
        1, 3, figure=fig, left=0.06, right=0.98, top=0.83, bottom=0.14, wspace=0.28
    )
    ax_emg_acc = fig.add_subplot(gs[0, 0])
    ax_spd_acc = fig.add_subplot(gs[0, 1])
    ax_phase = fig.add_subplot(gs[0, 2])

    # Extract B - HS subject-level Δaccuracy
    acc_bhs = (
        pairs_df[
            (pairs_df['family'] == 'PERF_reference')
            & (pairs_df['entity'] == 'accuracy')
            & (pairs_df['contrast'] == 'B-HS')
        ][['subject', 'system', 'diff']].rename(columns={'diff': 'd_acc'})
        if (not pairs_df.empty and {'family', 'entity', 'contrast', 'diff'}.issubset(pairs_df.columns))
        else pd.DataFrame(columns=['subject', 'system', 'd_acc'])
    )

    # Panel A: Δaccuracy(B-HS) vs distal mean Δlog2_RMS(B-HS) across subjects
    f1_bhs = (
        pairs_df[
            (pairs_df['family'] == 'F1_distal_rms') & (pairs_df['contrast'] == 'B-HS')
        ]
        if not pairs_df.empty
        else pd.DataFrame()
    )
    if not f1_bhs.empty and not acc_bhs.empty:
        distal_subj = (
            f1_bhs.groupby(['subject'], as_index=False)['diff']
            .mean()
            .rename(columns={'diff': 'd_emg'})
        )
        m_a = pd.merge(distal_subj, acc_bhs, on='subject', how='inner')
    else:
        m_a = pd.DataFrame(columns=['subject', 'system', 'd_emg', 'd_acc'])

    if not m_a.empty:
        xa = m_a['d_emg'].to_numpy(dtype=float)
        ya = m_a['d_acc'].to_numpy(dtype=float)
        xlim_a = max(0.25, float(np.max(np.abs(xa))) * 1.28)
        ylim_a = max(2.0, float(np.max(np.abs(ya))) * 1.28)
        ax_emg_acc.set_xlim(-xlim_a, xlim_a)
        ax_emg_acc.set_ylim(-ylim_a, ylim_a)
        ax_emg_acc.fill_between([-xlim_a, 0.0], 0.0, ylim_a, color='#e8f5e9', alpha=0.45, zorder=0)
        for sys_name in ('Vicon', 'Cortex'):
            s_m = m_a[m_a['system'] == sys_name]
            if not s_m.empty:
                ax_emg_acc.scatter(
                    s_m['d_emg'],
                    s_m['d_acc'],
                    color=SYSTEM_COLORS[sys_name],
                    marker=SYSTEM_MARKERS[sys_name],
                    s=52,
                    alpha=0.85,
                    edgecolor='black',
                    linewidth=0.6,
                    label=sys_name,
                    zorder=4,
                )
        q_ul = int(np.sum((xa < 0.0) & (ya > 0.0)))
        ax_emg_acc.text(
            0.04,
            0.95,
            f'左上象限 (EMG↓ & 命中↑): {q_ul}/{len(xa)} 人\nDESCRIPTIVE_NON_CAUSAL',
            transform=ax_emg_acc.transAxes,
            ha='left',
            va='top',
            fontsize=7.8,
            color='#14532d',
            bbox=dict(facecolor='white', edgecolor='#bbf7d0', alpha=0.90, pad=2.0),
        )
    else:
        ax_emg_acc.set_xlim(-0.5, 0.5)
        ax_emg_acc.set_ylim(-5.0, 5.0)
    ax_emg_acc.axhline(0.0, color='#374151', ls='--', lw=0.9)
    ax_emg_acc.axvline(0.0, color='#374151', ls='--', lw=0.9)
    ax_emg_acc.set_title('個體吻合 A：Δaccuracy vs 遠端均值 Δlog2_RMS (B - HS)', fontweight='bold', fontsize=9.6)
    ax_emg_acc.set_xlabel('遠端 6 肌平均 Δlog2_RMS (B - HS)')
    ax_emg_acc.set_ylabel('Δaccuracy (B - HS, 百分點 %)')
    ax_emg_acc.grid(alpha=0.2)

    # Panel B: Δaccuracy(B-HS) vs Δmean_speed(B-HS)
    spd_bhs = (
        pairs_df[
            (pairs_df['family'] == 'K1_kinematics')
            & (pairs_df['entity'] == 'mean_speed_mm_s')
            & (pairs_df['contrast'] == 'B-HS')
        ][['subject', 'diff']].rename(columns={'diff': 'd_spd'})
        if not pairs_df.empty
        else pd.DataFrame(columns=['subject', 'd_spd'])
    )
    m_b = (
        pd.merge(spd_bhs, acc_bhs, on='subject', how='inner')
        if (not spd_bhs.empty and not acc_bhs.empty)
        else pd.DataFrame()
    )
    if not m_b.empty:
        xb = m_b['d_spd'].to_numpy(dtype=float)
        yb = m_b['d_acc'].to_numpy(dtype=float)
        xlim_b = max(10.0, float(np.max(np.abs(xb))) * 1.28)
        ylim_b = max(2.0, float(np.max(np.abs(yb))) * 1.28)
        ax_spd_acc.set_xlim(-xlim_b, xlim_b)
        ax_spd_acc.set_ylim(-ylim_b, ylim_b)
        ax_spd_acc.fill_between([0.0, xlim_b], 0.0, ylim_b, color='#eff6ff', alpha=0.50, zorder=0)
        for sys_name in ('Vicon', 'Cortex'):
            s_m = m_b[m_b['system'] == sys_name]
            if not s_m.empty:
                ax_spd_acc.scatter(
                    s_m['d_spd'],
                    s_m['d_acc'],
                    color=SYSTEM_COLORS[sys_name],
                    marker=SYSTEM_MARKERS[sys_name],
                    s=52,
                    alpha=0.85,
                    edgecolor='black',
                    linewidth=0.6,
                    zorder=4,
                )
        c_row = (
            concordance_df[
                (concordance_df['system_scope'] == 'All')
                & (concordance_df['contrast'] == 'B-HS')
                & (concordance_df['x_entity'] == 'mean_speed_mm_s')
                & (concordance_df['y_outcome'] == 'accuracy')
            ]
            if not concordance_df.empty
            else pd.DataFrame()
        )
        rho_txt = _fmt_num(c_row.iloc[0]['spearman_rho'], 2, signed=True) if not c_row.empty else '—'
        ax_spd_acc.text(
            0.04,
            0.95,
            f'Spearman rho = {rho_txt}\n右上 = 未減速且命中率更高\nDESCRIPTIVE_NON_CAUSAL',
            transform=ax_spd_acc.transAxes,
            ha='left',
            va='top',
            fontsize=7.7,
            color='#1e3a8a',
            bbox=dict(facecolor='white', edgecolor='#bfdbfe', alpha=0.90, pad=2.0),
        )
    else:
        ax_spd_acc.set_xlim(-20.0, 20.0)
        ax_spd_acc.set_ylim(-5.0, 5.0)
    ax_spd_acc.axhline(0.0, color='#374151', ls='--', lw=0.9)
    ax_spd_acc.axvline(0.0, color='#374151', ls='--', lw=0.9)
    ax_spd_acc.set_title('個體吻合 B：Δaccuracy vs Δmean_speed (B - HS)', fontweight='bold', fontsize=9.6)
    ax_spd_acc.set_xlabel('Δmean_speed_mm_s (B - HS)')
    ax_spd_acc.set_ylabel('Δaccuracy (B - HS, 百分點 %)')
    ax_spd_acc.grid(alpha=0.2)

    # Panel C: Vicon single-C3D Ballistic Flick vs Settling phase comparison (B - HS)
    ph_df = (
        sec_df[
            (sec_df['family'] == 'SEC_vicon_phase_split')
            & (sec_df['system_scope'] == 'Vicon')
            & (sec_df['contrast'] == 'B-HS')
        ]
        if (not sec_df.empty and 'family' in sec_df.columns)
        else pd.DataFrame()
    )
    muscles = list(PRIMARY_MUSCLES)
    if not ph_df.empty:
        xs_ph: list[float] = [0.0]
        ph_specs = (
            ('log2_flick_rms_ratio', -0.18, '#D55E00', 'o', '高速彈道推進期 Flick'),
            ('log2_settle_rms_ratio', 0.18, '#0072B2', 's', '低速急停微調期 Settle'),
        )
        for m_idx, muscle in enumerate(muscles):
            for met_key, y_off, col, mk, _ in ph_specs:
                sub_p = ph_df[(ph_df['entity'] == muscle) & (ph_df['metric'] == met_key)]
                if sub_p.empty or pd.isna(sub_p.iloc[0].get('mean_diff')):
                    continue
                r0 = sub_p.iloc[0]
                mv = float(r0['mean_diff'])
                lo = float(r0.get('ci95_low', np.nan))
                hi = float(r0.get('ci95_high', np.nan))
                xs_ph.append(mv)
                if np.isfinite(lo) and np.isfinite(hi) and int(r0.get('n_pairs', 0)) >= 3:
                    xs_ph.extend([lo, hi])
                    ax_phase.errorbar(
                        mv,
                        m_idx + y_off,
                        xerr=[[max(0.0, mv - lo)], [max(0.0, hi - mv)]],
                        fmt=mk,
                        color=col,
                        markersize=5.2,
                        capsize=2.5,
                        lw=1.6,
                        zorder=4,
                    )
                else:
                    ax_phase.plot(mv, m_idx + y_off, mk, color=col, markersize=5.0, zorder=4)
        span_p = max(0.35, float(np.max(np.abs(xs_ph))) * 1.25)
        ax_phase.set_xlim(-span_p, span_p)
        ax_phase.axvline(0.0, color='#111827', ls='--', lw=0.95)
        for m_idx in range(len(muscles) - 1):
            ax_phase.axhline(m_idx + 0.5, color='#e5e7eb', lw=0.75)
        ax_phase.set_yticks(range(len(muscles)), [MUSCLE_SHORT.get(m, m) for m in muscles])
        ax_phase.invert_yaxis()
        ph_handles = [
            Line2D([0], [0], marker=mk, color=col, lw=1.6, markersize=5.5, label=lbl)
            for _, _, col, mk, lbl in ph_specs
        ]
        ax_phase.legend(handles=ph_handles, loc='lower right', frameon=True, facecolor='white', fontsize=8.0)
    else:
        ax_phase.set_xlim(-1.0, 1.0)
        ax_phase.set_ylim(-1.0, 1.0)
        ax_phase.set_xticks([-0.5, 0.0, 0.5], ['-0.5', '0.0', '0.5'])
        ax_phase.set_yticks([-0.5, 0.0, 0.5], ['-0.5', '0.0', '0.5'])
        ax_phase.text(
            0.5,
            0.5,
            'Vicon 同源 C3D 相位切割附錄\n（本次執行未傳入 phase_df）',
            transform=ax_phase.transAxes,
            ha='center',
            va='center',
            fontsize=9.0,
            color='#4b5563',
            bbox=dict(facecolor='#f9fafb', edgecolor='#d1d5db', pad=6.0),
        )
    ax_phase.set_title('Vicon 同源 C3D 相位附錄：Flick vs Settle (B - HS)', fontweight='bold', fontsize=9.6)
    ax_phase.set_xlabel('Δlog2_RMS (B - HS, Vicon n <= 8)')
    ax_phase.grid(axis='x', alpha=0.2)

    sys_handles = [
        Line2D([0], [0], marker='s', color='none', markerfacecolor=SYSTEM_COLORS['Vicon'], markeredgecolor='black', markersize=6.5, label='Vicon 受試者'),
        Line2D([0], [0], marker='^', color='none', markerfacecolor=SYSTEM_COLORS['Cortex'], markeredgecolor='black', markersize=6.5, label='Cortex 受試者'),
    ]
    fig.legend(handles=sys_handles, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.35, 0.935))
    fig.suptitle(
        'LargeFlick 20 秒受試者層級聯合吻合度（嚴守描述性非因果）與 Vicon 雙階段動作相位診斷（PROVISIONAL）',
        fontsize=12.0,
        fontweight='bold',
        y=0.985,
    )
    return _save_figure_pair(fig, fig_dir, 'fig05_joint_concordance_and_vicon_phases')


def _plot_fig06_snr_loo_and_order_diagnostics(
    fig_dir: Path,
    snr_df: pd.DataFrame,
    f1_df: pd.DataFrame,
    f2_df: pd.DataFrame,
    cortex_order_df: pd.DataFrame,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(15.6, 5.8))
    gs = GridSpec(
        1, 3, figure=fig, left=0.06, right=0.98, top=0.83, bottom=0.16, wspace=0.28
    )
    ax_snr = fig.add_subplot(gs[0, 0])
    ax_loo = fig.add_subplot(gs[0, 1])
    ax_ord = fig.add_subplot(gs[0, 2])

    # Panel A: 8-muscle LOW_SNR_FLAG rate showing 6 distal vs 2 proximal stratification
    snr_all = (
        snr_df[snr_df['system_scope'] == 'All']
        if (not snr_df.empty and 'system_scope' in snr_df.columns)
        else snr_df
    )
    rates: list[float] = []
    colors_bar: list[str] = []
    labels_bar: list[str] = []
    for m in ALL_MUSCLES:
        labels_bar.append(MUSCLE_SHORT.get(m, m))
        colors_bar.append('#0072B2' if m in PRIMARY_MUSCLES else '#D55E00')
        if not snr_all.empty and 'muscle' in snr_all.columns:
            hit = snr_all[snr_all['muscle'] == m]
            val = float(hit.iloc[0]['low_snr_rate_pct']) if (not hit.empty and pd.notna(hit.iloc[0]['low_snr_rate_pct'])) else 0.0
        else:
            val = 0.0
        rates.append(val)

    x_idx = np.arange(len(ALL_MUSCLES))
    ax_snr.bar(x_idx, rates, color=colors_bar, alpha=0.86, width=0.64, zorder=3)
    ax_snr.axvline(5.5, color='#b91c1c', ls='--', lw=1.2, zorder=4)
    ax_snr.set_xticks(x_idx, labels_bar, rotation=25)
    ax_snr.set_ylim(0.0, max(25.0, float(max(rates + [0.0])) * 1.25))
    ax_snr.set_ylabel('LOW_SNR_FLAG 比例 (%)')
    ax_snr.set_title('8 肌群低訊噪比檢核（遠端 6 主力肌 vs 近端 2 附錄肌）', fontweight='bold', fontsize=9.5)
    ax_snr.grid(axis='y', alpha=0.22)
    snr_handles = [
        Patch(facecolor='#0072B2', alpha=0.86, label='主分析遠端 6 肌'),
        Patch(facecolor='#D55E00', alpha=0.86, label='次要附錄近端 2 肌'),
    ]
    ax_snr.legend(handles=snr_handles, loc='upper left', frameon=True, facecolor='white', fontsize=8.0)

    # Panel B: LOO stability range for B - HS (F1 & F2)
    muscles = list(PRIMARY_MUSCLES)
    xs_loo: list[float] = [0.0]
    for m_idx, muscle in enumerate(muscles):
        for fam_df, y_off, col, mk in (
            (f1_df, -0.16, '#0072B2', 'o'),
            (f2_df, 0.16, '#009E73', 's'),
        ):
            r = _match_row(fam_df, muscle, 'B-HS', scope='All')
            if r is None or pd.isna(r.get('mean_diff')):
                continue
            mv = float(r['mean_diff'])
            lmin = float(r.get('loo_min', np.nan))
            lmax = float(r.get('loo_max', np.nan))
            flip = bool(r.get('loo_sign_flip', False))
            xs_loo.append(mv)
            if np.isfinite(lmin) and np.isfinite(lmax):
                xs_loo.extend([lmin, lmax])
                ax_loo.plot(
                    [lmin, lmax],
                    [m_idx + y_off, m_idx + y_off],
                    color='#b91c1c' if flip else col,
                    lw=3.2,
                    alpha=0.75,
                    zorder=3,
                )
            ax_loo.plot(mv, m_idx + y_off, mk, color='#111827', markersize=5.0, zorder=4)

    span_l = max(0.35, float(np.max(np.abs(xs_loo))) * 1.28)
    ax_loo.set_xlim(-span_l, span_l)
    ax_loo.axvline(0.0, color='#111827', ls='--', lw=1.0)
    for m_idx in range(len(muscles) - 1):
        ax_loo.axhline(m_idx + 0.5, color='#e5e7eb', lw=0.75)
    ax_loo.set_yticks(range(len(muscles)), [MUSCLE_SHORT.get(m, m) for m in muscles])
    ax_loo.invert_yaxis()
    ax_loo.set_title('逐人留一穩定度（LOO min..max, B - HS）', fontweight='bold', fontsize=9.5)
    ax_loo.set_xlabel('LOO 均值差範圍（紅線 = LOO 發生正負翻向）')
    ax_loo.grid(axis='x', alpha=0.22)
    loo_handles = [
        Line2D([0], [0], color='#0072B2', lw=3.2, label='F1 Δlog2_RMS LOO 區間'),
        Line2D([0], [0], color='#009E73', lw=3.2, label='F2 Δlog2_P95env LOO 區間'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='#111827', markersize=5.5, label='全樣本均值差'),
    ]
    ax_loo.legend(handles=loo_handles, loc='lower right', frameon=True, facecolor='white', fontsize=7.8)

    # Panel C: Cortex chronological block / washout rest diagnostic
    rest_col = None
    for cand in ('washout_sec', 'rest_before_s', 'inter_condition_gap_s'):
        if not cortex_order_df.empty and cand in cortex_order_df.columns:
            rest_col = cand
            break

    if not cortex_order_df.empty and rest_col is not None and 'subject' in cortex_order_df.columns:
        c_ord = cortex_order_df.copy()
        c_ord['_rest'] = pd.to_numeric(c_ord[rest_col], errors='coerce')
        c_ord = c_ord[np.isfinite(c_ord['_rest'].to_numpy(dtype=float))].copy()
        if not c_ord.empty:
            subjs = sorted(str(s) for s in c_ord['subject'].unique().tolist())
            for s_idx, sid in enumerate(subjs):
                s_rows = c_ord[c_ord['subject'].astype(str) == sid]
                r_vals = s_rows['_rest'].to_numpy(dtype=float)
                xs_s = np.full(len(r_vals), s_idx, dtype=float) + np.linspace(-0.12, 0.12, len(r_vals))
                cols_pt = ['#b91c1c' if v < 60.0 else '#0072B2' for v in r_vals]
                ax_ord.scatter(xs_s, r_vals, c=cols_pt, s=48, zorder=4, edgecolor='black', linewidth=0.5)
            ax_ord.axhline(60.0, color='#b91c1c', ls='--', lw=1.2, label='60 s 短洗滌警戒門檻')
            ax_ord.set_xticks(range(len(subjs)), [f'Cortex #{i+1}' for i in range(len(subjs))])
            ax_ord.set_ylim(0.0, max(120.0, float(c_ord['_rest'].max()) * 1.2))
            ax_ord.set_ylabel('跨條件洗滌休息間隔 (秒)')
            ax_ord.legend(loc='upper right', frameon=True, facecolor='white', fontsize=8.0)
        else:
            ax_ord.axhline(60.0, color='#b91c1c', ls='--', lw=1.2)
            ax_ord.set_ylim(0.0, 120.0)
            ax_ord.set_xticks([0, 1], ['Vicon', 'Cortex'])
            ax_ord.text(0.5, 0.5, '無有限洗滌秒數列\nVicon: ORDER_UNVERIFIED', transform=ax_ord.transAxes, ha='center', va='center')
    else:
        ax_ord.axhline(60.0, color='#b91c1c', ls='--', lw=1.2)
        ax_ord.set_xlim(-0.5, 1.5)
        ax_ord.set_ylim(0.0, 120.0)
        ax_ord.set_xticks([0, 1], ['Vicon (n=8)', 'Cortex (n=4)'])
        ax_ord.set_ylabel('跨條件洗滌休息門檻 (60 s)')
        ax_ord.text(
            0.5,
            0.52,
            '施測順序治理狀態：\n- Vicon：ORDER_UNVERIFIED（數位匯出時間不可代用）\n- Cortex：支援 7 位小數秒 .hpf RecordingDate 檢核',
            transform=ax_ord.transAxes,
            ha='center',
            va='center',
            fontsize=8.2,
            color='#374151',
            bbox=dict(facecolor='#fffbeb', edgecolor='#f59e0b', pad=5.0),
        )
    ax_ord.set_title('施測順序與 Cortex 跨條件洗滌休息檢核', fontweight='bold', fontsize=9.5)
    ax_ord.grid(axis='y', alpha=0.22)

    fig.suptitle(
        'LargeFlick 20 秒方法學品質護欄：訊噪比事前肌群分層、LOO 個體穩健度與施測順序治理（PROVISIONAL）',
        fontsize=12.0,
        fontweight='bold',
        y=0.985,
    )
    return _save_figure_pair(fig, fig_dir, 'fig06_snr_loo_and_order_diagnostics')


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 90) -> str:
    if df is None or df.empty:
        return '_（此分項於本次執行無可用資料列）_'
    sub = df.head(max_rows).copy()
    cols = [str(c) for c in sub.columns]
    lines = [
        '| ' + ' | '.join(cols) + ' |',
        '| ' + ' | '.join(['---'] * len(cols)) + ' |',
    ]
    for _, row in sub.iterrows():
        cells: list[str] = []
        for col in sub.columns:
            val = row[col]
            if isinstance(val, (bool, np.bool_)):
                cells.append('True' if bool(val) else 'False')
            elif isinstance(val, (int, np.integer)):
                cells.append(str(int(val)))
            elif isinstance(val, (float, np.floating)):
                cells.append('—' if not np.isfinite(float(val)) else f'{float(val):.4g}')
            elif pd.isna(val):
                cells.append('—')
            else:
                cells.append(str(val).replace('|', '/').replace('\n', ' '))
        lines.append('| ' + ' | '.join(cells) + ' |')
    if len(df) > max_rows:
        lines.append(f'\n_（僅列示前 {max_rows} 列，共 {len(df)} 列）_')
    return '\n'.join(lines)


def _df_to_html(df: pd.DataFrame, max_rows: int = 200) -> str:
    if df is None or df.empty:
        return '<p class="muted">（此分項於本次執行無可用資料列）</p>'
    sub = df.head(max_rows).copy()
    table_html = sub.to_html(
        index=False,
        border=0,
        escape=True,
        na_rep='—',
        float_format=lambda x: f'{x:.4g}',
    )
    extra = (
        f'<p class="muted">（僅列示前 {max_rows} 列，共 {len(df)} 列）</p>'
        if len(df) > max_rows
        else ''
    )
    return f'<div class="scroll">{table_html}</div>{extra}'


def _compact_paired_table(df: pd.DataFrame, scope: str | None = 'All') -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    sub = df[df['system_scope'] == scope].copy() if (scope is not None and 'system_scope' in df.columns) else df.copy()
    if sub.empty:
        return pd.DataFrame()
    cols = [
        c
        for c in (
            'family',
            'system_scope',
            'entity',
            'metric',
            'contrast',
            'status',
            'n_pairs',
            'family_size',
            'mean_diff',
            'sd_diff',
            'ci95_low',
            'ci95_high',
            'sim_ci95_low',
            'sim_ci95_high',
            'median_diff',
            'dz',
            'p_perm',
            'p_bonferroni',
            'n_negative',
            'n_positive',
            'loo_min',
            'loo_max',
            'loo_sign_flip',
        )
        if c in sub.columns
    ]
    return sub[cols].reset_index(drop=True)


def _compact_fe_table(fe_df: pd.DataFrame, families: tuple[str, ...]) -> pd.DataFrame:
    if fe_df.empty or 'family' not in fe_df.columns:
        return pd.DataFrame()
    sub = fe_df[fe_df['family'].isin(families)].copy()
    if sub.empty:
        return pd.DataFrame()
    cols = [
        c
        for c in (
            'family',
            'model_tag',
            'system_scope',
            'entity',
            'outcome',
            'predictor_col',
            'speed_col',
            'status',
            'reason',
            'n_obs',
            'n_subjects',
            'df_cluster',
            'family_size',
            'beta_emg',
            'se_emg',
            'ci95_low',
            'ci95_high',
            'sim_ci95_low',
            'sim_ci95_high',
            'p_emg',
            'p_bonferroni',
            'beta_speed',
            'p_speed',
            'vif_emg',
        )
        if c in sub.columns
    ]
    return sub[cols].reset_index(drop=True)


def _summarize_repeatability(rep_df: pd.DataFrame) -> pd.DataFrame:
    if rep_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (dom, ent, met), grp in rep_df.groupby(['domain', 'entity', 'metric'], sort=False):
        sds = pd.to_numeric(grp['within_condition_sd'], errors='coerce').to_numpy(dtype=float)
        sds_fin = sds[np.isfinite(sds)]
        cvs = pd.to_numeric(grp['within_condition_cv_pct'], errors='coerce').to_numpy(dtype=float)
        cvs_fin = cvs[np.isfinite(cvs)]
        comp3 = grp['complete_3_trials'].astype(bool).to_numpy()
        rows.append(
            dict(
                domain=str(dom),
                entity=str(ent),
                metric=str(met),
                n_subject_condition_cells=int(len(grp)),
                n_complete_3_trials=int(np.sum(comp3)),
                complete_3_rate_pct=float(100.0 * np.mean(comp3)) if len(comp3) else np.nan,
                median_within_cond_sd=float(np.median(sds_fin)) if len(sds_fin) else np.nan,
                mean_within_cond_sd=float(np.mean(sds_fin)) if len(sds_fin) else np.nan,
                median_within_cond_cv_pct=float(np.median(cvs_fin)) if len(cvs_fin) else np.nan,
            )
        )
    return pd.DataFrame(rows)


def _count_bonf_sig(df: pd.DataFrame, scope: str = 'All') -> int:
    if df.empty or 'p_bonferroni' not in df.columns:
        return 0
    sub = df[df['system_scope'] == scope] if 'system_scope' in df.columns else df
    p_b = pd.to_numeric(sub['p_bonferroni'], errors='coerce').to_numpy(dtype=float)
    return int(np.sum(np.isfinite(p_b) & (p_b < 0.05)))


class _LocalLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for attr_name, attr_val in attrs:
            if attr_name in ('src', 'href') and attr_val is not None:
                self.links.append(attr_val)


def _verify_html_local_links(html_path: Path, out_dir: Path) -> list[str]:
    parser = _LocalLinkParser()
    parser.feed(html_path.read_text(encoding='utf-8'))
    out_resolved = out_dir.resolve()
    verified: list[str] = []
    for raw_link in parser.links:
        link = raw_link.strip()
        if not link or link.startswith('#'):
            continue
        if any(link.startswith(scheme) for scheme in ('http://', 'https://', 'mailto:', 'data:')):
            raise ValueError(f'DISALLOWED_EXTERNAL_REPORT_LINK: {link}')
        clean_rel = link.split('#', 1)[0].split('?', 1)[0]
        target = (out_resolved / clean_rel).resolve()
        if out_resolved not in target.parents and target != out_resolved:
            raise ValueError(f'LINK_ESCAPES_OUT_DIR: {link}')
        if not target.is_file() or target.stat().st_size <= 1024:
            raise ValueError(f'BROKEN_OR_TOO_SMALL_LINKED_ASSET: {link}')
        verified.append(clean_rel)
    return verified


def generate_largeflick_report_and_figures(
    out_dir: Path | str,
    suite_results: dict[str, Any],
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate all 6 PNG+SVG figure pairs and Traditional Chinese REPORT.md / REPORT.html."""
    active_fonts = _configure_matplotlib()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_dir = out_path / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = dict(run_metadata or {})
    run_tag = str(meta.get('analysis_date') or meta.get('run_id') or meta.get('stage_tag') or 'PROVISIONAL_RUN')

    f1_df = _as_df(suite_results.get('f1_df'))
    f2_df = _as_df(suite_results.get('f2_df'))
    f3_df = _as_df(suite_results.get('f3_df'))
    k1_df = _as_df(suite_results.get('k1_df'))
    perf_df = _as_df(suite_results.get('perf_contrasts_df'))
    speed_eff_df = _as_df(suite_results.get('speed_efficiency_and_adj_df'))
    fe_models_df = _as_df(suite_results.get('fe_models_df'))
    fe_partials_df = _as_df(suite_results.get('fe_partials_df'))
    sec_df = _as_df(suite_results.get('secondary_appendix_df'))
    pairs_df = _as_df(suite_results.get('subject_paired_diffs_df'))
    concordance_df = _as_df(suite_results.get('joint_concordance_df'))
    rep_df = _as_df(suite_results.get('repeatability_sd_df'))
    sens_df = _as_df(suite_results.get('sensitivities_summary_df'))
    snr_df = _as_df(suite_results.get('snr_audit_df'))
    coverage_df = _as_df(suite_results.get('coverage_df'))
    cortex_order_df = _as_df(suite_results.get('cortex_order_audit_df'))

    png_paths: list[Path] = []
    svg_paths: list[Path] = []
    for p_png, p_svg in (
        _plot_fig01_performance_and_kinematics(fig_dir, perf_df, k1_df, pairs_df),
        _plot_fig02_f1_f2_forest(fig_dir, f1_df, f2_df),
        _plot_fig03_wrist_balance_and_speed_efficiency(fig_dir, f3_df, speed_eff_df, f1_df),
        _plot_fig04_within_subject_fe_partial(fig_dir, fe_models_df, fe_partials_df),
        _plot_fig05_concordance_and_vicon_phases(fig_dir, pairs_df, concordance_df, sec_df),
        _plot_fig06_snr_loo_and_order_diagnostics(fig_dir, snr_df, f1_df, f2_df, cortex_order_df),
    ):
        png_paths.append(p_png)
        svg_paths.append(p_svg)

    # Prepare structured presentation tables
    f1_all_tbl = _compact_paired_table(f1_df, 'All')
    f2_all_tbl = _compact_paired_table(f2_df, 'All')
    f3_all_tbl = _compact_paired_table(f3_df, None)
    k1_all_tbl = _compact_paired_table(k1_df, None)
    perf_all_tbl = _compact_paired_table(perf_df, None)

    speed_tbl_cols = [
        c
        for c in (
            'system_scope',
            'muscle',
            'contrast',
            'n_joint_pairs',
            'raw_dlog2_rms_mean',
            'raw_dmean_speed_mean',
            'eff_mean_diff',
            'eff_ci95_low',
            'eff_ci95_high',
            'eff_p_perm',
            'eff_p_bonferroni',
            'adj_mean_speed_intercept',
            'adj_mean_speed_ci95_low',
            'adj_mean_speed_ci95_high',
            'adj_mean_speed_p_t',
            'adj_p95_speed_intercept',
            'adj_p95_speed_p_t',
        )
        if c in speed_eff_df.columns
    ]
    speed_eff_tbl = (
        speed_eff_df[speed_eff_df['system_scope'] == 'All'][speed_tbl_cols].reset_index(drop=True)
        if (not speed_eff_df.empty and 'system_scope' in speed_eff_df.columns)
        else speed_eff_df
    )

    fe_primary_tbl = _compact_fe_table(fe_models_df, ('F4a_fe_score', 'F4b_fe_accuracy'))
    fe_sec_tbl = (
        _compact_fe_table(
            fe_models_df,
            tuple(
                f
                for f in fe_models_df['family'].unique().tolist()
                if f not in ('F4a_fe_score', 'F4b_fe_accuracy')
            ),
        )
        if (not fe_models_df.empty and 'family' in fe_models_df.columns)
        else pd.DataFrame()
    )

    concord_all_tbl = (
        concordance_df[concordance_df['system_scope'] == 'All'].reset_index(drop=True)
        if (not concordance_df.empty and 'system_scope' in concordance_df.columns)
        else concordance_df
    )
    phase_tbl = (
        sec_df[sec_df['family'] == 'SEC_vicon_phase_split'].reset_index(drop=True)
        if (not sec_df.empty and 'family' in sec_df.columns)
        else pd.DataFrame()
    )
    other_sec_tbl = (
        sec_df[sec_df['family'] != 'SEC_vicon_phase_split'].reset_index(drop=True)
        if (not sec_df.empty and 'family' in sec_df.columns)
        else pd.DataFrame()
    )
    rep_summary_tbl = _summarize_repeatability(rep_df)

    n_sig_f1 = _count_bonf_sig(f1_df)
    n_sig_f2 = _count_bonf_sig(f2_df)
    n_sig_f3 = _count_bonf_sig(f3_df)
    n_sig_k1 = _count_bonf_sig(k1_df)
    n_sig_f4a = _count_bonf_sig(
        fe_models_df[fe_models_df['family'] == 'F4a_fe_score'] if not fe_models_df.empty else pd.DataFrame()
    )
    n_sig_f4b = _count_bonf_sig(
        fe_models_df[fe_models_df['family'] == 'F4b_fe_accuracy'] if not fe_models_df.empty else pd.DataFrame()
    )

    # Render REPORT.md
    md_sections = [
        '# LargeFlick 20 秒 EMG × 表現 × 運動學生物力學深度分析報告',
        '',
        '> **【PROVISIONAL｜事後探索性生物力學再分析】**  ',
        '> 本報告依事前固定分析契約（`SPEC.md`）對 Vicon 與 Cortex 雙系統 LargeFlick 20.0 秒任務執行無量綱肌電、腕部穩定平衡、動態滑鼠運動學與受試者內重複量測模型分析。方法層狀態嚴格維持 **`PROVISIONAL`**，僅供生物力學機制生成與 Phase 2 確認性實驗設計參考，**嚴禁直接作為對外產品行銷實證、絕對 `%MVC` 省力宣稱或因果中介證明**。',
        '',
        f'- **執行識別標記**：`{run_tag}`',
        '- **事前鎖定多重比較家族規模（不可估絕不縮減分母）**：'
        f"`F1_distal_rms = {FAMILY_SIZES['F1_distal_rms']}`、"
        f"`F2_distal_p95env = {FAMILY_SIZES['F2_distal_p95env']}`、"
        f"`F3_wrist_balance = {FAMILY_SIZES['F3_wrist_balance']}`、"
        f"`K1_kinematics = {FAMILY_SIZES['K1_kinematics']}`、"
        f"`F4a_fe_score = {FAMILY_SIZES['F4a_fe_score']}`、"
        f"`F4b_fe_accuracy = {FAMILY_SIZES['F4b_fe_accuracy']}`。",
        f'- **Bonferroni 校正後 `p_bonferroni < 0.05` 項數摘要（All）**：'
        f'F1 = **{n_sig_f1}/18**｜F2 = **{n_sig_f2}/18**｜F3 = **{n_sig_f3}/6**｜'
        f'K1 = **{n_sig_k1}/9**｜F4a = **{n_sig_f4a}/6**｜F4b = **{n_sig_f4b}/6**。',
        '',
        '## 1. 樣本覆蓋、唯一鍵核驗與 8 肌群訊噪比（LOW_SNR_FLAG）事前分層',
        '',
        '- 唯一試次鍵強制驗證 `(subject, task, condition, capture_trial)` 無空值、無重複膨脹、且無任何受試者跨越 Vicon / Cortex 系統。',
        '- 正式 `%MVC` 分母未成立（`formal_usable = False`），全報告採用受試者內對數振幅比與跨通道固定增益精確抵消之平衡偏移，**絕不使用 `%MVC` 單位**。',
        '',
        '### 1.1 跨系統試次與通道覆蓋表',
        '',
        _df_to_markdown(coverage_df),
        '',
        '### 1.2 八條肌群 LOW_SNR_FLAG 診斷（遠端 6 主力肌 vs 近端 2 附錄肌）',
        '',
        _df_to_markdown(snr_df),
        '',
        '## 2. 任務表現參考對比與動態滑鼠運動學主家族 K1（m = 9）',
        '',
        '- LargeFlick 為短時 20 秒雙階段（大位移彈道甩槍 + 拮抗急停微調）瞄準任務；首先檢核條件 `B` 相對於 `I / DA / HS` 是否存在放慢甩槍速度或延長低速停留之速度—準確性取捨。',
        '',
        f'![{FIGURE_SPECS[0][1]}](figures/{FIGURE_SPECS[0][0]}.png)',
        '',
        '### 2.1 任務表現參考對比（Score / accuracy / hittcount, B - C）',
        '',
        _df_to_markdown(perf_all_tbl),
        '',
        '### 2.2 動態運動學主家族 K1（mean_speed / peak_speed_p95 / low_speed_fraction_50, Bonferroni × 9）',
        '',
        _df_to_markdown(k1_all_tbl),
        '',
        '## 3. 主分析家族 F1（全窗有效 Δlog2_RMS, m = 18）與 F2（50 ms 爆發峰值 Δlog2_P95env, m = 18）',
        '',
        '- **符號約定**：`Δlog2(B / C) < 0`（負值）代表滑鼠條件 `B` 之全窗有效活化振幅或 `50 ms` 純淨滑動包絡第 95 分位爆發峰值低於對照條件 `C`。',
        '',
        f'![{FIGURE_SPECS[1][1]}](figures/{FIGURE_SPECS[1][0]}.png)',
        '',
        '### 3.1 主家族 F1：遠端 6 主力肌 Δlog2_RMS（All, Bonferroni × 18）',
        '',
        _df_to_markdown(f1_all_tbl),
        '',
        '### 3.2 主家族 F2：遠端 6 主力肌 Δlog2_P95env（All, Bonferroni × 18）',
        '',
        _df_to_markdown(f2_all_tbl),
        '',
        '## 4. 主分析家族 F3 腕部穩定平衡比（m = 6）與速度正規化／速度協變量回歸校正',
        '',
        '- `ext_flex_balance`（背側伸腕幾何平均相對掌側屈腕 `FCR`）與 `rad_uln_balance`（橈偏 `ECR` 相對尺偏 `ECU`）僅於所需肌群同試次同時有效時計算；條件間對數比值差完全消去未知固定通道增益 $g_m$。',
        '- 同步列出單位速度肌電代價 `Δlog2(RMS / mean_speed)` 與回歸校正截距 $\\hat{\\alpha}$（評估於 `Δmean_speed = 0` 及 `Δpeak_speed_p95 = 0`）。',
        '',
        f'![{FIGURE_SPECS[2][1]}](figures/{FIGURE_SPECS[2][0]}.png)',
        '',
        '### 4.1 主家族 F3：跨通道增益抵消之腕部穩定平衡比（All / Vicon / Cortex, Bonferroni × 6）',
        '',
        _df_to_markdown(f3_all_tbl),
        '',
        '### 4.2 單位速度神經肌肉代價與速度協變量校正截距（All）',
        '',
        _df_to_markdown(speed_eff_tbl),
        '',
        '## 5. 試次層級受試者內重複量測模型 F4a（Score, m = 6）與 F4b（accuracy, m = 6）',
        '',
        '- 採用受試者固定截距 + 受試者人內置中（精確消去個人電極增益與欠缺之 `%MVC` 分母）+ 滑鼠條件指標（`B` 為參考）+ 人內動態甩槍速度協變量，搭配小樣本修正 `CR1` 群聚共變異數與 `t(G - 1)` 推論。',
        '- 群聚數門檻強制要求 `G >= 6`；因此 `Cortex` 單獨分層（`G = 4 < 6`）依規格記錄為 `NOT_ESTIMABLE`（且固定家族規模 `m = 6` 不縮減）。',
        '',
        f'![{FIGURE_SPECS[3][1]}](figures/{FIGURE_SPECS[3][0]}.png)',
        '',
        '### 5.1 主模型 F4a（Score）與 F4b（accuracy）彙整表',
        '',
        _df_to_markdown(fe_primary_tbl),
        '',
        '### 5.2 次要端點（hittcount）、爆發包絡、腕部平衡、近端肌與速度敏感度 FE 模型',
        '',
        _df_to_markdown(fe_sec_tbl),
        '',
        '## 6. 受試者層級聯合吻合度（描述性非因果）與 Vicon 同源 C3D 相位切割附錄',
        '',
        '- 個體條件差四象限與相關係數嚴格標註為 `DESCRIPTIVE_NON_CAUSAL`，僅檢視同一位選手在 `B - C` 的肌電／速度變化與命中率／分數變化是否同向吻合，**絕不宣稱統計中介或因果路徑**。',
        '- 毫秒級高速彈道推進期（`flick`）與低速急停微調期（`settle`）相位切割嚴格限定於共用硬體時鐘之 **Vicon 同源 C3D**。',
        '',
        f'![{FIGURE_SPECS[4][1]}](figures/{FIGURE_SPECS[4][0]}.png)',
        '',
        '### 6.1 受試者層級聯合吻合度表（All, DESCRIPTIVE_NON_CAUSAL）',
        '',
        _df_to_markdown(concord_all_tbl),
        '',
        '### 6.2 Vicon 同源 C3D 高速甩槍期 vs 低速急停微調期相位對比附錄',
        '',
        _df_to_markdown(phase_tbl),
        '',
        '## 7. 七項事前鎖定固定敏感度分析與試次重複性（Repeatability SD）',
        '',
        f'![{FIGURE_SPECS[5][1]}](figures/{FIGURE_SPECS[5][0]}.png)',
        '',
        '### 7.1 條件內跨重複試次變異度（Repeatability SD, ddof = 1）與滿 3 試次完整率',
        '',
        _df_to_markdown(rep_summary_tbl),
        '',
        '### 7.2 七項事前固定敏感度總表（雙系統分層 / LOO / 無陷波 / 排除低訊噪 / 滿 3 試次 / 速度校正 / Cortex 順序洗滌）',
        '',
        _df_to_markdown(sens_df, max_rows=140),
        '',
        '## 8. 施測順序治理（研究者規劃順位 vs Vicon ORDER_UNVERIFIED vs Cortex .hpf 物理時間戳）',
        '',
        '- **Vicon 系統**：C3D 檔案系統時間僅反映事後匯出時間，數位檔頭無法獨立驗證現場施測順序是否偏離規劃表，依治理規範明確標記為 **`ORDER_UNVERIFIED`**。',
        '- **Cortex 系統**：解析原生 `.hpf` XML `RecordingDate`（支援斜線日期與 7 位小數秒正規化至微秒），逐一檢核實際物理施測順序、跨條件洗滌休息 `< 60 s` 旗標、未選入重錄檔與觸發敏感度試次。',
        '',
        _df_to_markdown(cortex_order_df),
        '',
        '## 9. 次要生物力學附錄（近端肌群、遠近端分工偏移、爆發—基底比與輔助指標）',
        '',
        _df_to_markdown(other_sec_tbl),
        '',
        '## 10. 資料治理與對外行銷實證紅線（PROVISIONAL Marketing Red Lines）',
        '',
        '1. **探索性再分析定位（`PROVISIONAL`）**：本研究為 $N \\le 12$ 既有職業選手資料之事後探索性生物力學再分析；工程驗收與封存重算通過不構成確認性臨床或可逕行對外發布之產品行銷實證。',
        '2. **嚴禁 `%MVC` 宣稱**：因正式 `%MVC` 正規化分母未成立（`formal_usable = False`），任何對數倍率差或平衡偏移嚴禁轉寫為「省力 X% MVC」或跨肌群絕對共收縮百分比。',
        '3. **嚴禁反推開槍分母與每秒擊殺率**：缺逐發開槍紀錄與實際計分起迄暴露時間，禁止由四捨五入 `accuracy` 反推總開槍數，亦禁止將 `20.0 s` 擷取窗當成計分分母計算每秒擊殺率。',
        '4. **嚴禁因果中介宣稱**：試次層級 `FE + CR1` 斜率與受試者層級四象限吻合度僅描述受試者內共變與方向吻合（`DESCRIPTIVE_NON_CAUSAL`），不得宣稱「因肌電下降故導致分數／命中率提升」。',
        '5. **跨系統同步與順序限制**：Vicon 個體試次數位施測時間戳未驗證（`ORDER_UNVERIFIED`），Cortex 無跨模態硬體延遲／漂移紀錄；所有發現僅作為 Phase 2 預先註冊、平衡隨機化與硬體同步確認性實驗之設計依據。',
        '',
    ]
    md_text = '\n'.join(md_sections)

    # Render REPORT.html
    def _fig_block(idx: int) -> str:
        stem, caption = FIGURE_SPECS[idx]
        s_esc = html.escape(stem)
        c_esc = html.escape(caption)
        return (
            f'<figure>'
            f'<a href="figures/{s_esc}.svg">'
            f'<img loading="lazy" src="figures/{s_esc}.png" alt="{c_esc}">'
            f'</a>'
            f'<figcaption>{c_esc}（點擊圖片開啟向量 SVG；PNG 解析度 220 dpi）</figcaption>'
            f'</figure>'
        )

    css = (
        'body{font-family:"Microsoft JhengHei","Microsoft YaHei","SimHei",sans-serif;'
        'max-width:1400px;margin:28px auto;padding:0 24px;color:#111827;line-height:1.72;background:#ffffff}'
        'h1{font-size:27px;margin-bottom:8px;color:#0f172a}'
        'h2{border-bottom:2px solid #cbd5e1;padding-top:22px;margin-top:28px;color:#1e293b}'
        'h3{color:#334155;margin-top:18px}'
        '.provisional{border-left:6px solid #d97706;background:#fffbeb;padding:16px 22px;margin:18px 0}'
        '.redline{border-left:6px solid #b91c1c;background:#fef2f2;padding:16px 22px;margin:18px 0}'
        '.kpi{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}'
        '.kpi span{background:#f1f5f9;border:1px solid #cbd5e1;padding:6px 12px;border-radius:4px;font-size:13.5px}'
        '.scroll{overflow-x:auto;margin:12px 0;border:1px solid #e2e8f0}'
        'table{border-collapse:collapse;font-size:12.8px;width:100%}'
        'th,td{border-bottom:1px solid #e2e8f0;padding:7px 10px;text-align:left;white-space:nowrap}'
        'th{background:#f8fafc;font-weight:600;color:#0f172a}'
        'img{max-width:100%;height:auto;border:1px solid #cbd5e1;background:#fff}'
        'figure{margin:22px 0}'
        'figcaption{font-size:13px;color:#475569;margin-top:6px}'
        'details{margin:14px 0}summary{cursor:pointer;font-weight:600;padding:9px 14px;background:#f1f5f9;border:1px solid #cbd5e1}'
        '.muted{color:#64748b;font-style:italic}'
        'nav{background:#f1f5f9;padding:12px 16px;margin:16px 0;border-radius:4px}'
        'nav a{margin-right:14px;color:#0369a1;text-decoration:none;font-weight:600}'
    )

    html_parts = [
        '<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>LargeFlick 20 秒 EMG × 表現 × 運動學生物力學分析報告（PROVISIONAL）</title>',
        f'<style>{css}</style></head><body>',
        '<h1>LargeFlick 20 秒 EMG × 表現 × 運動學生物力學深度分析報告</h1>',
        f'<p>執行識別標記：<code>{html.escape(run_tag)}</code>｜繪圖字型鏈：<code>{html.escape(", ".join(active_fonts))}</code></p>',
        '<div class="provisional"><strong>治理狀態：PROVISIONAL（事後探索性生物力學再分析）</strong>'
        '<p>本分析嚴格遵循事前鎖定規格（SPEC.md），涵蓋雙系統（Vicon + Cortex）無量綱肌電活化、跨通道增益抵消腕部穩定平衡、'
        '三層速度—準確性取捨排查與受試者內 FE + CR1 / t(G-1) 重複量測模型。所有發現僅供生物力學機制探討與 Phase 2 確認性實驗設計，'
        '<strong>嚴禁直接宣稱為對外產品行銷實證、%MVC 省力百分比或因果中介證明</strong>。</p></div>',
        '<div class="kpi">'
        f'<span>F1 全窗 RMS (m=18): <strong>{n_sig_f1}/18</strong> p_bonf&lt;0.05</span>'
        f'<span>F2 50ms 爆發 P95 (m=18): <strong>{n_sig_f2}/18</strong> p_bonf&lt;0.05</span>'
        f'<span>F3 腕部平衡比 (m=6): <strong>{n_sig_f3}/6</strong> p_bonf&lt;0.05</span>'
        f'<span>K1 動態運動學 (m=9): <strong>{n_sig_k1}/9</strong> p_bonf&lt;0.05</span>'
        f'<span>F4a 人內 Score (m=6): <strong>{n_sig_f4a}/6</strong> p_bonf&lt;0.05</span>'
        f'<span>F4b 人內 accuracy (m=6): <strong>{n_sig_f4b}/6</strong> p_bonf&lt;0.05</span>'
        '</div>',
        '<nav>'
        '<a href="#sec1">1. 覆蓋與訊噪分層</a>'
        '<a href="#sec2">2. 表現與運動學 K1</a>'
        '<a href="#sec3">3. 主家族 F1/F2</a>'
        '<a href="#sec4">4. 腕部平衡 F3 與速度校正</a>'
        '<a href="#sec5">5. 人內 FE+CR1 模型 F4</a>'
        '<a href="#sec6">6. 個體吻合與 Vicon 相位</a>'
        '<a href="#sec7">7. 七項固定敏感度</a>'
        '<a href="#sec8">8. 施測順序治理</a>'
        '<a href="#sec9">9. 次要附錄</a>'
        '<a href="#sec10">10. 行銷實證紅線</a>'
        '</nav>',
        '<section id="sec1"><h2>1. 樣本覆蓋、唯一鍵核驗與 8 肌群訊噪比（LOW_SNR_FLAG）事前分層</h2>',
        '<h3>1.1 跨系統試次與通道覆蓋表</h3>',
        _df_to_html(coverage_df),
        '<h3>1.2 八條肌群 LOW_SNR_FLAG 診斷（遠端 6 主力肌 vs 近端 2 附錄肌）</h3>',
        _df_to_html(snr_df),
        '</section>',
        '<section id="sec2"><h2>2. 任務表現參考對比與動態滑鼠運動學主家族 K1（m = 9）</h2>',
        _fig_block(0),
        '<h3>2.1 任務表現參考對比（Score / accuracy / hittcount, B - C）</h3>',
        _df_to_html(perf_all_tbl),
        '<h3>2.2 動態運動學主家族 K1（Bonferroni × 9）</h3>',
        _df_to_html(k1_all_tbl),
        '</section>',
        '<section id="sec3"><h2>3. 主分析家族 F1（全窗有效 Δlog2_RMS, m = 18）與 F2（50 ms 爆發峰值 Δlog2_P95env, m = 18）</h2>',
        '<p><strong>方向約定：</strong><code>Δlog2(B / C) &lt; 0</code> 表示條件 B 之肌電振幅或 50 ms 爆發包絡峰值低於對照條件 C；固定家族規模 <code>m = 18</code> 絕不因缺值縮減。</p>',
        _fig_block(1),
        '<h3>3.1 主家族 F1：遠端 6 主力肌 Δlog2_RMS（All, Bonferroni × 18）</h3>',
        _df_to_html(f1_all_tbl),
        '<h3>3.2 主家族 F2：遠端 6 主力肌 Δlog2_P95env（All, Bonferroni × 18）</h3>',
        _df_to_html(f2_all_tbl),
        '</section>',
        '<section id="sec4"><h2>4. 主分析家族 F3 腕部穩定平衡比（m = 6）與速度正規化／速度協變量回歸校正</h2>',
        _fig_block(2),
        '<h3>4.1 主家族 F3：跨通道固定增益精確抵消之腕部穩定平衡比（Bonferroni × 6）</h3>',
        _df_to_html(f3_all_tbl),
        '<h3>4.2 單位速度神經肌肉代價 Δlog2(RMS/speed) 與速度回歸校正截距（Δspeed = 0）</h3>',
        _df_to_html(speed_eff_tbl),
        '</section>',
        '<section id="sec5"><h2>5. 試次層級受試者內重複量測模型 F4a（Score, m = 6）與 F4b（accuracy, m = 6）</h2>',
        '<p>採用受試者固定效應 + 人內置中 + 條件指標（B 參考）+ 動態速度協變量 + CR1 群聚穩健標準誤 / <code>t(G - 1)</code>；群聚數 <code>G &lt; 6</code>（如 Cortex <code>G = 4</code>）依規格強制標記 <code>NOT_ESTIMABLE</code>。</p>',
        _fig_block(3),
        '<h3>5.1 主模型 F4a（Score）與 F4b（accuracy）</h3>',
        _df_to_html(fe_primary_tbl),
        '<details><summary>5.2 次要端點（hittcount）、P95 包絡、腕部平衡、近端肌與速度敏感度 FE 模型</summary>',
        _df_to_html(fe_sec_tbl),
        '</details></section>',
        '<section id="sec6"><h2>6. 受試者層級聯合吻合度（DESCRIPTIVE_NON_CAUSAL）與 Vicon 同源 C3D 相位切割附錄</h2>',
        _fig_block(4),
        '<h3>6.1 受試者層級聯合吻合度（嚴守描述性非因果）</h3>',
        _df_to_html(concord_all_tbl),
        '<h3>6.2 Vicon 同源 C3D 高速彈道甩槍期（Flick）vs 低速急停微調期（Settle）附錄</h3>',
        _df_to_html(phase_tbl),
        '</section>',
        '<section id="sec7"><h2>7. 七項事前鎖定固定敏感度分析與試次重複性（Repeatability SD）</h2>',
        _fig_block(5),
        '<h3>7.1 條件內跨重複試次標準差（ddof = 1）與滿 3 試次完整率</h3>',
        _df_to_html(rep_summary_tbl),
        '<details open><summary>7.2 七項固定敏感度完整對照表（All/Vicon/Cortex、LOO、無陷波、排除 LOW_SNR、滿 3 試次、Δspeed=0 校正、Cortex 順序洗滌）</summary>',
        _df_to_html(sens_df, max_rows=300),
        '</details></section>',
        '<section id="sec8"><h2>8. 施測順序治理（研究者規劃順位 vs Vicon ORDER_UNVERIFIED vs Cortex .hpf 物理時間戳）</h2>',
        '<p><strong>Vicon：</strong>C3D 匯出時間不可作為施測時間戳，並列規劃表與 <code>ORDER_UNVERIFIED</code> 標記。<br>'
        '<strong>Cortex：</strong>依據 <code>.hpf</code> 7 位小數秒 <code>RecordingDate</code> 物理時間戳稽核跨條件洗滌休息（&lt; 60 s 警戒）與同資料夾重錄檔。</p>',
        _df_to_html(cortex_order_df),
        '</section>',
        '<section id="sec9"><h2>9. 次要生物力學附錄（近端 2 肌、遠近端分工偏移、Burst-Tonic Ratio、P90/iEMG 與多門檻低速占比）</h2>',
        '<details><summary>展開次要生物力學附錄完整表格</summary>',
        _df_to_html(other_sec_tbl, max_rows=250),
        '</details></section>',
        '<section id="sec10"><h2>10. 資料治理與對外行銷實證紅線（PROVISIONAL Marketing Red Lines）</h2>',
        '<div class="redline"><ul>'
        '<li><strong>探索性定位（PROVISIONAL）：</strong>本報告為 N &le; 12 事後探索性生物力學再分析，不得逕行作為確認性臨床或對外產品行銷實證。</li>'
        '<li><strong>嚴禁 %MVC 省力宣稱：</strong>正式 %MVC 分母未成立（<code>formal_usable = False</code>），禁止將無量綱對數比轉寫為絕對 %MVC 百分比。</li>'
        '<li><strong>嚴禁反推開槍分母與每秒擊殺率：</strong>缺少原始開槍數與計分起迄時長，禁止由四捨五入命中率反推開槍數或將 20.0 秒窗當作計分時間分母。</li>'
        '<li><strong>嚴禁因果中介宣稱：</strong>試次 FE 斜率與個體四象限吻合度僅屬描述性共變（<code>DESCRIPTIVE_NON_CAUSAL</code>），不構成因果中介證明。</li>'
        '<li><strong>順序與跨模態同步限制：</strong>Vicon 施測順序數位時間戳為 <code>ORDER_UNVERIFIED</code>，Cortex 無硬體觸發延遲／漂移紀錄；結果僅供 Phase 2 預先註冊確認性實驗設計。</li>'
        '</ul></div></section>',
        '</body></html>',
    ]
    html_text = ''.join(html_parts)

    report_md_path = out_path / 'REPORT.md'
    report_html_path = out_path / 'REPORT.html'
    report_md_path.write_text(md_text, encoding='utf-8')
    report_html_path.write_text(html_text, encoding='utf-8')

    # Strict size (> 1024 bytes) and HTML local link resolution verification
    for fig_file in [*png_paths, *svg_paths]:
        if not fig_file.is_file() or fig_file.stat().st_size <= 1024:
            raise ValueError(f'INVALID_OR_TOO_SMALL_FIGURE: {fig_file}')
    for doc_file in (report_md_path, report_html_path):
        if not doc_file.is_file() or doc_file.stat().st_size <= 1024:
            raise ValueError(f'INVALID_OR_TOO_SMALL_REPORT: {doc_file}')

    verified_links = _verify_html_local_links(report_html_path, out_path)

    return dict(
        out_dir=str(out_path),
        report_md=str(report_md_path),
        report_html=str(report_html_path),
        figures_png=[str(p) for p in png_paths],
        figures_svg=[str(p) for p in svg_paths],
        figures_rel=[p.relative_to(out_path).as_posix() for p in [*png_paths, *svg_paths]],
        verified_html_links=verified_links,
        active_fonts=active_fonts,
    )
