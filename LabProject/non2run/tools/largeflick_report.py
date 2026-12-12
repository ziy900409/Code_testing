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
import json
import os
from pathlib import Path
import re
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
from scipy import signal as scipy_signal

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
from largeflick_signal import SPEC_PARAMS  # noqa: E402

try:
    import emg_cohort  # noqa: E402
except ImportError:  # pragma: no cover - fallback when imported as tools.largeflick_report
    from tools import emg_cohort  # type: ignore[no-redef]  # noqa: E402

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

# SPEC §2.2 short-washout threshold (same value as `largeflick_run.SHORT_WASHOUT_THRESHOLD_S`;
# not imported from there because largeflick_run imports this module).
SHORT_WASHOUT_THRESHOLD_S: float = 60.0

FIGURE_SPECS: tuple[tuple[str, str], ...] = (
    (
        'fig01_performance_and_kinematics_contrasts',
        '圖 1：上排為任務表現參考對比（Score / accuracy / hittcount；參考／事後探索，不作決策；'
        f'點上 p_b 標示 ad hoc 家族 m）；下排為動態滑鼠運動學主家族 K1（p_b = 精確 sign-flip p × {FAMILY_SIZES["K1_kinematics"]}）。'
        '彩色點為 Vicon / Cortex 個體 B − C 配對差；黑點與誤差線為 All 均值 ± 未校正 paired-t 95% CI（僅描述）',
    ),
    (
        'fig02_f1_rms_and_f2_burst_forest',
        f'圖 2：遠端 6 主力肌主家族 F1（全窗 Δlog2_RMS, m = {FAMILY_SIZES["F1_distal_rms"]}）與 F2'
        f'（50 ms 爆發峰值 Δlog2_P95env, m = {FAMILY_SIZES["F2_distal_p95env"]}）'
        '配對森林圖（All 範圍）。粗線為未校正 paired-t 95% CI（僅描述，不作決策）；細線為同時 Bonferroni 95% CI'
        '（決策層級區間）；判定規則為 p_b = 精確 sign-flip p × m < 0.05，同時 Bonferroni CI 以 t 分布建構，'
        '與 p_b 不一致時以 p_b 為準',
    ),
    (
        'fig03_f3_wrist_balance_and_speed_efficiency',
        f'圖 3：左為主家族 F3 腕部穩定平衡比（m = {FAMILY_SIZES["F3_wrist_balance"]}）：'
        'All 列顯示未校正 paired-t 95% CI（粗線）與同時 Bonferroni 95% CI'
        '（細線）；Vicon / Cortex 列僅顯示未校正 paired-t 95% CI（S1 方向一致性，不作決策）。右為三層速度取捨排查'
        '（All, B − HS；均不作決策）：未校正 Δlog2_RMS 與單位速度代價為 paired-t 95% CI，速度回歸校正截距為 OLS t(n − 2) 95% CI',
    ),
    (
        'fig04_f4_within_subject_fe_partial',
        f'圖 4：試次層級人內重複量測模型 F4a（Score, m = {FAMILY_SIZES["F4a_fe_score"]}）與 F4b'
        f'（accuracy, m = {FAMILY_SIZES["F4b_fe_accuracy"]}）部分迴歸圖（All；控制個人固定效應、'
        '條件與動態甩槍速度）；決策依 p_b = CR1 t(G − 1) p × m < 0.05',
    ),
    (
        'fig05_joint_concordance_and_vicon_phases',
        '圖 5：A 為 Δaccuracy(B − HS) 對遠端 6 肌 Δlog2_RMS 等權平均之散佈（描述性合成指標，SPEC 未定義；四象限人數）；'
        'B 為 Δaccuracy 對 Δmean_speed（參考／事後探索，不作決策）；C 為 Vicon 相位附錄（描述）。'
        '全圖 DESCRIPTIVE_NON_CAUSAL，不作因果或中介解讀',
    ),
    (
        'fig06_snr_loo_and_order_diagnostics',
        '圖 6：8 肌群 LOW_SNR_FLAG 遠近端分層診斷、B − HS 逐人留一（LOO）均值差範圍（非 CI）與 Cortex .hpf 物理時間戳洗滌休息檢核',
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
    fig = Figure(figsize=(14.6, 8.9))
    gs = GridSpec(
        2, 3, figure=fig, left=0.07, right=0.98, top=0.855, bottom=0.08, wspace=0.28, hspace=0.36
    )

    panel_specs = (
        (0, 0, perf_df, 'PERF_reference', 'Score', '參考（不作決策）：ΔScore (B - C)', 'ΔScore (分)'),
        (0, 1, perf_df, 'PERF_reference', 'accuracy', '參考（不作決策）：Δaccuracy (B - C)', 'Δaccuracy (百分點 %)'),
        (0, 2, perf_df, 'PERF_reference', 'hittcount', '參考（不作決策）：Δhittcount (B - C)', 'Δhittcount (次)'),
        (1, 0, k1_df, 'K1_kinematics', 'mean_speed_mm_s', 'K1 主家族：Δmean_speed (B - C)', 'Δmean_speed (mm/s)'),
        (1, 1, k1_df, 'K1_kinematics', 'peak_speed_p95_mm_s', 'K1 主家族：Δpeak_speed_p95 (B - C)', 'Δpeak_speed_p95 (mm/s)'),
        (1, 2, k1_df, 'K1_kinematics', 'low_speed_fraction_50', 'K1 主家族：Δlow_speed_50 (B - C)', 'Δlow_speed_fraction (<50 mm/s)'),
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
                try:
                    m_fam = int(row.get('family_size'))
                except (TypeError, ValueError):
                    m_fam = 0
                m_txt = f'm={m_fam}' if m_fam > 0 else 'm=?'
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
                    f'n={n_val}\np_b({m_txt})={_fmt_p(p_bonf)}',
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
        Line2D([0], [0], marker='o', color='#111827', lw=1.8, markersize=6.5, label='All 均值 ± 未校正 paired-t 95% CI（描述）'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.935))
    k1_m = FAMILY_SIZES['K1_kinematics']
    fig.suptitle(
        'LargeFlick 20 秒（PROVISIONAL）\n'
        '上排：任務表現參考對比（參考／事後探索，不作決策；p_b 為 ad hoc 家族 m 標於各點）｜'
        f'下排：K1 動態運動學主家族（p_b = 精確 sign-flip p x {k1_m}）',
        fontsize=11.6,
        fontweight='bold',
        y=0.995,
    )
    return _save_figure_pair(fig, fig_dir, 'fig01_performance_and_kinematics_contrasts')


def _plot_fig02_f1_f2_forest(
    fig_dir: Path,
    f1_df: pd.DataFrame,
    f2_df: pd.DataFrame,
) -> tuple[Path, Path]:
    fig = Figure(figsize=(14.8, 7.9))
    gs = GridSpec(
        1, 2, figure=fig, left=0.14, right=0.98, top=0.80, bottom=0.11, wspace=0.16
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
                f'主家族 F1：全窗有效活化 Δlog2_RMS (B - C, m = {FAMILY_SIZES["F1_distal_rms"]})',
                'Δlog2(RMS_B / RMS_C)\n負值 (< 0) = B 全窗有效振幅較低',
            ),
            (
                ax_f2,
                f2_df,
                f'主家族 F2：50 ms 爆發包絡峰值 Δlog2_P95env (B - C, m = {FAMILY_SIZES["F2_distal_p95env"]})',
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
        ax.axvline(0.0, color='#6b7280', ls='--', lw=1.0, zorder=2)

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
        Line2D([0], [0], color='#4b5563', lw=2.2, label='粗線 = 未校正 paired-t 95% CI（僅描述，不作決策）'),
        Line2D(
            [0], [0], color='#4b5563', lw=1.0, alpha=0.55,
            label=f"細延伸線 = 同時 Bonferroni 95% CI（m={FAMILY_SIZES['F1_distal_rms']}，決策層級區間）",
        ),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.54, 0.94))
    fig.suptitle(
        'LargeFlick 20 秒遠端主力肌群配對森林圖：F1 全窗有效 RMS 與 F2 50 ms 彈道爆發峰值（All；PROVISIONAL）\n'
        f"決策：p_b = 精確 sign-flip p x m（m={FAMILY_SIZES['F1_distal_rms']}）< 0.05；"
        '決策層級區間為同時 Bonferroni CI（與 p_b 不一致時以 p_b 為準）；未校正 CI 僅描述',
        fontsize=11.8,
        fontweight='bold',
        y=0.995,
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
    f3_m = FAMILY_SIZES['F3_wrist_balance']
    ax_bal.set_title(f'主家族 F3：跨通道固定增益抵消之腕部穩定平衡比 (m = {f3_m})', fontweight='bold')
    ax_bal.set_xlabel('ΔBalance (B - C, log2 比值差；未知固定電極增益精確抵消)')
    ax_bal.grid(axis='x', alpha=0.22)
    bal_labels = {
        'All': f'All（決策範圍）：粗線 = 未校正 paired-t 95% CI；細線 = 同時 Bonferroni 95% CI (m={f3_m})',
        'Vicon': 'Vicon（S1 方向一致性，不作決策）：未校正 paired-t 95% CI',
        'Cortex': 'Cortex（S1 方向一致性，不作決策）：未校正 paired-t 95% CI',
    }
    bal_handles = [
        Line2D(
            [0], [0], marker=SYSTEM_MARKERS[s], color=SYSTEM_COLORS[s], lw=1.6, markersize=5.5,
            label=bal_labels.get(s, s),
        )
        for s in SYSTEM_SCOPES
    ]
    ax_bal.legend(
        handles=bal_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.13),
        ncol=1,
        frameon=False,
        fontsize=8.0,
    )

    # Right: Raw Δlog2_RMS vs Speed-Efficiency Δlog2(RMS/speed) vs OLS Speed-Adjusted (Δspeed=0) for B - HS (and B - I / B - DA summary)
    muscles = list(PRIMARY_MUSCLES)
    est_offsets = (-0.22, 0.0, 0.22)
    est_styles = (
        ('未校正 Δlog2_RMS (B - HS) ± 未校正 paired-t 95% CI（F1 All）', '#374151', 'o'),
        ('單位速度代價 Δlog2(RMS/speed) (B - HS) ± 未校正 paired-t 95% CI', '#0072B2', 's'),
        ('速度回歸校正截距（Δmean_speed = 0, B - HS）± OLS 截距 t(n-2) 95% CI', '#D55E00', 'D'),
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
    ax_eff.axvline(0.0, color='#6b7280', ls='--', lw=1.0)
    for m_idx in range(len(muscles) - 1):
        ax_eff.axhline(m_idx + 0.5, color='#e5e7eb', lw=0.8)
    ax_eff.set_yticks(range(len(muscles)), [MUSCLE_SHORT.get(m, m) for m in muscles])
    ax_eff.invert_yaxis()
    ax_eff.set_title('三層速度取捨排查（All, B - HS；均不作決策）', fontweight='bold')
    ax_eff.set_xlabel(
        'B - HS 之 log2 差值（三種估計量見圖例；< 0 僅表示該估計量下 B 較低，\n'
        '只有 Δmean_speed = 0 校正截距是在相同速度基準下之比較）'
    )
    ax_eff.grid(axis='x', alpha=0.22)
    eff_handles = [
        Line2D([0], [0], marker=mk, color=col, lw=1.6, markersize=5.5, label=lbl)
        for lbl, col, mk in est_styles
    ]
    ax_eff.legend(
        handles=eff_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.20),
        ncol=1,
        frameon=False,
        fontsize=8.0,
    )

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
    fig = Figure(figsize=(17.8, 7.6))
    gs = GridSpec(
        2, 6, figure=fig, left=0.055, right=0.985, top=0.82, bottom=0.10, wspace=0.26, hspace=0.40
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
                # Annotation sits just above the axes so that it never covers data points.
                ax.text(
                    0.5,
                    1.015,
                    f'beta_W={_fmt_num(beta_w, 2, signed=True)}, '
                    f'p_b(m={FAMILY_SIZES.get(fam_code, 0)})={_fmt_p(p_bonf)}',
                    transform=ax.transAxes,
                    ha='center',
                    va='bottom',
                    fontsize=7.4,
                    color='#111827',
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
                ax.set_title(_muscle_label(muscle), fontweight='bold', fontsize=9.4, pad=15)
            if r_idx == 1:
                ax.set_xlabel('log2(RMS)_partial', fontsize=8.3)
            if m_idx == 0:
                ax.set_ylabel(y_lbl, fontsize=8.6)
            ax.grid(alpha=0.18)

    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=CONDITION_COLORS[c], markersize=6, label=f'條件 {c}')
        for c in CONDITIONS
    ] + [
        Line2D([0], [0], color='#b91c1c', lw=1.8, label='FE + CR1 部分迴歸斜率 beta_W（All；決策依 p_b = CR1 t(G-1) p x m）'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.935))
    fig.suptitle(
        f"LargeFlick 20 秒試次層級人內重複量測模型 F4a（Score, m={FAMILY_SIZES['F4a_fe_score']}）"
        f"與 F4b（accuracy, m={FAMILY_SIZES['F4b_fe_accuracy']}）：控制受試者 FE、滑鼠條件與平均速度（All；PROVISIONAL）",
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
    fig = Figure(figsize=(15.4, 6.5))
    gs = GridSpec(
        1, 3, figure=fig, left=0.06, right=0.98, top=0.85, bottom=0.21, wspace=0.28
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
        q_np = int(np.sum((xa < 0.0) & (ya > 0.0)))
        q_pp = int(np.sum((xa > 0.0) & (ya > 0.0)))
        q_nn = int(np.sum((xa < 0.0) & (ya < 0.0)))
        q_pn = int(np.sum((xa > 0.0) & (ya < 0.0)))
        # Annotation sits below the axes so that it never covers data points.
        ax_emg_acc.text(
            0.5,
            -0.17,
            f'四象限人數：x<0, y>0: {q_np}/{len(xa)}｜x>0, y>0: {q_pp}/{len(xa)}｜'
            f'x<0, y<0: {q_nn}/{len(xa)}｜x>0, y<0: {q_pn}/{len(xa)}\n'
            '描述性合成指標（SPEC 未定義）；DESCRIPTIVE_NON_CAUSAL',
            transform=ax_emg_acc.transAxes,
            ha='center',
            va='top',
            fontsize=7.6,
            color='#374151',
            bbox=dict(facecolor='white', edgecolor='#d1d5db', alpha=0.90, pad=2.0),
        )
    else:
        ax_emg_acc.set_xlim(-0.5, 0.5)
        ax_emg_acc.set_ylim(-5.0, 5.0)
    ax_emg_acc.axhline(0.0, color='#374151', ls='--', lw=0.9)
    ax_emg_acc.axvline(0.0, color='#374151', ls='--', lw=0.9)
    ax_emg_acc.set_title('A：Δaccuracy vs 遠端 6 肌 Δlog2_RMS 等權平均 (B - HS)', fontweight='bold', fontsize=9.6)
    ax_emg_acc.set_xlabel('遠端 6 肌 Δlog2_RMS 等權平均（描述性合成指標，SPEC 未定義）')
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
            0.5,
            -0.17,
            f'Spearman rho = {rho_txt}（未校正，描述）；參考／事後探索，不作決策\nDESCRIPTIVE_NON_CAUSAL',
            transform=ax_spd_acc.transAxes,
            ha='center',
            va='top',
            fontsize=7.7,
            color='#374151',
            bbox=dict(facecolor='white', edgecolor='#d1d5db', alpha=0.90, pad=2.0),
        )
    else:
        ax_spd_acc.set_xlim(-20.0, 20.0)
        ax_spd_acc.set_ylim(-5.0, 5.0)
    ax_spd_acc.axhline(0.0, color='#374151', ls='--', lw=0.9)
    ax_spd_acc.axvline(0.0, color='#374151', ls='--', lw=0.9)
    ax_spd_acc.set_title('B：Δaccuracy vs Δmean_speed (B - HS)（參考）', fontweight='bold', fontsize=9.6)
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
        ax_phase.legend(
            handles=ph_handles,
            loc='upper center',
            bbox_to_anchor=(0.5, -0.16),
            ncol=2,
            frameon=False,
            fontsize=8.0,
        )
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
    ax_phase.set_title('C：Vicon 相位附錄 Flick vs Settle (B - HS；描述)', fontweight='bold', fontsize=9.6)
    ax_phase.set_xlabel('Δlog2_RMS (B - HS, Vicon；± 未校正 paired-t 95% CI)')
    ax_phase.grid(axis='x', alpha=0.2)

    sys_handles = [
        Line2D([0], [0], marker='s', color='none', markerfacecolor=SYSTEM_COLORS['Vicon'], markeredgecolor='black', markersize=6.5, label='Vicon 受試者'),
        Line2D([0], [0], marker='^', color='none', markerfacecolor=SYSTEM_COLORS['Cortex'], markeredgecolor='black', markersize=6.5, label='Cortex 受試者'),
    ]
    fig.legend(handles=sys_handles, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.35, 0.935))
    fig.suptitle(
        'LargeFlick 20 秒受試者層級聯合吻合度（描述性非因果，不作決策）與 Vicon 雙階段動作相位診斷（PROVISIONAL）',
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
    ax_snr.legend(
        handles=snr_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        frameon=False,
        fontsize=8.0,
    )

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
        Line2D([0], [0], color='#0072B2', lw=3.2, label='F1 Δlog2_RMS LOO 範圍（非 CI）'),
        Line2D([0], [0], color='#009E73', lw=3.2, label='F2 Δlog2_P95env LOO 範圍（非 CI）'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='#111827', markersize=5.5, label='全樣本均值差'),
    ]
    ax_loo.legend(
        handles=loo_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False,
        fontsize=7.8,
    )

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
                if 'short_washout_flag' in s_rows.columns:
                    flags = [_tri_bool(v) is True for v in s_rows['short_washout_flag'].tolist()]
                else:
                    flags = [bool(v < SHORT_WASHOUT_THRESHOLD_S) for v in r_vals]
                xs_s = np.full(len(r_vals), s_idx, dtype=float) + np.linspace(-0.12, 0.12, len(r_vals))
                cols_pt = ['#b91c1c' if f else '#0072B2' for f in flags]
                ax_ord.scatter(xs_s, r_vals, c=cols_pt, s=48, zorder=4, edgecolor='black', linewidth=0.5)
            ax_ord.axhline(SHORT_WASHOUT_THRESHOLD_S, color='#b91c1c', ls='--', lw=1.2)
            ax_ord.set_xticks(range(len(subjs)), [f'Cortex #{i+1}' for i in range(len(subjs))])
            ax_ord.set_ylim(0.0, max(2.0 * SHORT_WASHOUT_THRESHOLD_S, float(c_ord['_rest'].max()) * 1.2))
            ax_ord.set_ylabel('跨條件洗滌休息間隔 (秒)')
            ord_handles = [
                Line2D(
                    [0],
                    [0],
                    color='#b91c1c',
                    ls='--',
                    lw=1.2,
                    label=f'{SHORT_WASHOUT_THRESHOLD_S:g} s 短洗滌門檻（SPEC §2.2）',
                ),
                Line2D([0], [0], marker='o', color='none', markerfacecolor='#b91c1c', markeredgecolor='black', markersize=6, label='短洗滌旗標'),
                Line2D([0], [0], marker='o', color='none', markerfacecolor='#0072B2', markeredgecolor='black', markersize=6, label='未標記'),
            ]
            ax_ord.legend(
                handles=ord_handles,
                loc='upper center',
                bbox_to_anchor=(0.5, -0.16),
                ncol=3,
                frameon=False,
                fontsize=7.8,
            )
        else:
            ax_ord.axhline(SHORT_WASHOUT_THRESHOLD_S, color='#b91c1c', ls='--', lw=1.2)
            ax_ord.set_ylim(0.0, 2.0 * SHORT_WASHOUT_THRESHOLD_S)
            ax_ord.set_xticks([0, 1], ['Vicon', 'Cortex'])
            ax_ord.text(0.5, 0.5, '無有限洗滌秒數列\nVicon: ORDER_UNVERIFIED', transform=ax_ord.transAxes, ha='center', va='center')
    else:
        ax_ord.axhline(SHORT_WASHOUT_THRESHOLD_S, color='#b91c1c', ls='--', lw=1.2)
        ax_ord.set_xlim(-0.5, 1.5)
        ax_ord.set_ylim(0.0, 2.0 * SHORT_WASHOUT_THRESHOLD_S)
        ax_ord.set_xticks([0, 1], ['Vicon', 'Cortex'])
        ax_ord.set_ylabel(f'跨條件洗滌休息門檻 ({SHORT_WASHOUT_THRESHOLD_S:g} s)')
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


# ---------------------------------------------------------------------------
# Report document model: ONE intermediate structure rendered to BOTH Markdown and HTML,
# so that headings, numbering, prose bullets and tables are identical in the two outputs.
# ---------------------------------------------------------------------------

LONG_TABLE_ROWS = 40
# The sealed-stage validator (`largeflick_validate.py`) rejects any local HTML href/src whose
# target is <= 1024 bytes, so smaller data files are linked to an in-page full-text copy instead.
HTML_LINK_MIN_BYTES = 1025
DECISION_ALPHA = 0.05

LABEL_DECISION_PERM = '主要決策（All；精確 sign-flip p × m）'
LABEL_DECISION_FE = '主要決策（All；CR1 t(G−1) p × m）'
LABEL_S1 = 'S1 方向一致性（不作決策）'
LABEL_POST_HOC = '參考／事後探索，不作決策'
LABEL_PRESPEC_APPENDIX = '事前列明附錄（描述，不作決策）'
ORDER_MAPPING_FALLBACK_TEXT = '未記錄（假設 Order 表 S 編號＝成績表受試者編號，未經證實）'

_PRIMARY_PAIRED_FAMILIES: tuple[str, ...] = (
    'F1_distal_rms',
    'F2_distal_p95env',
    'F3_wrist_balance',
    'K1_kinematics',
)
_PRIMARY_FE_FAMILIES: tuple[str, ...] = ('F4a_fe_score', 'F4b_fe_accuracy')
_SCOPE_ORDER: dict[str, int] = {s: i for i, s in enumerate(SYSTEM_SCOPES)}
_CONTRAST_ORDER: dict[str, int] = {f'{b}-{c}': i for i, (b, c) in enumerate(CONTRASTS)}

KNOWN_DATA_FILES: tuple[tuple[str, str], ...] = (
    ('trial_kinematics_and_scores.csv', '試次層級成績（Score / accuracy / hittcount）與 20 秒窗運動學指標'),
    ('trial_channel_emg.csv', '試次 × 肌群 × EMG 變體（`primary_notched` / `sens_unnotched`）之遮罩、品質旗標與 EMG 指標'),
    ('vicon_phase_split_emg.csv', 'Vicon 試次 flick / settle 相位 EMG'),
    ('f1_distal_rms_contrasts.csv', 'F1 遠端 6 肌 Δlog2_RMS 配對推論（All / Vicon / Cortex）'),
    ('f2_distal_p95env_contrasts.csv', 'F2 遠端 6 肌 Δlog2_P95env 配對推論（All / Vicon / Cortex）'),
    ('f3_wrist_balance_contrasts.csv', 'F3 腕部穩定平衡比配對推論（All / Vicon / Cortex）'),
    ('k1_kinematics_contrasts.csv', 'K1 動態運動學配對推論（All / Vicon / Cortex）'),
    ('performance_reference_contrasts.csv', '任務表現參考對比（參考／事後探索，不作決策）'),
    ('speed_efficiency_and_adjusted_contrasts.csv', '單位速度代價與速度協變量 OLS 校正截距'),
    ('f4_fe_cr1_models.csv', '全部 FE + CR1 模型（F4a / F4b 主模型、次要、參考與敏感度模型）'),
    ('f4_fe_partials.csv', 'F4a / F4b（All）部分迴歸點'),
    ('secondary_appendix_contrasts.csv', '次要生物力學附錄配對推論（含 Vicon 相位）'),
    ('subject_paired_differences.csv', '受試者層級 B − C 配對差'),
    ('joint_subject_concordance.csv', '受試者層級聯合吻合度與描述相關'),
    ('repeatability_within_condition_sd.csv', '條件內跨重複試次 SD（逐受試者 × 條件）'),
    ('sensitivities_consolidated.csv', '七項固定敏感度彙整（S2 之 LOO 範圍存於 `ci95_low` / `ci95_high` 欄）'),
    ('snr_stratification_audit.csv', '8 肌群 LOW_SNR_FLAG 分層稽核'),
    ('system_coverage_summary.csv', '跨系統試次與通道覆蓋'),
    ('cortex_order_audit.csv', 'Cortex `.hpf` RecordingDate 順序、洗滌、重錄檔與觸發稽核'),
    ('sensor_mapping.csv', 'Sensor Name 分頁通道對應核對'),
    ('order_governance.json', '施測順序治理（規劃順序、對應來源與 Cortex 檔案清冊）'),
    ('parameters.json', '分析參數與上游封存清單'),
    ('code_provenance.json', '程式版本溯源'),
    ('archive_inputs.json', '上游封存輸入與 seal'),
    ('inputs_before.json', '執行前原始輸入檔雜湊快照'),
)

QC_COUNT_LABELS: dict[str, str] = {
    'n_trials': '試次數',
    'n_channel_rows': '通道列數（primary_notched）',
    'n_valid_channel_rows': 'VALID 通道列數',
    'n_rejected_channel_rows': '被拒通道列數（status = REJECTED）',
    'n_insufficient_clean_support_channel_rows': '純淨樣本支撐不足之通道列數（與 VALID、REJECTED 合計為總列數）',
    'n_envelope_insufficient': '50 ms 純淨短窗不足（envelope_status = INSUFFICIENT_CLEAN_BURST_WINDOWS；D005）',
    'n_hpf_csv_precision_mismatch': 'HPF↔CSV 逐點不相容而拒絕之通道列（NATIVE_HPF_CSV_PRECISION_MISMATCH）',
    'n_vicon_subjects': 'Vicon 受試者數',
    'n_cortex_subjects': 'Cortex 受試者數',
}

_SAFE_LINK_RE = re.compile(r'[A-Za-z0-9._/-]+')


def _tri_bool(val: Any) -> bool | None:
    """Parse True / False / unknown from native bools or CSV round-tripped strings."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return bool(val) if int(val) in (0, 1) else None
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not np.isfinite(fval) or fval not in (0.0, 1.0):
            return None
        return bool(fval)
    if isinstance(val, str):
        txt = val.strip().lower()
        if txt in ('true', '1', 'yes'):
            return True
        if txt in ('false', '0', 'no'):
            return False
    return None


TABLE_SIG_DIGITS = 6


def _fmt_g(val: Any, digits: int = 4) -> str:
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return '—'
    if not np.isfinite(fval):
        return '—'
    return f'{fval:.{digits}g}'


def _cell_text(val: Any) -> str:
    if val is None:
        return '—'
    if isinstance(val, (bool, np.bool_)):
        return 'True' if bool(val) else 'False'
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return _fmt_g(val, TABLE_SIG_DIGITS)
    if isinstance(val, (list, tuple)):
        return '->'.join(str(v) for v in val)
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False, default=str)
    try:
        if pd.isna(val):
            return '—'
    except (TypeError, ValueError):
        pass
    return str(val)


def _table_strings(df: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
    headers = [str(c) for c in df.columns]
    rows = [[_cell_text(v) for v in rec] for rec in df.itertuples(index=False, name=None)]
    return headers, rows


def _inline_html(text: str) -> str:
    """Escape text and convert the inline Markdown subset used here (`code`, **bold**)."""
    esc = html.escape(str(text), quote=False)
    esc = re.sub(r'`([^`]+)`', r'<code>\1</code>', esc)
    esc = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', esc)
    return esc


def _md_cell(text: str) -> str:
    return str(text).replace('|', '\\|').replace('\n', ' ')


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render the COMPLETE table (no row cap) as GitHub-flavoured Markdown."""
    if df is None or df.empty:
        return '_（此分項於本次執行無可用資料列）_'
    headers, rows = _table_strings(df)
    lines = [
        '| ' + ' | '.join(_md_cell(h) for h in headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(_md_cell(c) for c in row) + ' |' for row in rows)
    return '\n'.join(lines)


def _df_to_html(df: pd.DataFrame) -> str:
    """Render the COMPLETE table (no row cap); long tables are folded inside <details>."""
    if df is None or df.empty:
        return '<p class="muted">（此分項於本次執行無可用資料列）</p>'
    headers, rows = _table_strings(df)
    head = ''.join(f'<th>{html.escape(h)}</th>' for h in headers)
    body = ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(c)}</td>' for c in row) + '</tr>' for row in rows
    )
    table_html = f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    if len(rows) > LONG_TABLE_ROWS:
        return (
            f'<details><summary>展開完整表格（共 {len(rows)} 列，完整未截斷）</summary>'
            f'{table_html}</details>'
        )
    return table_html


class _ReportDoc:
    """Ordered report blocks with automatic section numbering, rendered to MD and HTML."""

    def __init__(self, title: str) -> None:
        self.title = title
        self.blocks: list[tuple[str, Any]] = []
        self.sections: list[tuple[str, str]] = []
        self._sec = 0
        self._sub = 0

    def section(self, title: str) -> None:
        self._sec += 1
        self._sub = 0
        anchor = f'sec{self._sec}'
        text = f'{self._sec}. {title}'
        self.sections.append((anchor, text))
        self.blocks.append(('h2', (anchor, text)))

    def subsection(self, title: str) -> None:
        self._sub += 1
        self.blocks.append(('h3', (f'sec{self._sec}-{self._sub}', f'{self._sec}.{self._sub} {title}')))

    def para(self, text: str) -> None:
        self.blocks.append(('p', str(text)))

    def bullets(self, items: list[str]) -> None:
        if items:
            self.blocks.append(('ul', [str(t) for t in items]))

    def numbered(self, items: list[str]) -> None:
        if items:
            self.blocks.append(('ol', [str(t) for t in items]))

    def callout(self, kind: str, title: str, items: list[str], ordered: bool = False) -> None:
        self.blocks.append(('callout', (kind, title, [str(t) for t in items], ordered)))

    def figure(self, idx: int) -> None:
        self.blocks.append(('figure', idx))

    def table(self, df: pd.DataFrame) -> None:
        self.blocks.append(('table', df if df is not None else pd.DataFrame()))

    def files(self, entries: list[dict[str, Any]]) -> None:
        self.blocks.append(('files', entries))

    def preformatted(self, label: str, text: str, anchor: str) -> None:
        self.blocks.append(('pre', (label, text, anchor)))

    # -- Markdown -----------------------------------------------------------
    def render_md(self) -> str:
        out: list[str] = [f'# {self.title}', '']
        for kind, payload in self.blocks:
            if kind == 'h2':
                out += [f'## {payload[1]}', '']
            elif kind == 'h3':
                out += [f'### {payload[1]}', '']
            elif kind == 'p':
                out += [payload, '']
            elif kind == 'ul':
                out += [f'- {t}' for t in payload] + ['']
            elif kind == 'ol':
                out += [f'{i}. {t}' for i, t in enumerate(payload, start=1)] + ['']
            elif kind == 'callout':
                _, title, items, ordered = payload
                out += [f'> **{title}**', '>']
                out += [
                    (f'> {i}. {t}' if ordered else f'> - {t}')
                    for i, t in enumerate(items, start=1)
                ]
                out.append('')
            elif kind == 'figure':
                stem, cap = FIGURE_SPECS[payload]
                out += [
                    f'![{cap}](figures/{stem}.png)',
                    '',
                    f'{cap}（向量圖：[SVG](figures/{stem}.svg)；PNG 220 dpi）',
                    '',
                ]
            elif kind == 'table':
                out += [_df_to_markdown(payload), '']
                if not payload.empty:
                    out += [f'表列數：{len(payload)}（完整呈現，未截斷）', '']
            elif kind == 'files':
                out += [f'- {_file_item_md(e)}' for e in payload] + ['']
            elif kind == 'pre':
                label, text, _ = payload
                out += [label, '', '```text', str(text).rstrip('\n'), '```', '']
        return '\n'.join(out)

    # -- HTML ---------------------------------------------------------------
    def render_html(self, css: str) -> str:
        parts: list[str] = [
            '<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f'<title>{html.escape(self.title)}（PROVISIONAL）</title>',
            f'<style>{css}</style></head><body>',
            f'<h1>{html.escape(self.title)}</h1>',
            '<nav>'
            + ''.join(f'<a href="#{a}">{html.escape(t)}</a>' for a, t in self.sections)
            + '</nav>',
        ]
        in_section = False
        for kind, payload in self.blocks:
            if kind == 'h2':
                if in_section:
                    parts.append('</section>')
                anchor, text = payload
                parts.append(f'<section id="{anchor}"><h2>{html.escape(text)}</h2>')
                in_section = True
            elif kind == 'h3':
                anchor, text = payload
                parts.append(f'<h3 id="{anchor}">{html.escape(text)}</h3>')
            elif kind == 'p':
                parts.append(f'<p>{_inline_html(payload)}</p>')
            elif kind == 'ul':
                parts.append('<ul>' + ''.join(f'<li>{_inline_html(t)}</li>' for t in payload) + '</ul>')
            elif kind == 'ol':
                parts.append('<ol>' + ''.join(f'<li>{_inline_html(t)}</li>' for t in payload) + '</ol>')
            elif kind == 'callout':
                c_kind, title, items, ordered = payload
                tag = 'ol' if ordered else 'ul'
                parts.append(
                    f'<div class="{html.escape(c_kind)}"><p><strong>{_inline_html(title)}</strong></p>'
                    f'<{tag}>' + ''.join(f'<li>{_inline_html(t)}</li>' for t in items) + f'</{tag}></div>'
                )
            elif kind == 'figure':
                stem, cap = FIGURE_SPECS[payload]
                s_esc = html.escape(stem)
                c_esc = html.escape(cap)
                parts.append(
                    f'<figure><a href="figures/{s_esc}.svg">'
                    f'<img loading="lazy" src="figures/{s_esc}.png" alt="{c_esc}"></a>'
                    f'<figcaption>{c_esc}（點擊圖片開啟向量 SVG；PNG 220 dpi）</figcaption></figure>'
                )
            elif kind == 'table':
                parts.append(_df_to_html(payload))
                if not payload.empty:
                    parts.append(f'<p class="muted">表列數：{len(payload)}（完整呈現，未截斷）</p>')
            elif kind == 'files':
                parts.append('<ul>' + ''.join(f'<li>{_file_item_html(e)}</li>' for e in payload) + '</ul>')
            elif kind == 'pre':
                label, text, anchor = payload
                parts.append(
                    f'<p>{_inline_html(label)}</p>'
                    f'<pre id="{html.escape(anchor)}">{html.escape(str(text).rstrip(chr(10)))}</pre>'
                )
        if in_section:
            parts.append('</section>')
        parts.append('</body></html>')
        return ''.join(parts)


# ---------------------------------------------------------------------------
# Data-file listing
# ---------------------------------------------------------------------------

_SMALL_FILE_NOTE = (
    '；檔案 ≤ 1024 bytes：封存驗證器只接受 > 1024 bytes 之 HTML 本地連結，'
    '故 HTML 版改連至本節下方之頁內全文'
)


def _data_file_entry(name: str, desc: str, path: Path | None) -> dict[str, Any]:
    exists = path is not None and path.is_file()
    size = int(path.stat().st_size) if exists and path is not None else 0
    entry: dict[str, Any] = dict(
        name=name,
        desc=desc,
        exists=exists,
        size=size,
        linkable=bool(_SAFE_LINK_RE.fullmatch(name)),
        html_direct=exists and size >= HTML_LINK_MIN_BYTES,
        anchor='datafile-' + re.sub(r'[^A-Za-z0-9_-]', '-', name),
        inline_text=None,
    )
    if exists and path is not None and size < HTML_LINK_MIN_BYTES:
        entry['inline_text'] = path.read_text(encoding='utf-8-sig', errors='replace')
    return entry


def _collect_stage_files(out_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """List CSV/JSON tables (known names first) and provenance copies present at report time."""
    present: dict[str, Path] = {}
    prov: dict[str, Path] = {}
    for p in sorted(out_path.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(out_path).as_posix()
        if rel.startswith('figures/') or rel in ('REPORT.md', 'REPORT.html'):
            continue
        suffix = p.suffix.lower()
        if suffix in ('.csv', '.json'):
            present[rel] = p
        elif suffix in ('.py', '.md'):
            prov[rel] = p
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name, desc in KNOWN_DATA_FILES:
        entries.append(_data_file_entry(name, desc, present.get(name)))
        seen.add(name)
    for rel in sorted(present):
        if rel not in seen:
            entries.append(_data_file_entry(rel, '（本報告未另加說明）', present[rel]))
    prov_entries = [
        _data_file_entry(rel, '分析程式或規格之封存副本', prov[rel]) for rel in sorted(prov)
    ]
    return entries, prov_entries


def _file_item_md(entry: dict[str, Any]) -> str:
    name = str(entry['name'])
    desc = str(entry['desc'])
    if not entry['exists']:
        return f'`{name}`（本次輸出目錄中不存在，未建立連結）：{desc}'
    head = f'[`{name}`]({name})' if entry['linkable'] else f'`{name}`'
    suffix = _SMALL_FILE_NOTE if entry['inline_text'] is not None else ''
    return f'{head}（{entry["size"]} bytes）：{desc}{suffix}'


def _file_item_html(entry: dict[str, Any]) -> str:
    name = str(entry['name'])
    code = f'<code>{html.escape(name)}</code>'
    desc = _inline_html(str(entry['desc']))
    if not entry['exists']:
        return f'{code}（本次輸出目錄中不存在，未建立連結）：{desc}'
    if entry['inline_text'] is not None:
        head = f'<a href="#{html.escape(entry["anchor"])}">{code}</a>'
        suffix = _inline_html(_SMALL_FILE_NOTE)
    elif entry['linkable'] and entry['html_direct']:
        head = f'<a href="{html.escape(name, quote=True)}">{code}</a>'
        suffix = ''
    else:
        head = code
        suffix = ''
    return f'{head}（{entry["size"]} bytes）：{desc}{suffix}'


# ---------------------------------------------------------------------------
# Presentation tables (read-only views of the suite outputs; no statistic is recomputed)
# ---------------------------------------------------------------------------

def _paired_role(family: Any, scope: Any) -> str:
    fam = str(family)
    if fam in _PRIMARY_PAIRED_FAMILIES:
        return LABEL_DECISION_PERM if str(scope) == 'All' else LABEL_S1
    if fam == 'SEC_vicon_phase_split':
        return 'Vicon 相位附錄 SPEC §4.3／§5.2(5)（描述，不作決策）'
    if fam.startswith('SEC_'):
        return LABEL_PRESPEC_APPENDIX
    return LABEL_POST_HOC


def _fe_role(family: Any, scope: Any) -> str:
    fam = str(family)
    if fam in _PRIMARY_FE_FAMILIES:
        return LABEL_DECISION_FE if str(scope) == 'All' else LABEL_S1
    if fam == 'SEC_fe_hittcount':
        return '事前列明次要附錄 SPEC §5.2(4)（描述，不作決策）'
    if fam.startswith('SENS_fe_excl_low_snr'):
        return '固定敏感度 S4，SPEC §5.3(4)（不作決策）'
    if fam.startswith(('SENS_fe_p95speed', 'SENS_fe_unadj_speed')):
        return '固定敏感度 S6，SPEC §5.3(6)（不作決策）'
    return LABEL_POST_HOC


def _first_seen_order(series: pd.Series) -> pd.Series:
    order = {v: i for i, v in enumerate(dict.fromkeys(series.astype(str).tolist()))}
    return series.astype(str).map(order)


def _sorted_view(
    df: pd.DataFrame,
    entity_cols: tuple[str, ...] = ('family', 'model_tag', 'metric', 'entity', 'muscle'),
) -> pd.DataFrame:
    """Stable sort so that All / Vicon / Cortex rows of the same item sit together."""
    if df.empty:
        return df.copy()
    work = df.reset_index(drop=True).copy()
    keys: list[str] = []
    for idx, col in enumerate(entity_cols):
        if col in work.columns:
            key = f'__k{idx}'
            work[key] = _first_seen_order(work[col])
            keys.append(key)
    if 'contrast' in work.columns:
        work['__kc'] = work['contrast'].astype(str).map(_CONTRAST_ORDER).fillna(len(_CONTRAST_ORDER))
        keys.append('__kc')
    if 'system_scope' in work.columns:
        work['__ks'] = work['system_scope'].astype(str).map(_SCOPE_ORDER).fillna(len(_SCOPE_ORDER))
        keys.append('__ks')
    if keys:
        work = work.sort_values(keys, kind='mergesort')
    return work.drop(columns=keys).reset_index(drop=True)


def _with_role(df: pd.DataFrame, role_fn: Any, after: str = 'system_scope') -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    fams = out['family'].tolist() if 'family' in out.columns else [''] * len(out)
    scopes = out['system_scope'].tolist() if 'system_scope' in out.columns else ['All'] * len(out)
    roles = [role_fn(f, s) for f, s in zip(fams, scopes)]
    pos = list(out.columns).index(after) + 1 if after in out.columns else 0
    out.insert(pos, '推論角色', roles)
    return out


_PAIRED_COLS: tuple[str, ...] = (
    'family',
    'system_scope',
    '推論角色',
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
    'p_bonferroni_m9',
    'n_negative',
    'n_positive',
    'loo_min',
    'loo_max',
    'loo_sign_flip',
)

_FE_COLS: tuple[str, ...] = (
    'family',
    'model_tag',
    'system_scope',
    '推論角色',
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
    'vif_speed',
    'condition_number',
)


def _select(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    return df[[c for c in cols if c in df.columns]].reset_index(drop=True) if not df.empty else pd.DataFrame()


def _paired_view(df: pd.DataFrame, role_fn: Any = _paired_role) -> pd.DataFrame:
    """All / Vicon / Cortex rows of a paired-contrast family, side by side, with a role column."""
    if df.empty:
        return pd.DataFrame()
    return _select(_with_role(_sorted_view(df), role_fn), _PAIRED_COLS)


def _fe_view(fe_df: pd.DataFrame, families: tuple[str, ...]) -> pd.DataFrame:
    if fe_df.empty or 'family' not in fe_df.columns:
        return pd.DataFrame()
    sub = fe_df[fe_df['family'].astype(str).isin(families)]
    if sub.empty:
        return pd.DataFrame()
    return _select(_with_role(_sorted_view(sub), _fe_role), _FE_COLS)


def _speed_eff_view(speed_df: pd.DataFrame) -> pd.DataFrame:
    if speed_df.empty:
        return pd.DataFrame()
    cols = (
        'system_scope',
        '推論角色',
        'muscle',
        'contrast',
        'n_joint_pairs',
        'raw_dlog2_rms_mean',
        'raw_dmean_speed_mean',
        'eff_status',
        'eff_mean_diff',
        'eff_ci95_low',
        'eff_ci95_high',
        'eff_sim_ci95_low',
        'eff_sim_ci95_high',
        'eff_dz',
        'eff_p_perm',
        'eff_p_bonferroni',
        'eff_loo_min',
        'eff_loo_max',
        'eff_loo_sign_flip',
    )
    view = _sorted_view(speed_df, entity_cols=('muscle',))
    view = _with_role(view, lambda f, s: '事前列明附錄 SPEC §5.2(3)（描述，不作決策）')
    return _select(view, cols)


def _speed_adj_view(speed_df: pd.DataFrame) -> pd.DataFrame:
    if speed_df.empty:
        return pd.DataFrame()
    cols = (
        'system_scope',
        '推論角色',
        'muscle',
        'contrast',
        'raw_dlog2_rms_mean',
        'adj_mean_speed_status',
        'adj_mean_speed_n',
        'raw_dmean_speed_mean',
        'adj_mean_speed_intercept',
        'adj_mean_speed_se',
        'adj_mean_speed_ci95_low',
        'adj_mean_speed_ci95_high',
        'adj_mean_speed_p_t',
        'adj_mean_speed_p_bonf18',
        'adj_mean_speed_slope',
        'adj_mean_speed_r2',
        'adj_p95_speed_status',
        'adj_p95_speed_n',
        'raw_dp95_speed_mean',
        'adj_p95_speed_intercept',
        'adj_p95_speed_se',
        'adj_p95_speed_ci95_low',
        'adj_p95_speed_ci95_high',
        'adj_p95_speed_p_t',
        'adj_p95_speed_p_bonf18',
        'adj_p95_speed_slope',
        'adj_p95_speed_r2',
    )
    view = _sorted_view(speed_df, entity_cols=('muscle',))
    view = _with_role(view, lambda f, s: '速度校正截距 SPEC §4.2(3)／S6（不作決策）')
    view = _select(view, cols)
    return view.rename(
        columns={
            'adj_mean_speed_p_t': 'adj_mean_speed_p_t（名目 p，僅描述）',
            'adj_mean_speed_p_bonf18': 'adj_mean_speed_p_bonf18（×18 參考，不作決策）',
            'adj_p95_speed_p_t': 'adj_p95_speed_p_t（名目 p，僅描述）',
            'adj_p95_speed_p_bonf18': 'adj_p95_speed_p_bonf18（×18 參考，不作決策）',
        }
    )


def _concordance_view(conc_df: pd.DataFrame, speed_rows: bool) -> pd.DataFrame:
    if conc_df.empty or 'x_entity' not in conc_df.columns:
        return pd.DataFrame()
    is_speed = conc_df['x_entity'].astype(str).eq('mean_speed_mm_s')
    sub = conc_df[is_speed] if speed_rows else conc_df[~is_speed]
    if sub.empty:
        return pd.DataFrame()
    role = LABEL_POST_HOC if speed_rows else '事前列明描述 SPEC §5.2(4)（未校正 p，不作決策）'
    view = _sorted_view(sub, entity_cols=('x_entity', 'y_outcome'))
    view = _with_role(view, lambda f, s: role)
    cols = (
        'system_scope',
        '推論角色',
        'contrast',
        'x_entity',
        'x_metric',
        'y_outcome',
        'n_pairs',
        'q_xneg_ypos',
        'q_xpos_ypos',
        'q_xneg_yneg',
        'q_xpos_yneg',
        'n_tie_zero',
        'pearson_r',
        'pearson_p',
        'spearman_rho',
        'spearman_p',
        'claim_boundary',
    )
    return _select(view, cols).rename(
        columns={
            'pearson_p': 'pearson_p（未校正，描述）',
            'spearman_p': 'spearman_p（未校正，描述）',
        }
    )


def _sensitivity_views(sens_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split S0-S7 into permutation (S0/S1/S3/S4/S5/S7), LOO (S2) and OLS (S6) tables."""
    if sens_df.empty or 'sensitivity_id' not in sens_df.columns:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    sid = sens_df['sensitivity_id'].astype(str)
    is_loo = sid.str.startswith('S2')
    is_ols = sid.str.startswith('S6')

    perm = sens_df[~is_loo & ~is_ols].copy()
    if not perm.empty:
        p_sid = perm['sensitivity_id'].astype(str)
        perm['推論角色'] = [
            '主分析重列（= 第 4／5 節 All；決策見該節）'
            if s.startswith('S0')
            else (LABEL_S1 if s.startswith('S1') else '固定敏感度（不作決策）')
            for s in p_sid
        ]
        perm['p_type'] = '精確 sign-flip p_perm'
        perm = perm.rename(columns={'p_val': 'p_perm'})
        perm = _select(
            perm,
            (
                'sensitivity_id',
                '推論角色',
                'family',
                'entity',
                'contrast',
                'system_scope',
                'status',
                'n_pairs',
                'family_size',
                'estimate',
                'ci95_low',
                'ci95_high',
                'p_type',
                'p_perm',
                'p_bonferroni',
                'loo_sign_flip',
            ),
        )

    loo = sens_df[is_loo].copy()
    if not loo.empty:
        if 'loo_min' not in loo.columns and 'ci95_low' in loo.columns:
            loo['loo_min'] = loo['ci95_low']
        if 'loo_max' not in loo.columns and 'ci95_high' in loo.columns:
            loo['loo_max'] = loo['ci95_high']
        loo['推論角色'] = '固定敏感度 S2（描述，不作決策）'
        loo = loo.rename(columns={'estimate': 'mean_diff_full_sample'})
        loo = _select(
            loo,
            (
                'sensitivity_id',
                '推論角色',
                'family',
                'entity',
                'contrast',
                'system_scope',
                'status',
                'n_pairs',
                'mean_diff_full_sample',
                'loo_min',
                'loo_max',
                'loo_sign_flip',
            ),
        )

    ols = sens_df[is_ols].copy()
    if not ols.empty:
        ols['推論角色'] = '固定敏感度 S6（不作決策）'
        ols['p_type'] = 'OLS 截距 t(n−2) p（名目）'
        ols = ols.rename(
            columns={
                'estimate': 'ols_intercept_at_dspeed0',
                'ci95_low': 'ols_ci95_low',
                'ci95_high': 'ols_ci95_high',
                'p_val': 'p_ols_t',
                'p_bonferroni': 'p_ols_t_x_m',
            }
        )
        ols = _select(
            ols,
            (
                'sensitivity_id',
                '推論角色',
                'family',
                'entity',
                'contrast',
                'system_scope',
                'status',
                'n_pairs',
                'family_size',
                'ols_intercept_at_dspeed0',
                'ols_ci95_low',
                'ols_ci95_high',
                'p_type',
                'p_ols_t',
                'p_ols_t_x_m',
            ),
        )
    return perm, loo, ols


def _summarize_repeatability(rep_df: pd.DataFrame) -> pd.DataFrame:
    if rep_df.empty or not {'domain', 'entity', 'metric'}.issubset(rep_df.columns):
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (dom, ent, met), grp in rep_df.groupby(['domain', 'entity', 'metric'], sort=False):
        sds = pd.to_numeric(grp['within_condition_sd'], errors='coerce').to_numpy(dtype=float)
        sds_fin = sds[np.isfinite(sds)]
        cvs = pd.to_numeric(grp['within_condition_cv_pct'], errors='coerce').to_numpy(dtype=float)
        cvs_fin = cvs[np.isfinite(cvs)]
        comp3 = np.array([_tri_bool(v) is True for v in grp['complete_3_trials'].tolist()], dtype=bool)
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
    return int(np.sum(np.isfinite(p_b) & (p_b < DECISION_ALPHA)))


# ---------------------------------------------------------------------------
# Data-derived prose helpers (every number in the prose is computed here)
# ---------------------------------------------------------------------------

def _min_attainable_p_table(fam_specs: list[tuple[str, pd.DataFrame, int]]) -> pd.DataFrame:
    """Minimum attainable exact two-sided sign-flip p = 2 / 2^n per family and scope."""
    rows: list[dict[str, Any]] = []
    for fam, df, m in fam_specs:
        for scope in SYSTEM_SCOPES:
            sub = df[df['system_scope'] == scope] if (not df.empty and 'system_scope' in df.columns) else df
            ns_raw = (
                pd.to_numeric(sub['n_pairs'], errors='coerce').to_numpy(dtype=float)
                if (not sub.empty and 'n_pairs' in sub.columns)
                else np.array([], dtype=float)
            )
            ns = sorted({int(v) for v in ns_raw if np.isfinite(v) and v >= 3})
            role = (
                LABEL_POST_HOC
                if fam == 'PERF_reference'
                else (LABEL_DECISION_PERM if scope == 'All' else LABEL_S1)
            )
            if not ns:
                rows.append(
                    {
                        'family': fam,
                        'system_scope': scope,
                        '推論角色': role,
                        'family_size_m': m,
                        'n_pairs': '< 3 或無資料',
                        'min_p_perm（2/2^n）': np.nan,
                        'min_p_bonferroni（×m）': np.nan,
                        '可達 p_bonferroni < 0.05': '不可估',
                    }
                )
                continue
            for n in ns:
                min_p = 2.0 / float(2 ** n) if n <= 20 else np.nan
                min_pb = min(1.0, min_p * m) if np.isfinite(min_p) else np.nan
                reach = (
                    ('是' if min_pb < DECISION_ALPHA else '否')
                    if np.isfinite(min_pb)
                    else 'n > 20 改用蒙地卡羅，見程式'
                )
                rows.append(
                    {
                        'family': fam,
                        'system_scope': scope,
                        '推論角色': role,
                        'family_size_m': m,
                        'n_pairs': n,
                        'min_p_perm（2/2^n）': min_p,
                        'min_p_bonferroni（×m）': min_pb,
                        '可達 p_bonferroni < 0.05': reach,
                    }
                )
    return pd.DataFrame(rows)


def _sign_flip_summary(df: pd.DataFrame, value_col: str = 'mean_diff') -> dict[str, tuple[int, int]]:
    """Per system scope: (#comparable items, #items whose sign differs from All)."""
    out: dict[str, tuple[int, int]] = {}
    if df.empty or not {'system_scope', value_col}.issubset(df.columns):
        return out
    ent_col = next((c for c in ('entity', 'muscle', 'metric') if c in df.columns), None)
    key_cols = [c for c in (ent_col, 'contrast') if c is not None and c in df.columns]
    if not key_cols:
        return out

    def _vals(scope: str) -> dict[tuple[str, ...], float]:
        sub = df[df['system_scope'] == scope]
        res: dict[tuple[str, ...], float] = {}
        for _, r in sub.iterrows():
            v = pd.to_numeric(pd.Series([r[value_col]]), errors='coerce').iloc[0]
            if np.isfinite(v) and v != 0.0:
                res[tuple(str(r[c]) for c in key_cols)] = float(v)
        return res

    all_vals = _vals('All')
    for scope in SYSTEM_SCOPES:
        if scope == 'All':
            continue
        s_vals = _vals(scope)
        common = sorted(set(all_vals) & set(s_vals))
        flips = sum(1 for k in common if np.sign(all_vals[k]) != np.sign(s_vals[k]))
        out[scope] = (len(common), int(flips))
    return out


def _observed_sampling_rates(out_path: Path) -> dict[str, list[float]]:
    """Distinct native EMG sampling rates per system from the stage's channel table (if present)."""
    p = out_path / 'trial_channel_emg.csv'
    if not p.is_file():
        return {}
    try:
        df = pd.read_csv(
            p,
            usecols=lambda c: c in {'system', 'variant', 'fs_hz', 'status'},
            encoding='utf-8-sig',
        )
    except (ValueError, OSError, pd.errors.ParserError):
        return {}
    if not {'system', 'fs_hz'}.issubset(df.columns):
        return {}
    if 'variant' in df.columns:
        df = df[df['variant'].astype(str) == 'primary_notched']
    if 'status' in df.columns:
        df = df[df['status'].astype(str) == 'VALID']
    out: dict[str, list[float]] = {}
    for sys_name, grp in df.groupby('system'):
        vals = pd.to_numeric(grp['fs_hz'], errors='coerce').to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            out[str(sys_name)] = sorted({round(float(v), 2) for v in vals})
    return out


def _effective_bandpass_3db(fs: float) -> tuple[float, float] | None:
    """-3 dB edges of the zero-phase (|H|^2) Butterworth bandpass actually applied at `fs`."""
    band = [float(v) for v in SPEC_PARAMS['bandpass_hz']]
    order = int(SPEC_PARAMS['filter_order'])
    if not np.isfinite(fs) or fs <= 2.0 * band[1]:
        return None
    sos = scipy_signal.butter(order, band, btype='bandpass', fs=fs, output='sos')
    freq_fn = getattr(scipy_signal, 'freqz_sos', None) or scipy_signal.sosfreqz
    w, h = freq_fn(sos, worN=1 << 16, fs=fs)
    mag2 = np.abs(h) ** 2
    idx = np.where(mag2 >= 10.0 ** (-3.0 / 20.0))[0]
    if len(idx) == 0:
        return None
    return float(w[idx[0]]), float(w[idx[-1]])


def _notch_summary() -> dict[str, list[list[float]]]:
    try:
        return {str(k): [list(map(float, b)) for b in v] for k, v in emg_cohort.NOTCH.items()}
    except (AttributeError, TypeError, ValueError):
        return {}


def _load_order_governance(meta: dict[str, Any], out_path: Path) -> dict[str, Any]:
    gov = meta.get('order_governance')
    if isinstance(gov, dict):
        return gov
    p = out_path / 'order_governance.json'
    if p.is_file():
        try:
            obj = json.loads(p.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}
        if isinstance(obj, dict):
            return obj
    return {}


def _order_mapping_source_text(gov: dict[str, Any] | None) -> str:
    src = gov.get('order_mapping_source') if isinstance(gov, dict) else None
    if src == 'RESEARCHER_MAPPING':
        return (
            '研究者提供之受試者—規劃順位對應表（`RESEARCHER_MAPPING`；'
            '對應檔路徑與 SHA-256 記錄於 `order_governance.json`）'
        )
    if src == 'ASSUMED_SCORE_SUBJECT_NUMBER':
        return (
            '假設 Order 表 S 編號＝成績表受試者編號（`ASSUMED_SCORE_SUBJECT_NUMBER`）；'
            '此為未經證實之假設'
        )
    if isinstance(src, str) and src.strip():
        return f'`{src.strip()}`（未知之來源類型，須人工核對 `order_governance.json`）'
    return ORDER_MAPPING_FALLBACK_TEXT


def _vicon_planned_order_view(gov: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    vpo = gov.get('vicon_planned_order') if isinstance(gov, dict) else None
    if isinstance(vpo, list) and vpo:
        rows: list[dict[str, Any]] = []
        for r in vpo:
            if not isinstance(r, dict):
                continue
            seq = r.get('planned_condition_sequence')
            rows.append(
                dict(
                    subject=r.get('subject'),
                    score_subject=r.get('score_subject'),
                    planned_slot=r.get('planned_slot'),
                    planned_condition_sequence=(
                        '->'.join(str(x) for x in seq) if isinstance(seq, (list, tuple)) else seq
                    ),
                    planned_slot_source=r.get('planned_slot_source'),
                    order_status=r.get('order_status'),
                )
            )
        if rows:
            return pd.DataFrame(rows), 'vicon_planned_order'
    subjects = gov.get('subjects') if isinstance(gov, dict) else None
    if isinstance(subjects, list):
        rows = [
            dict(
                subject=r.get('subject'),
                score_subject=r.get('score_subject'),
                planned_slot=r.get('planned_slot'),
                planned_condition_sequence=r.get('planned_sequence'),
                planned_slot_source=r.get('planned_slot_source'),
                order_status=r.get('order_verification_status'),
            )
            for r in subjects
            if isinstance(r, dict) and str(r.get('system')) == 'Vicon'
        ]
        if rows:
            return pd.DataFrame(rows), 'subjects'
    return pd.DataFrame(), 'none'


def _order_audit_summary(cdf: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = dict(
        n_subjects=0,
        n_trials=0,
        has_match_col=False,
        subj_match=0,
        subj_mismatch=0,
        subj_unknown=0,
        trial_match=0,
        trial_mismatch=0,
        trial_unknown=0,
        n_short=None,
        n_short_subj=None,
        n_trig=None,
        n_trig_subj=None,
        n_retake_subj=None,
        n_retake_files=None,
        slot_source_counts=None,
    )
    if cdf.empty or 'subject' not in cdf.columns:
        return res
    subj = cdf['subject'].astype(str).tolist()
    res['n_subjects'] = len(set(subj))
    res['n_trials'] = int(len(cdf))

    if 'matches_planned_condition_order' in cdf.columns:
        res['has_match_col'] = True
        tri = [_tri_bool(v) for v in cdf['matches_planned_condition_order'].tolist()]
        res['trial_match'] = sum(1 for t in tri if t is True)
        res['trial_mismatch'] = sum(1 for t in tri if t is False)
        res['trial_unknown'] = sum(1 for t in tri if t is None)
        per_subj: dict[str, set[bool | None]] = {}
        for s, t in zip(subj, tri):
            per_subj.setdefault(s, set()).add(t)
        for vals in per_subj.values():
            if vals == {True}:
                res['subj_match'] += 1
            elif vals == {False}:
                res['subj_mismatch'] += 1
            else:
                res['subj_unknown'] += 1
    else:
        res['subj_unknown'] = res['n_subjects']
        res['trial_unknown'] = res['n_trials']

    def _flag_counts(col: str) -> tuple[int, int] | tuple[None, None]:
        if col not in cdf.columns:
            return None, None
        flags = [_tri_bool(v) is True for v in cdf[col].tolist()]
        return int(sum(flags)), len({s for s, f in zip(subj, flags) if f})

    res['n_short'], res['n_short_subj'] = _flag_counts('short_washout_flag')
    res['n_trig'], res['n_trig_subj'] = _flag_counts('trigger_sensitivity_flag')
    if 'has_extra_retake_subject' in cdf.columns:
        _, res['n_retake_subj'] = _flag_counts('has_extra_retake_subject')
    if 'n_unselected_extra_largeflick_hpf' in cdf.columns:
        per_subj_files = (
            pd.DataFrame(
                {
                    's': subj,
                    'n': pd.to_numeric(cdf['n_unselected_extra_largeflick_hpf'], errors='coerce').to_numpy(),
                }
            )
            .groupby('s')['n']
            .max()
        )
        res['n_retake_files'] = int(np.nansum(per_subj_files.to_numpy(dtype=float)))
    if 'planned_slot_source' in cdf.columns:
        counts: dict[str, int] = {}
        for v in cdf['planned_slot_source'].tolist():
            key = _cell_text(v)
            key = '未記錄' if key == '—' else key
            counts[key] = counts.get(key, 0) + 1
        res['slot_source_counts'] = counts
    return res


def _qc_counts_view(qc: Any) -> pd.DataFrame:
    if not isinstance(qc, dict) or not qc:
        return pd.DataFrame()
    rows = [
        dict(key=str(k), 說明=QC_COUNT_LABELS.get(str(k), '（未定義說明）'), value=v)
        for k, v in qc.items()
    ]
    return pd.DataFrame(rows)


def _scope_numbers(coverage_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    if coverage_df.empty or 'system_scope' not in coverage_df.columns:
        return out
    for _, r in coverage_df.iterrows():
        rec: dict[str, int] = {}
        for col in ('n_subjects', 'n_trials', 'n_channel_rows', 'n_valid_channels', 'n_low_snr_channels'):
            if col in coverage_df.columns:
                v = pd.to_numeric(pd.Series([r[col]]), errors='coerce').iloc[0]
                if np.isfinite(v):
                    rec[col] = int(v)
        out[str(r['system_scope'])] = rec
    return out


def _snr_stratum_counts(snr_df: pd.DataFrame) -> list[str]:
    if snr_df.empty or not {'system_scope', 'stratum', 'n_low_snr_valid', 'n_valid_trials'}.issubset(snr_df.columns):
        return []
    lines: list[str] = []
    stratum_label = {'Primary_Distal_6': '遠端 6 主力肌', 'Secondary_Proximal_2': '近端 2 附錄肌'}
    for scope in SYSTEM_SCOPES:
        sub = snr_df[snr_df['system_scope'].astype(str) == scope]
        if sub.empty:
            continue
        parts: list[str] = []
        for stratum, grp in sub.groupby('stratum', sort=False):
            n_low = int(pd.to_numeric(grp['n_low_snr_valid'], errors='coerce').fillna(0).sum())
            n_val = int(pd.to_numeric(grp['n_valid_trials'], errors='coerce').fillna(0).sum())
            pct = f'{100.0 * n_low / n_val:.1f}%' if n_val > 0 else '—'
            parts.append(f'{stratum_label.get(str(stratum), str(stratum))} {n_low}/{n_val}（{pct}）')
        lines.append(f'{scope}：' + '；'.join(parts))
    return lines


def _fe_scope_lines(fe_df: pd.DataFrame) -> list[str]:
    if fe_df.empty or not {'family', 'system_scope', 'status'}.issubset(fe_df.columns):
        return []
    lines: list[str] = []
    prim = fe_df[fe_df['family'].astype(str).isin(_PRIMARY_FE_FAMILIES)]
    for scope in SYSTEM_SCOPES:
        sub = prim[prim['system_scope'].astype(str) == scope]
        if sub.empty:
            continue
        n_est = int((sub['status'].astype(str) == 'ESTIMATED').sum())
        g_vals = sorted(
            {
                int(v)
                for v in pd.to_numeric(sub.get('n_subjects', pd.Series(dtype=float)), errors='coerce').tolist()
                if np.isfinite(v)
            }
        )
        reasons = sorted(
            {
                str(r)
                for r in sub.get('reason', pd.Series(dtype=object)).tolist()
                if isinstance(r, str) and r.strip()
            }
        )
        g_txt = '、'.join(str(g) for g in g_vals) if g_vals else '—'
        r_txt = f'；不可估原因：{"、".join(f"`{r}`" for r in reasons)}' if reasons else ''
        lines.append(f'{scope}：群聚數 G = {g_txt}；F4a / F4b 共 {n_est}/{len(sub)} 個模型可估{r_txt}')
    return lines


def _fe_gate_maxima(fe_df: pd.DataFrame) -> str:
    if fe_df.empty or 'family' not in fe_df.columns:
        return '本次無 FE 模型輸出'
    prim = fe_df[
        fe_df['family'].astype(str).isin(_PRIMARY_FE_FAMILIES)
        & (fe_df.get('status', pd.Series(dtype=object)).astype(str) == 'ESTIMATED')
    ]
    if prim.empty:
        return '本次 F4a / F4b 無可估模型'
    parts: list[str] = []
    for col in ('vif_emg', 'vif_speed', 'condition_number'):
        if col in prim.columns:
            vals = pd.to_numeric(prim[col], errors='coerce').to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                parts.append(f'最大 `{col}` = {_fmt_g(np.max(vals))}')
    return '本次 F4a / F4b 已估模型之' + '、'.join(parts) if parts else '本次未記錄閘門診斷值'


def _glossary_table() -> pd.DataFrame:
    rows = [
        ('family', '事前鎖定之家族代號（F1/F2/F3/K1/F4a/F4b）或附錄／參考代號（SEC_*、SENS_*、PERF_reference）', '—'),
        ('system_scope', '分析範圍 All / Vicon / Cortex', 'All 為決策範圍；Vicon / Cortex 為 S1 方向一致性'),
        ('推論角色', '本報告依 SPEC 對每一列加註之推論層級', '—'),
        ('entity / metric / contrast', '肌群或指標、統計量名稱、B − C 對比', '—'),
        ('status / reason', '可估狀態與不可估原因', '—'),
        ('n_pairs / n_obs / n_subjects', '配對受試者數／試次觀測數／群聚數 G', '—'),
        ('family_size / family_size_m', '固定家族數 m（不可估不縮減）', '—'),
        ('mean_diff / median_diff / sd_diff', '受試者配對差之平均、中位數、標準差（ddof = 1）', '點估計與描述'),
        ('ci95_low / ci95_high', '未校正配對 t(n − 1) 95% CI（FE：未校正 t(G − 1) 95% CI）', '描述，不作決策'),
        ('sim_ci95_low / sim_ci95_high', '同時 Bonferroni 95% CI（臨界值 1 − 0.05 / (2m)）', '主要決策層級之區間估計（All）；與 p_bonferroni 不一致時以 p_bonferroni 為準'),
        ('dz', '配對效果量 mean_diff / sd_diff', '描述'),
        ('p_perm', '雙側精確 2^n sign-flip 排列 p（n ≤ 20 全列舉）', '決策之輸入；單獨（未校正）不作決策'),
        ('p_emg', 'FE 模型 emg_W 係數之 CR1 t(G − 1) 雙側 p', '決策之輸入（F4a/F4b）；單獨不作決策'),
        ('p_bonferroni', 'min(1, p_perm × m)；FE 為 min(1, p_emg × m)', '主要決策（僅 All 範圍之 F1/F2/F3/K1/F4a/F4b）'),
        ('p_bonferroni_m9', '任務表現參考對比之 min(1, p_perm × 9)', '參考／事後探索，不作決策'),
        ('n_negative / n_positive', '配對差為負／正之受試者數', '描述'),
        ('loo_min / loo_max / loo_sign_flip', '逐人留一均值差之最小／最大值與是否翻轉方向（非 CI）', '描述（S2）'),
        ('beta_emg / se_emg', 'FE 模型人內 EMG 斜率 β_W 與 CR1 標準誤', '點估計'),
        ('beta_speed / p_speed', '人內速度協變量係數與其 p', '描述'),
        ('df_cluster', 't 分布自由度 G − 1', '—'),
        ('vif_emg / vif_speed / condition_number', 'FE 閘門診斷（VIF < 20、縮放條件數 < 1e8）', '—'),
        ('n_joint_pairs / raw_*', 'EMG 與運動學同時有效之共同試次所得配對數與未校正平均差', '描述'),
        ('eff_*', '單位速度代價 Δlog2(RMS / mean_speed) 之配對推論', '事前列明附錄，描述'),
        ('adj_*_intercept / adj_*_ci95_*', '受試者層級 OLS 於 Δspeed = 0 之截距與 t(n − 2) 95% CI', '描述'),
        ('adj_*_p_t', '速度校正截距之名目 OLS t(n − 2) p', '描述，不作決策'),
        ('adj_*_p_bonf18', 'min(1, adj_*_p_t × 18)', '參考，不作決策'),
        ('pearson_* / spearman_*', '受試者層級條件差之相關係數與未校正 p', '描述，不作決策'),
        ('q_xneg_ypos 等', '四象限人數（x、y 之正負號組合）', '描述'),
        ('p_type', '敏感度表中 p 值之類型（精確 sign-flip 或 OLS t）', '—'),
        ('ols_* / p_ols_t / p_ols_t_x_m', 'S6 速度校正截距、t(n − 2) 95% CI、名目 p 與 × m 值', '固定敏感度，不作決策'),
        ('mean_diff_full_sample', 'S2 表中全樣本均值差（與 loo_min / loo_max 對照）', '描述'),
        ('min_p_perm（2/2^n）', '精確 sign-flip 檢定最小可達雙側 p', '—'),
    ]
    return pd.DataFrame(rows, columns=['欄位', '意義', '推論層級'])


# ---------------------------------------------------------------------------
# Local link verification (mirrors the post-seal validator rules)
# ---------------------------------------------------------------------------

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


def _verify_md_local_links(md_path: Path, out_dir: Path) -> list[str]:
    """Every Markdown link must resolve inside out_dir; image targets must exceed 1024 bytes."""
    text = re.sub(r'```.*?```', '', md_path.read_text(encoding='utf-8'), flags=re.S)
    out_resolved = out_dir.resolve()
    verified: list[str] = []
    for bang, raw_link in re.findall(r'(!?)\[[^\]]*\]\(([^)\s]+)\)', text):
        link = raw_link.strip()
        if not link or link.startswith('#'):
            continue
        if any(link.startswith(scheme) for scheme in ('http://', 'https://', 'mailto:', 'data:')):
            raise ValueError(f'DISALLOWED_EXTERNAL_REPORT_LINK: {link}')
        clean_rel = link.split('#', 1)[0].split('?', 1)[0]
        target = (out_resolved / clean_rel).resolve()
        if out_resolved not in target.parents:
            raise ValueError(f'LINK_ESCAPES_OUT_DIR: {link}')
        if not target.is_file() or (bang and target.stat().st_size <= 1024):
            raise ValueError(f'BROKEN_OR_TOO_SMALL_MD_LINK: {link}')
        verified.append(clean_rel)
    return verified


_REPORT_CSS = (
    'body{font-family:"Microsoft JhengHei","Microsoft YaHei","SimHei",sans-serif;'
    'max-width:1400px;margin:28px auto;padding:0 24px;color:#111827;line-height:1.72;background:#ffffff}'
    'h1{font-size:27px;margin-bottom:8px;color:#0f172a}'
    'h2{border-bottom:2px solid #cbd5e1;padding-top:22px;margin-top:28px;color:#1e293b}'
    'h3{color:#334155;margin-top:18px}'
    '.provisional{border-left:6px solid #d97706;background:#fffbeb;padding:16px 22px;margin:18px 0}'
    '.redline{border-left:6px solid #b91c1c;background:#fef2f2;padding:16px 22px;margin:18px 0}'
    '.caveat{border-left:6px solid #6b7280;background:#f9fafb;padding:14px 22px;margin:16px 0}'
    '.scroll{overflow-x:auto;margin:12px 0;border:1px solid #e2e8f0}'
    'table{border-collapse:collapse;font-size:12.8px;width:100%}'
    'th,td{border-bottom:1px solid #e2e8f0;padding:7px 10px;text-align:left;white-space:nowrap}'
    'th{background:#f8fafc;font-weight:600;color:#0f172a}'
    'img{max-width:100%;height:auto;border:1px solid #cbd5e1;background:#fff}'
    'figure{margin:22px 0}'
    'figcaption{font-size:13px;color:#475569;margin-top:6px}'
    'details{margin:14px 0}summary{cursor:pointer;font-weight:600;padding:9px 14px;background:#f1f5f9;border:1px solid #cbd5e1}'
    'pre{background:#f8fafc;border:1px solid #e2e8f0;padding:10px 14px;overflow-x:auto;font-size:12.5px}'
    '.muted{color:#64748b;font-style:italic}'
    'nav{background:#f1f5f9;padding:12px 16px;margin:16px 0;border-radius:4px}'
    'nav a{margin-right:14px;color:#0369a1;text-decoration:none;font-weight:600;display:inline-block}'
)


def generate_largeflick_report_and_figures(
    out_dir: Path | str,
    suite_results: dict[str, Any],
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate all 6 PNG+SVG figure pairs and Traditional Chinese REPORT.md / REPORT.html.

    Presentation only: every number is read from `suite_results`, `run_metadata` or files already
    present in `out_dir`; no statistic is recomputed or altered.
    """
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

    # ------------------------------------------------------------------
    # Data-derived quantities used in prose (nothing below is hard-coded)
    # ------------------------------------------------------------------
    fam_m = dict(FAMILY_SIZES)
    fe_f4a = fe_models_df[fe_models_df['family'] == 'F4a_fe_score'] if 'family' in fe_models_df.columns else pd.DataFrame()
    fe_f4b = fe_models_df[fe_models_df['family'] == 'F4b_fe_accuracy'] if 'family' in fe_models_df.columns else pd.DataFrame()
    n_sig = {
        'F1_distal_rms': _count_bonf_sig(f1_df),
        'F2_distal_p95env': _count_bonf_sig(f2_df),
        'F3_wrist_balance': _count_bonf_sig(f3_df),
        'K1_kinematics': _count_bonf_sig(k1_df),
        'F4a_fe_score': _count_bonf_sig(fe_f4a),
        'F4b_fe_accuracy': _count_bonf_sig(fe_f4b),
    }
    scope_n = _scope_numbers(coverage_df)
    n_all_subj = scope_n.get('All', {}).get('n_subjects')
    n_all_txt = str(n_all_subj) if n_all_subj is not None else '（未提供）'
    gov = _load_order_governance(meta, out_path)
    order_info = _order_audit_summary(cortex_order_df)
    data_entries, prov_entries = _collect_stage_files(out_path)
    fs_by_system = _observed_sampling_rates(out_path)
    notch = _notch_summary()
    bp_hz = [float(v) for v in SPEC_PARAMS['bandpass_hz']]
    perf_m_vals = (
        pd.to_numeric(perf_df['family_size'], errors='coerce').dropna().astype(int).unique().tolist()
        if 'family_size' in perf_df.columns
        else []
    )
    perf_m_txt = '、'.join(str(v) for v in sorted(perf_m_vals)) if perf_m_vals else '未提供'
    perf_n_end = int(perf_df['entity'].nunique()) if 'entity' in perf_df.columns else 0
    perf_n_con = int(perf_df['contrast'].nunique()) if 'contrast' in perf_df.columns else 0
    washout_thr = gov.get('short_washout_threshold_s') if isinstance(gov, dict) else None
    try:
        washout_thr_f = float(washout_thr) if washout_thr is not None else SHORT_WASHOUT_THRESHOLD_S
    except (TypeError, ValueError):
        washout_thr_f = SHORT_WASHOUT_THRESHOLD_S
    washout_thr_src = (
        '取自順序治理紀錄 `order_governance`' if washout_thr is not None else 'SPEC §2.2 預設值；本次治理紀錄未提供'
    )

    def _scope_phrase(scope: str) -> str:
        rec = scope_n.get(scope, {})
        if 'n_subjects' not in rec:
            return f'{scope}（未提供）'
        trials = f'，{rec["n_trials"]} 試次' if 'n_trials' in rec else ''
        return f'{scope} `n = {rec["n_subjects"]}`{trials}'

    def _rates_phrase(sys_name: str) -> str:
        rates = fs_by_system.get(sys_name)
        if not rates:
            return '未提供（輸出目錄無可讀之 `trial_channel_emg.csv` 取樣率欄）'
        return '、'.join(f'{r:g} Hz' for r in rates)

    def _bandpass_phrase() -> str:
        items: list[str] = []
        for sys_name in ('Vicon', 'Cortex'):
            for fs in fs_by_system.get(sys_name, []):
                edges = _effective_bandpass_3db(fs)
                if edges is not None:
                    items.append(f'{sys_name} {fs:g} Hz：約 {edges[0]:.1f}–{edges[1]:.1f} Hz')
        return '；'.join(items) if items else '本次未提供取樣率，未計算'

    def _notch_phrase(sys_name: str) -> str:
        bands = notch.get(sys_name)
        if not bands:
            return f'{sys_name}：未提供'
        rates = fs_by_system.get(sys_name, [])
        applied = (
            '、'.join(f'{fs:g} Hz 下套用 {sum(1 for b in bands if b[1] < 0.5 * fs)} 個' for fs in rates)
            if rates
            else '取樣率未提供'
        )
        band_txt = '、'.join(f'{b[0]:g}–{b[1]:g}' for b in bands)
        return f'{sys_name}：{len(bands)} 個帶阻頻帶（{band_txt} Hz；{applied}）'

    # ------------------------------------------------------------------
    # Assemble the single document model
    # ------------------------------------------------------------------
    doc = _ReportDoc('LargeFlick 20 秒 EMG × 表現 × 運動學生物力學深度分析報告')
    doc.callout(
        'provisional',
        '【PROVISIONAL｜事後探索性生物力學再分析】',
        [
            '本報告依事前固定分析契約（`SPEC.md`）對 Vicon 與 Cortex 雙系統 LargeFlick 20.0 秒任務執行無量綱肌電、'
            '腕部穩定平衡、動態滑鼠運動學與受試者內重複量測模型分析。方法層狀態嚴格維持 **`PROVISIONAL`**，'
            '僅供生物力學機制生成與 Phase 2 確認性實驗設計參考，**嚴禁直接作為對外產品行銷實證、絕對 `%MVC` 省力宣稱或因果中介證明**。',
            '統計結果之推論層級與決策規則見第 1 節；未經 SPEC 事前列明之結果一律標示為「參考／事後探索，不作決策」。',
        ],
    )
    doc.para(f'執行識別標記：`{run_tag}`｜繪圖字型鏈：`{", ".join(active_fonts)}`')
    doc.bullets(
        [
            '事前鎖定多重比較家族規模（不可估絕不縮減分母）：'
            + '、'.join(f'`{k} = {v}`' for k, v in fam_m.items())
            + '。',
            '主要決策摘要（僅 All 範圍；規則見第 1 節）達 `p_bonferroni < 0.05` 之項數：'
            + '｜'.join(
                f'{k.split("_")[0]} = **{n_sig.get(k, 0)}/{v}**' for k, v in fam_m.items()
            )
            + '。',
            '受試者層級吻合度與相關一律為 `DESCRIPTIVE_NON_CAUSAL`；Vicon 施測順序為 `ORDER_UNVERIFIED`。',
            f'所有表格完整列出全部資料列（未截斷）；浮點數以 {TABLE_SIG_DIGITS} 位有效數字顯示，完整精度見第 13 節所列資料檔。',
        ]
    )

    # 1. Inference hierarchy ------------------------------------------------
    doc.section('推論層級與決策規則')
    doc.subsection('決策層級（由決策到描述）')
    doc.numbered(
        [
            '**主要決策：F1、F2、F3、K1（All 範圍）**。雙側精確 `2^n` sign-flip 排列檢定 `p_perm`，家族內 Bonferroni '
            '`p_bonferroni = min(1, p_perm × m)`（m 固定：'
            + '、'.join(f'{k.split("_")[0]} = {fam_m[k]}' for k in _PRIMARY_PAIRED_FAMILIES)
            + '；不可估不縮減），以 `p_bonferroni < 0.05` 判定。同時 Bonferroni CI（`sim_ci95_low` / `sim_ci95_high`，'
            '`t(n − 1)` 臨界值 `1 − 0.05 / (2m)`）為同屬主要決策層級之區間估計；其以 t 分布建構，可能與排列檢定判定不一致，'
            '此時判定以 `p_bonferroni` 為準。未校正 paired-t 95% CI 僅描述。',
            '**主要決策：F4a、F4b（All 範圍）**。受試者固定效應＋人內置中＋條件指標＋人內速度之試次層級模型，`CR1` 群聚穩健'
            '共變異與 `t(G − 1)`；`p_bonferroni = min(1, p_emg × m)`（'
            + '、'.join(f'{k.split("_")[0]} = {fam_m[k]}' for k in _PRIMARY_FE_FAMILIES)
            + '），以 `p_bonferroni < 0.05` 判定；同時 Bonferroni CI 之角色同上。',
            '**S1 方向一致性（不作決策）**：Vicon-only 與 Cortex-only 列只用來檢視方向是否與 All 一致。其 `p_perm` / '
            '`p_bonferroni` 受最小可達 p 限制（見 1.2），不得據以宣稱顯著或不顯著。',
            '**描述性（不作決策）**：未校正配對 t 95% CI（`ci95_low` / `ci95_high`）、`dz`、中位數、LOO 範圍'
            '（`loo_min` / `loo_max` / `loo_sign_flip`）、未校正相關 p（`pearson_p`、`spearman_p`）與速度校正截距之名目 p（`adj_*_p_t`）。',
            '**事前列明之次要／機制附錄與固定敏感度（不作決策）**：SPEC §5.2 之結構化附錄（含 `SEC_fe_hittcount`、單位速度代價、'
            'ΔEMG 吻合度、Vicon 相位）與 §5.3 之 S2–S7（含 `SENS_fe_*`）；只檢視穩定度與方向。',
            f'**{LABEL_POST_HOC}**：SPEC 未事前列明之分析，包括任務表現參考對比（ad hoc `m = {perf_m_txt}` 家族與 `p_bonferroni_m9` 欄）、'
            '`SEC_fe_p95env_*`、`SEC_fe_balance_*`、`SEC_fe_proximal_*` FE 模型、以 `Δmean_speed` 為 x 之受試者層級吻合度與相關，'
            '以及圖 5 之遠端 6 肌等權合成指標。',
        ]
    )
    doc.subsection('各分析範圍之最小可達精確 p（由資料計算）')
    min_p_df = _min_attainable_p_table(
        [
            ('F1_distal_rms', f1_df, fam_m['F1_distal_rms']),
            ('F2_distal_p95env', f2_df, fam_m['F2_distal_p95env']),
            ('F3_wrist_balance', f3_df, fam_m['F3_wrist_balance']),
            ('K1_kinematics', k1_df, fam_m['K1_kinematics']),
            (
                'PERF_reference',
                perf_df,
                int(pd.to_numeric(perf_df['family_size'], errors='coerce').max())
                if ('family_size' in perf_df.columns and not perf_df.empty)
                else 0,
            ),
        ]
    )
    doc.para(
        '精確 sign-flip 檢定之最小可達雙側 p 為 `2 / 2^n`（n 為該列配對受試者數）。若 `(2 / 2^n) × m ≥ 0.05`，'
        '該範圍即使所有受試者方向完全一致，也不可能達到 `p_bonferroni < 0.05`；此時「未達門檻」不提供任何效果不存在之證據。'
    )
    unreachable: list[str] = []
    if not min_p_df.empty:
        for _, r in min_p_df.iterrows():
            if r['可達 p_bonferroni < 0.05'] == '否':
                unreachable.append(
                    f'`{r["family"]}`／{r["system_scope"]}（n = {r["n_pairs"]}）：最小 `p_perm` = '
                    f'{_fmt_g(r["min_p_perm（2/2^n）"])}，× {r["family_size_m"]} = {_fmt_g(r["min_p_bonferroni（×m）"])}'
                )
    doc.bullets(
        ['下列範圍之最小可達 `p_bonferroni` ≥ 0.05，無法達到門檻：' + ('；'.join(unreachable) if unreachable else '無（本次所有範圍皆可能達到門檻）') + '。']
    )
    doc.table(min_p_df)
    doc.subsection('欄位說明')
    doc.table(_glossary_table())

    # 2. Sample & system heterogeneity -------------------------------------
    doc.section('樣本覆蓋與系統異質性')
    doc.bullets(
        [
            '分析樣本：' + '；'.join(_scope_phrase(s) for s in SYSTEM_SCOPES) + '（受試者數與試次數取自覆蓋表）。',
            '唯一試次鍵強制驗證 `(subject, task, condition, capture_trial)` 無空值、無重複膨脹，且無任何受試者跨越 Vicon / Cortex 系統。',
            '正式 `%MVC` 分母未成立（`formal_usable = False`），全報告採用受試者內對數振幅比與跨通道固定增益精確抵消之平衡偏移，**絕不使用 `%MVC` 單位**。',
        ]
    )
    doc.subsection('跨系統試次與通道覆蓋表')
    doc.table(coverage_df)
    doc.subsection('系統硬體、取樣率與陷波設定')
    doc.bullets(
        [
            'Vicon：EMG 為 C3D 類比通道（Intel float32），與滑鼠光學點位共用同一硬體時鐘；本次觀測 EMG 取樣率：'
            + _rates_phrase('Vicon')
            + '。',
            'Cortex：EMG 為 Delsys `.hpf` 原生 float32（以對應 `.csv` 逐點核對），動作為另一個 C3D，跨模態硬體延遲／漂移無紀錄；'
            '本次觀測 EMG 原生取樣率：' + _rates_phrase('Cortex') + '。',
            '系統特定陷波（主分析必要步驟，僅套用上限 `< 0.5 fs` 之頻帶）：'
            + '；'.join(_notch_phrase(s) for s in ('Vicon', 'Cortex'))
            + '。固定敏感度 S3 不施作陷波。',
            f'帶通：名目 `[{bp_hz[0]:.2f}, {bp_hz[1]:.2f}] Hz`（`{int(SPEC_PARAMS["filter_order"])}` 階 Butterworth 帶通，`sosfiltfilt`）；'
            '雙向濾波後實際 −3 dB 頻帶依觀測取樣率計算為：' + _bandpass_phrase() + '（見第 11 節）。',
            '兩系統之硬體、取樣率、陷波組合與時間同步方式皆不同。All 範圍之條件差以受試者內對數比表示，可消去固定電極增益，'
            '但無法排除系統特定之濾波或雜訊差異；因此 S1 分層只作方向一致性檢視（見 2.4 與 1.2）。',
        ]
    )
    doc.subsection('LOW_SNR_FLAG 規則、保留政策與分層計數')
    snr_lines = _snr_stratum_counts(snr_df)
    doc.bullets(
        [
            f'規則（SPEC §3.1(4)）：於純淨樣本計算 `bandpass_power_fraction = mean(y_bp²) / mean(x_raw²)` 與陷波後 `notch_rms_uv`；'
            f'`bandpass_power_fraction < {float(SPEC_PARAMS["low_snr_bp_frac"]):g}` 或 `notch_rms_uv < {float(SPEC_PARAMS["low_snr_rms_uv"]):g} µV` '
            '即標記 `low_snr_flag = True`。',
            '保留政策：通過可估門檻之通道全數保留於主分析（含被標記之遠端主力肌通道，以維持平衡）；固定敏感度 S4 排除被標記通道後'
            '重算 F1–F3 與 FE（`SENS_fe_excl_low_snr_*`）。近端 2 肌不進入主家族。',
            '被標記之有效通道數（被標記數 / VALID 通道數）：' + ('｜'.join(snr_lines) if snr_lines else '未提供') + '。',
        ]
    )
    doc.table(snr_df)
    doc.subsection('S1 系統分層相對 All 之方向翻轉計數')
    flip_lines: list[str] = []
    for fam_label, fam_df, val_col in (
        ('F1_distal_rms', f1_df, 'mean_diff'),
        ('F2_distal_p95env', f2_df, 'mean_diff'),
        ('F3_wrist_balance', f3_df, 'mean_diff'),
        ('K1_kinematics', k1_df, 'mean_diff'),
        ('F4a_fe_score', fe_f4a, 'beta_emg'),
        ('F4b_fe_accuracy', fe_f4b, 'beta_emg'),
    ):
        summ = _sign_flip_summary(fam_df, val_col)
        if summ:
            flip_lines.append(
                f'`{fam_label}`（`{val_col}`）：'
                + '；'.join(
                    (f'{s} {fl}/{nc} 項與 All 正負號相反' if nc > 0 else f'{s} 無可比較項目（該範圍無有限估計值）')
                    for s, (nc, fl) in summ.items()
                )
            )
    doc.bullets(
        flip_lines
        + [
            '分母為 All 與該系統皆有有限且非零估計值之項目數。S1 僅為方向一致性檢查；翻轉或一致皆不構成決策證據。'
        ]
    )

    # 3. Performance reference & K1 ----------------------------------------
    doc.section('任務表現參考對比與動態滑鼠運動學 K1')
    doc.bullets(
        [
            'LargeFlick 為短時 20 秒雙階段（大位移彈道甩槍＋拮抗急停微調）瞄準任務；K1 檢核條件 `B` 相對於 `I / DA / HS` '
            '是否放慢甩槍速度或延長低速停留。',
            f'K1（All 範圍）達 `p_bonferroni < 0.05` 之項數：{n_sig["K1_kinematics"]}/{fam_m["K1_kinematics"]}。',
        ]
    )
    doc.figure(0)
    doc.subsection(f'任務表現參考對比（{LABEL_POST_HOC}）')
    doc.para(
        f'**{LABEL_POST_HOC}**：SPEC 未將 Score / accuracy / hittcount 之條件對比列為檢定家族。`p_bonferroni` 欄為 ad hoc '
        f'家族（`family_size` = {perf_m_txt}）之校正值，`p_bonferroni_m9` 為本表 {perf_n_end} 端點 × {perf_n_con} 對比'
        '合併之參考值；兩者皆不作決策。'
    )
    doc.table(_paired_view(perf_df))
    doc.subsection('Q2（速度—準確性取捨）解讀注意事項')
    doc.callout(
        'caveat',
        'Q2 仍未解決（unresolved）',
        [
            '命中率 `B > HS` 之線索源自同一批資料（SPEC §1.2 Q2）；本報告之表現對比屬假說生成，**不是**獨立確認。',
            '`Score`、`accuracy`（`100 × 擊殺數 / 開槍數`）與 `hittcount`（擊殺數）依 SPEC §2.1 為數學相依端點，三者之對比不是三個獨立證據。',
            f'K1 未達門檻（本次 All：{n_sig["K1_kinematics"]}/{fam_m["K1_kinematics"]} 項達門檻）不代表已排除速度—準確性取捨：'
            '受試者數少、檢定力有限，且 K1 只涵蓋 20 秒窗之平均運動學，無法反映逐發瞄準之速度—準確性關係。',
            '因此 Q2 維持未解決；速度校正截距（第 5 節）與吻合度（第 7 節）亦只作描述。',
        ],
    )
    doc.subsection('動態運動學主家族 K1（All / Vicon / Cortex）')
    doc.table(_paired_view(k1_df))

    # 4. F1 / F2 -------------------------------------------------------------
    doc.section(
        f'主分析家族 F1（全窗有效 Δlog2_RMS, m = {fam_m["F1_distal_rms"]}）與 F2（50 ms 爆發峰值 Δlog2_P95env, m = {fam_m["F2_distal_p95env"]}）'
    )
    doc.bullets(
        [
            '**符號約定**：`Δlog2(B / C) < 0` 代表條件 `B` 之全窗有效活化振幅或 `50 ms` 純淨滑動包絡第 95 分位爆發峰值低於對照條件 `C`。',
            '表格同時列出 All / Vicon / Cortex（SPEC §5.3(1)）；只有 All 列之 `p_bonferroni` 作決策，Vicon / Cortex 列（S1）只作方向一致性檢查。',
            '圖 2 只畫 All 範圍：粗線為未校正 paired-t 95% CI（僅描述），細線為同時 Bonferroni 95% CI（決策層級區間）；'
            '判定依 `p_bonferroni < 0.05`，兩者不一致時以 `p_bonferroni` 為準。',
        ]
    )
    doc.figure(1)
    doc.subsection('主家族 F1：遠端 6 主力肌 Δlog2_RMS（All / Vicon / Cortex）')
    doc.table(_paired_view(f1_df))
    doc.subsection('主家族 F2：遠端 6 主力肌 Δlog2_P95env（All / Vicon / Cortex）')
    doc.table(_paired_view(f2_df))

    # 5. F3 & speed -------------------------------------------------------------
    doc.section(f'主分析家族 F3 腕部穩定平衡比（m = {fam_m["F3_wrist_balance"]}）與速度正規化／速度協變量回歸校正')
    doc.bullets(
        [
            '`ext_flex_balance`（背側伸腕幾何平均相對掌側屈腕 `FCR`）與 `rad_uln_balance`（橈偏 `ECR` 相對尺偏 `ECU`）僅於所需肌群同試次同時有效時計算；'
            '條件間對數比值差完全消去未知固定通道增益。',
            '單位速度肌電代價 `Δlog2(RMS / mean_speed)` 為 SPEC §5.2(3) 事前列明之描述性附錄；速度回歸校正截距（`Δmean_speed = 0` 與 '
            '`Δpeak_speed_p95 = 0`）屬 SPEC §4.2(3) 三層排查與 S6 固定敏感度；兩者皆不構成決策家族。',
        ]
    )
    doc.figure(2)
    doc.subsection('主家族 F3：跨通道增益抵消之腕部穩定平衡比（All / Vicon / Cortex）')
    doc.table(_paired_view(f3_df))
    doc.subsection('單位速度神經肌肉代價（事前列明附錄，描述，不作決策）')
    doc.table(_speed_eff_view(speed_eff_df))
    doc.subsection('速度協變量回歸校正截距（名目 p 僅描述）')
    doc.para(
        '`adj_*_p_t` 為 OLS 截距之名目 `t(n − 2)` p（未校正，僅描述）；`adj_*_p_bonf18` 為 `min(1, p × 18)` 之參考值，'
        '並列以免名目 p 被誤讀為決策。兩者皆不作決策。'
    )
    doc.table(_speed_adj_view(speed_eff_df))

    # 6. F4 -------------------------------------------------------------------
    doc.section(
        f'試次層級受試者內重複量測模型 F4a（Score, m = {fam_m["F4a_fe_score"]}）與 F4b（accuracy, m = {fam_m["F4b_fe_accuracy"]}）'
    )
    doc.bullets(
        [
            '採用受試者固定截距＋受試者人內置中（消去個人電極增益與欠缺之 `%MVC` 分母）＋滑鼠條件指標（`B` 為參考）＋人內動態甩槍速度協變量，'
            '搭配小樣本修正 `CR1` 群聚共變異與 `t(G − 1)` 推論；群聚數門檻 `G ≥ 6`，未達者記為 `NOT_ESTIMABLE`（固定家族規模不縮減）。',
        ]
        + _fe_scope_lines(fe_models_df)
    )
    doc.figure(3)
    doc.subsection('主模型 F4a（Score）與 F4b（accuracy）（All / Vicon / Cortex）')
    doc.table(_fe_view(fe_models_df, _PRIMARY_FE_FAMILIES))
    prespec_fe = tuple(
        f
        for f in (fe_models_df['family'].astype(str).unique().tolist() if 'family' in fe_models_df.columns else [])
        if f == 'SEC_fe_hittcount' or f.startswith('SENS_fe_')
    )
    posthoc_fe = tuple(
        f
        for f in (fe_models_df['family'].astype(str).unique().tolist() if 'family' in fe_models_df.columns else [])
        if f not in _PRIMARY_FE_FAMILIES and f not in prespec_fe
    )
    doc.subsection('事前列明之次要 FE 模型與 FE 固定敏感度（不作決策）')
    doc.para(
        '`SEC_fe_hittcount` 為 SPEC §5.2(4) 列明之次要端點模型；`SENS_fe_excl_low_snr_*` 為 S4（SPEC §5.3(4)）；'
        '`SENS_fe_p95speed_*`（以 P95 速度取代平均速度）與 `SENS_fe_unadj_speed_*`（不調整速度，樣本與主模型相同；D008）為 S6（SPEC §5.3(6)）。'
        '其 `p_bonferroni` 欄僅供穩定度參考，不作決策。'
    )
    doc.table(_fe_view(fe_models_df, prespec_fe))
    doc.subsection(f'參考 FE 模型（{LABEL_POST_HOC}）')
    doc.para(
        f'**{LABEL_POST_HOC}**：`SEC_fe_p95env_*`（以 P95 包絡為預測變項）、`SEC_fe_balance_*`（試次層級腕部平衡比）與 '
        '`SEC_fe_proximal_*`（近端 2 肌）未列於 SPEC 之 FE 家族或附錄；其 `family_size` 與 `p_bonferroni` 為程式自訂，不作決策。'
    )
    doc.table(_fe_view(fe_models_df, posthoc_fe))

    # 7. Concordance & Vicon phase ---------------------------------------------
    doc.section('受試者層級聯合吻合度（描述性非因果）與 Vicon 相位切割附錄')
    doc.bullets(
        [
            '個體條件差四象限與相關係數嚴格標註為 `DESCRIPTIVE_NON_CAUSAL`，僅檢視同一位選手在 `B − C` 的肌電／速度變化與命中率／分數變化是否同向吻合，'
            '**絕不宣稱統計中介或因果路徑**；相關之 p 值未校正，不作決策。',
            'ΔEMG 對表現之吻合度為 SPEC §5.2(4) 事前列明之描述；以 `Δmean_speed` 為 x 之列與圖 5 B 為參考／事後探索；'
            '圖 5 A 之遠端 6 肌 Δlog2_RMS 等權平均為本報告之描述性合成指標，SPEC 未定義。',
            '高速彈道推進期（`flick`）與低速急停微調期（`settle`）相位切割只在 Vicon 系統計算（設計前提為動作與 EMG 出自同一 C3D、共用硬體時鐘）；'
            '程式未逐檔核對動作與 EMG 是否取自同一檔案（見第 11 節），相位附錄僅作描述。',
        ]
    )
    doc.figure(4)
    doc.subsection('ΔEMG 對表現之吻合度（事前列明描述，DESCRIPTIVE_NON_CAUSAL）')
    doc.table(_concordance_view(concordance_df, speed_rows=False))
    doc.subsection(f'Δmean_speed 對表現之吻合度（{LABEL_POST_HOC}）')
    doc.table(_concordance_view(concordance_df, speed_rows=True))
    doc.subsection('Vicon 高速甩槍期 vs 低速急停微調期相位附錄（描述，不作決策）')
    phase_tbl = (
        sec_df[sec_df['family'] == 'SEC_vicon_phase_split'] if (not sec_df.empty and 'family' in sec_df.columns) else pd.DataFrame()
    )
    doc.table(_paired_view(phase_tbl))

    # 8. Sensitivities & repeatability -----------------------------------------
    doc.section('七項事前鎖定固定敏感度分析與試次重複性（Repeatability SD）')
    perm_sens, loo_sens, ols_sens = _sensitivity_views(sens_df)
    doc.bullets(
        [
            'S1（雙系統分層）只作方向一致性檢查（見 1.2、2.4）；所有敏感度皆不作決策。',
            'S3（無陷波）、S5（完整 3 次）、S7 / S7b（順序／洗滌）只重算 F1–F3；S4（排除 LOW_SNR）重算 F1–F3 與 FE（FE 部分見 6.2）；'
            'S6 之 FE 部分（P95 速度、未調整速度）亦見 6.2。',
            'S7 依短洗滌切換與觸發旗標排除試次，S7b 另排除有未選入重錄檔之受試者；兩者**不**依觀測順序是否符合規劃順序排除'
            '（`S7_excl_cortex_order_washout_retake` 之 ID 雖含 order，實際排除條件僅如前述）。',
            '`p_val` 欄在 S0–S5、S7 為精確 sign-flip `p_perm`，在 S6a / S6b 為 OLS 截距 `t(n − 2)` p；下表分別以 `p_perm` 與 `p_ols_t` 呈現並附 `p_type` 欄。',
            'S2 之 LOO 最小／最大均值差在 CSV 中存放於 `ci95_low` / `ci95_high` 欄；8.3 改以 `loo_min` / `loo_max` 呈現，該範圍不是信賴區間。',
        ]
    )
    doc.figure(5)
    doc.subsection('條件內跨重複試次變異度（Repeatability SD, ddof = 1）與滿 3 試次完整率')
    doc.table(_summarize_repeatability(rep_df))
    doc.subsection('S0／S1／S3／S4／S5／S7：排列檢定重算（p 類型：精確 sign-flip）')
    doc.table(perm_sens)
    doc.subsection('S2 逐人留一（LOO）範圍')
    doc.table(loo_sens)
    doc.subsection('S6a／S6b：速度協變量 OLS 校正截距（p 類型：OLS t）')
    doc.table(ols_sens)

    # 9. Order / washout / trigger ----------------------------------------------
    doc.section('施測順序、洗滌與觸發稽核（Vicon ORDER_UNVERIFIED／Cortex .hpf 物理時間戳）')
    doc.para('本節保留受試者代碼供受限研究區內稽核；任何對外流通前必須移除受試者代碼。')
    doc.subsection('規劃順序對應來源與順序／洗滌／觸發稽核摘要')
    order_bullets =[f'規劃順序對應來源：{_order_mapping_source_text(gov)}。']
    audit_role = gov.get('planned_order_audit_role') if isinstance(gov, dict) else None
    if isinstance(audit_role, str) and audit_role.strip():
        order_bullets.append(
            f'規劃順序稽核角色（`planned_order_audit_role`）：`{audit_role.strip()}`（取自順序治理紀錄 `order_governance`）。'
        )
    if order_info['n_subjects'] > 0:
        cond_txt = '此比對以上述對應來源為前提；對應來源未經證實時，「相符／不符」亦未經證實。'
        if order_info['has_match_col']:
            order_bullets.append(
                f'Cortex `.hpf` RecordingDate 物理順序與規劃順序比對：{order_info["n_subjects"]} 位 Cortex 受試者中，觀測條件區塊順序與規劃相符 '
                f'{order_info["subj_match"]} 位、不符 {order_info["subj_mismatch"]} 位、無法判定 {order_info["subj_unknown"]} 位；'
                f'以試次計相符 {order_info["trial_match"]}、不符 {order_info["trial_mismatch"]}、無法判定 {order_info["trial_unknown"]}'
                f'（共 {order_info["n_trials"]} 試次）。{cond_txt}'
            )
        else:
            order_bullets.append(
                f'Cortex 稽核表缺 `matches_planned_condition_order` 欄：{order_info["n_subjects"]} 位受試者、{order_info["n_trials"]} 試次之順序比對皆無法判定。'
            )
        order_bullets.append(
            f'短洗滌旗標（跨條件切換洗滌 < {washout_thr_f:g} s；門檻{washout_thr_src}）：'
            + (
                f'{order_info["n_short"]} 個切換試次（涉及 {order_info["n_short_subj"]} 位受試者）'
                if order_info['n_short'] is not None
                else '未提供（缺 `short_washout_flag` 欄）'
            )
            + '；條件內重複間隔不計入洗滌。'
        )
        order_bullets.append(
            '觸發敏感度旗標（`trigger_sensitivity_flag`；`same_onset` 非 True，含 None）：'
            + (
                f'{order_info["n_trig"]} 個試次（涉及 {order_info["n_trig_subj"]} 位受試者）'
                if order_info['n_trig'] is not None
                else '未提供（缺 `trigger_sensitivity_flag` 欄）'
            )
            + '。'
        )
        if order_info['n_retake_subj'] is not None or order_info['n_retake_files'] is not None:
            order_bullets.append(
                '同資料夾未選入之 LargeFlick 重錄檔：'
                + (f'{order_info["n_retake_subj"]} 位受試者' if order_info['n_retake_subj'] is not None else '受試者數未提供')
                + (f'，共 {order_info["n_retake_files"]} 個檔案' if order_info['n_retake_files'] is not None else '')
                + '。'
            )
        if order_info['slot_source_counts']:
            order_bullets.append(
                '規劃順位來源（`planned_slot_source`）之試次分布：'
                + '；'.join(f'`{k}` {v} 試次' for k, v in order_info['slot_source_counts'].items())
                + '。'
            )
        else:
            order_bullets.append('Cortex 稽核表未提供 `planned_slot_source` 欄，規劃順位之逐列來源未記錄。')
    else:
        order_bullets.append('本次無 Cortex 施測順序稽核列（未傳入或為空）。')
    order_bullets.append(
        'S7 依短洗滌、觸發旗標排除（S7b 另排除有未選入重錄檔之受試者），**不**依觀測順序是否符合規劃順序排除。'
    )
    doc.bullets(order_bullets)
    doc.subsection('Vicon 規劃順序（ORDER_UNVERIFIED）')
    vicon_tbl, vicon_src = _vicon_planned_order_view(gov)
    n_unverified = (
        int((vicon_tbl['order_status'].astype(str) == 'ORDER_UNVERIFIED').sum())
        if (not vicon_tbl.empty and 'order_status' in vicon_tbl.columns)
        else 0
    )
    if vicon_src == 'vicon_planned_order':
        doc.para(
            f'下表 {len(vicon_tbl)} 列取自順序治理紀錄 `order_governance` 之 `vicon_planned_order`，其中 {n_unverified} 列為 '
            '`ORDER_UNVERIFIED`；Vicon 數位檔頭無法驗證實際施測順序，表列順序僅為規劃值。'
        )
    elif vicon_src == 'subjects':
        doc.para(
            f'下表 {len(vicon_tbl)} 列由順序治理紀錄 `order_governance` 之 `subjects`（Vicon 列）整理，其中 {n_unverified} 列為 '
            '`ORDER_UNVERIFIED`；規劃順位依上述對應來源推得，C3D 匯出時間不可代用為施測時間戳。'
        )
    else:
        doc.para('本次未提供 Vicon 規劃順序資料；Vicon 施測順序狀態仍為 `ORDER_UNVERIFIED`。')
    doc.table(vicon_tbl)
    doc.subsection('Cortex .hpf 物理時間戳順序、洗滌、重錄檔與觸發稽核表')
    doc.table(cortex_order_df)

    # 10. Secondary appendix ---------------------------------------------------
    doc.section('次要生物力學附錄（近端肌群、遠近端分工偏移、爆發—基底比與輔助指標）')
    doc.para(
        '本節各家族為 SPEC §5.2 事前列明之結構化附錄（描述，不作決策）；附錄內 `p_bonferroni` 之家族數為程式設定，僅供描述。'
    )
    other_sec = (
        sec_df[sec_df['family'] != 'SEC_vicon_phase_split'] if (not sec_df.empty and 'family' in sec_df.columns) else pd.DataFrame()
    )
    doc.table(_paired_view(other_sec))

    # 11. Limitations & known interpretations ------------------------------------
    doc.section('方法限制與已知解讀')
    qc = meta.get('qc_counts')
    qc_dict = qc if isinstance(qc, dict) else {}

    def _qc_val(key: str) -> str:
        return str(qc_dict[key]) if key in qc_dict else '未提供'

    doc.subsection('VERIFY §5 與 DECISIONS 之解讀與限制')
    doc.numbered(
        [
            f'**帶通實際頻帶（VERIFY §5 第 1 點）**：名目帶通 `[{bp_hz[0]:.2f}, {bp_hz[1]:.2f}] Hz` 沿用上游 `/0.802` 校正，'
            '且該校正同時套用於高通端，使高通端往錯誤方向移動；雙向濾波後實際 −3 dB 頻帶為：' + _bandpass_phrase() + '。',
            '**HPF↔CSV 逐點相容（VERIFY §5 第 2 點）**：CSV 數值欄任一格空白而 HPF 為有限值時，整條通道判為 '
            f'`NATIVE_HPF_CSV_PRECISION_MISMATCH` 而拒絕；本次計數：{_qc_val("n_hpf_csv_precision_mismatch")}。',
            '**時鐘驗證（VERIFY §5 第 3 點）**：`float32_division` 只檢查 HPF 原生長度以內之 CSV 時間戳，並要求時間戳單調遞增。',
            '**爆發—基底比對比（VERIFY §5 第 4 點）**：採 `log2(mean BTR_B / mean BTR_C)`（條件內 BTR 算術平均之對數比）；SPEC §5.1 與 §5.2 寫法不一致，只影響附錄。',
            '**FE 閘門（VERIFY §5 第 5 點）**：VIF `< 20` 只檢查 `emg_W` 與 `speed_W`（`speed_W` 不合格時 EMG 模型亦判為不可估）；'
            '縮放條件數須 `< 1e8`；「含 B 且 ≥ 2 條件」在合併後之估計子集判定，不逐人判定；`CR1` 小樣本乘子之參數數 `k` 包含受試者 dummy（較保守）。'
            + _fe_gate_maxima(fe_models_df)
            + '。',
            '**速度校正 OLS（VERIFY §5 第 6 點）**：至少需要 4 對受試者才估計（SPEC 未明定）。',
            '**敏感度範圍（VERIFY §5 第 7 點）**：S3、S5、S7 只重算 F1–F3；S4 重算 F1–F3 與 FE；S5 之「完整 3 次」逐「受試者 × 條件」判定。',
            '**洗滌間隔與觸發旗標（VERIFY §5 第 8 點）**：洗滌間隔＝相鄰選入 `.hpf` 起始時間差減前一檔實際錄製長度，只在選入之 LargeFlick 試次間計算'
            '（不含未選入重錄檔與其他任務）；S7 排除短洗滌切換後之第一個試次；觸發旗標以 `same_onset is not True` 判定，`None` 亦視為有旗標。',
            '**RecordingDate 歧義日期（VERIFY §5 第 9 點）**：非 ISO 之歧義日期格式先試 MDY 再試 DMY。',
            '**配對推論退化防護（VERIFY §5 第 10 點）**：只在 `sd_diff == 0` 時判為退化；捨入量級之近零標準差會使 `dz` 與 `p` 失去意義，需人工檢視。',
            '**Vicon 相位切割（VERIFY §5 第 11 點；D009）**：程式未檢查動作 C3D 與 EMG C3D 是否為同一檔案（上游目前為同一 C3D，使用者決定不加防呆），'
            '故本報告不宣稱相位切割已逐檔驗證為同源。',
            '**結構性限制（VERIFY §5 第 12 點；SPEC §7）**：無正式 `%MVC` 分母；Cortex 跨模態硬體延遲與漂移無紀錄；Vicon 個別試次缺原始數位時間戳'
            '（`ORDER_UNVERIFIED`）；缺逐發擊發事件與實際計分起迄時間。',
            '**包絡閘門（D005）**：50 ms 純淨短窗數不足時，只將 `p95/p90/p50_env_uv` 與 `burst_tonic_ratio` 設為 NaN（`envelope_status = '
            'INSUFFICIENT_CLEAN_BURST_WINDOWS`），通道維持 `VALID`，故該類通道只自 F2 與爆發—基底比排除；本次計數：'
            f'{_qc_val("n_envelope_insufficient")}。',
            '**S6 共同試次（D007）**：S6 與 5.3 之速度校正截距皆以「該指標所需肌群 EMG 有效且運動學有效」之同一批試次等權平均後配對、回歸。',
            '**未調整速度 FE 敏感度之樣本（D008）**：`SENS_fe_unadj_speed_*` 先排除平均速度非有限值之試次，估計樣本與主模型逐列相同。',
        ]
    )
    doc.subsection('品質控管計數（primary_notched）')
    qc_view = _qc_counts_view(qc)
    if qc_view.empty:
        doc.para('品質控管計數：未提供（本次 `run_metadata` 未傳入 `qc_counts`）。')
    else:
        doc.para('下表取自 `run_metadata` 之 `qc_counts`（以 primary_notched 變體計數）。')
    doc.table(qc_view)

    # 12. Governance red lines -----------------------------------------------------
    doc.section('資料治理與對外行銷實證紅線（PROVISIONAL Marketing Red Lines）')
    doc.callout(
        'redline',
        '對外行銷實證紅線',
        [
            f'**探索性再分析定位（`PROVISIONAL`）**：本報告為 N = {n_all_txt} 位既有職業選手資料之事後探索性生物力學再分析。封存後之獨立 '
            'raw-to-table 重算由另一個驗證階段（`largeflick_validate.py`）於本報告封存後另行執行；本報告產生時該驗證尚未執行，'
            '本報告不代表其已通過。工程驗收（`PASS_SYNTHETIC`）或後續驗證通過，皆不構成確認性臨床或可逕行對外發布之產品行銷實證。',
            '**嚴禁 `%MVC` 宣稱**：因正式 `%MVC` 正規化分母未成立（`formal_usable = False`），任何對數倍率差或平衡偏移嚴禁轉寫為「省力 X% MVC」或跨肌群絕對共收縮百分比。',
            '**嚴禁反推開槍分母與每秒擊殺率**：缺逐發開槍紀錄與實際計分起迄暴露時間，禁止由四捨五入 `accuracy` 反推總開槍數，亦禁止將 `20.0 s` 擷取窗當成計分分母計算每秒擊殺率。',
            '**嚴禁因果中介宣稱**：試次層級 `FE + CR1` 斜率與受試者層級四象限吻合度僅描述受試者內共變與方向吻合（`DESCRIPTIVE_NON_CAUSAL`），不得宣稱「因肌電下降故導致分數／命中率提升」。',
            '**跨系統同步與順序限制**：Vicon 個體試次數位施測時間戳未驗證（`ORDER_UNVERIFIED`），Cortex 無跨模態硬體延遲／漂移紀錄；所有發現僅作為 Phase 2 預先註冊、平衡隨機化與硬體同步確認性實驗之設計依據。',
        ],
        ordered=True,
    )

    # 13. Data files -------------------------------------------------------------
    doc.section('資料檔')
    n_present = sum(1 for e in data_entries if e['exists'])
    n_small = sum(1 for e in data_entries if e['inline_text'] is not None)
    doc.para(
        f'下列為本報告產生時輸出目錄中之 CSV / JSON 資料檔（{n_present} 個存在）與已知表格名稱；連結皆為相對路徑。'
        f'其中 {n_small} 個檔案 ≤ 1024 bytes，於本節末附全文。封存流程於報告產生後另寫入之檔案'
        '（例如 `run.json`、`inputs_after.json`、`FINAL_HASHES.json`）不在本清單內。'
    )
    doc.subsection('CSV / JSON 資料表')
    doc.files(data_entries)
    if prov_entries:
        doc.subsection('程式與規格之封存副本')
        doc.files(prov_entries)
    small_entries = [e for e in [*data_entries, *prov_entries] if e['inline_text'] is not None]
    if small_entries:
        doc.subsection('小型檔案全文（≤ 1024 bytes）')
        for e in small_entries:
            doc.preformatted(f'`{e["name"]}` 全文：', str(e['inline_text']), str(e['anchor']))

    md_text = doc.render_md()
    html_text = doc.render_html(_REPORT_CSS)

    report_md_path = out_path / 'REPORT.md'
    report_html_path = out_path / 'REPORT.html'
    report_md_path.write_text(md_text, encoding='utf-8')
    report_html_path.write_text(html_text, encoding='utf-8')

    # Strict size (> 1024 bytes) and local link resolution verification (MD + HTML)
    for fig_file in [*png_paths, *svg_paths]:
        if not fig_file.is_file() or fig_file.stat().st_size <= 1024:
            raise ValueError(f'INVALID_OR_TOO_SMALL_FIGURE: {fig_file}')
    for doc_file in (report_md_path, report_html_path):
        if not doc_file.is_file() or doc_file.stat().st_size <= 1024:
            raise ValueError(f'INVALID_OR_TOO_SMALL_REPORT: {doc_file}')

    verified_links = _verify_html_local_links(report_html_path, out_path)
    verified_md_links = _verify_md_local_links(report_md_path, out_path)

    return dict(
        out_dir=str(out_path),
        report_md=str(report_md_path),
        report_html=str(report_html_path),
        figures_png=[str(p) for p in png_paths],
        figures_svg=[str(p) for p in svg_paths],
        figures_rel=[p.relative_to(out_path).as_posix() for p in [*png_paths, *svg_paths]],
        verified_html_links=verified_links,
        verified_md_links=verified_md_links,
        data_files_listed=[str(e['name']) for e in data_entries if e['exists']],
        report_sections=[t for _, t in doc.sections],
        active_fonts=active_fonts,
    )
