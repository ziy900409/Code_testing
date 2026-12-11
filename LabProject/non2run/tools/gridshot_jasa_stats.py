"""GridShot 150 s JASA paired statistical inference and fixed sensitivity suite.

Implements SPEC.md §6:
- Subject-level paired B - C contrasts with exact 2^n two-sided sign-flip permutation
  (matching `emg_cohort.paired_effect`), paired t(n-1) 95% CI, paired dz, directional
  subject counts, leave-one-out (LOO) stability, and fixed Bonferroni family size 18
  (never shrinking when contrasts are unestimable).
- Speed-adjusted within-subject OLS contrast (`delta_emg ~ 1 + delta_speed`).
- Full pre-specified primary families (F1 MDF, F2 RMS), secondary proximal muscles and
  metrics, JASA quadrant counts, mouse speed contrasts, 7 (+1 Cortex retake/short-rest)
  fixed sensitivities, and Cortex order/rest descriptive summary.
- No study paths or real participant identifiers.
"""
from __future__ import annotations

import json
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

PRIMARY_MUSCLES: tuple[str, ...] = (
    'Extensor Carpi Radialis',
    'Extensor Carpi Ulnaris',
    'Flexor Carpi Radialis',
    '1st Dorsal Interosseous',
    'Abductor Digiti Quinti',
    'Extensor Indicis',
)

SECONDARY_MUSCLES: tuple[str, ...] = (
    'Biceps Brachii',
    'Triceps Brachii',
)

CONTRASTS: tuple[tuple[str, str], ...] = (
    ('B', 'I'),
    ('B', 'DA'),
    ('B', 'HS'),
)

PRIMARY_FAMILY_SIZE: int = 18

_VALID_DIRECTIONS = ('higher_better', 'lower_better', 'two_sided')
_CONDITION_ORDER = {'B': 0, 'I': 1, 'DA': 2, 'HS': 3}
_QUADRANT_ORDER = {'Fatigue': 0, 'Force_Increase': 1, 'Force_Decrease': 2, 'Recovery': 3}
_MUSCLE_ORDER = {m: i for i, m in enumerate(PRIMARY_MUSCLES + SECONDARY_MUSCLES)}

_SPEED_CONTRAST_COLUMNS = [
    'system_scope', 'contrast', 'cond_b', 'cond_c', 'direction', 'status', 'n',
    'family_size', 'mean_diff', 'sd_diff', 'median_diff', 'q1_diff', 'q3_diff',
    'min_diff', 'max_diff', 'ci_low', 'ci_high', 'paired_dz', 'p', 'p_bonferroni',
    'p_method', 'n_favorable', 'n_unfavorable', 'n_tied', 'favorable_fraction',
    'loo_min', 'loo_max', 'loo_sign_flip', 'loo_by_subject_json',
]

_CORTEX_ORDER_COLUMNS = [
    'muscle', 'predictor', 'metric', 'n', 'status',
    'spearman_rho', 'spearman_p', 'ols_slope', 'ols_intercept', 'ols_p', 'r_squared',
]

_QUADRANT_COUNT_COLUMNS = [
    'muscle', 'condition', 'jasa_quadrant', 'count', 'n_valid', 'proportion',
]


def _validate_family_size(family_size: int | None) -> int | None:
    if family_size is None:
        return None
    if isinstance(family_size, (bool, np.bool_)) or not isinstance(family_size, (int, np.integer)):
        raise ValueError('INVALID_FAMILY_SIZE')
    val = int(family_size)
    if val <= 0:
        raise ValueError('INVALID_FAMILY_SIZE')
    return val


def paired_contrast_stats(
    b_values: Iterable[float],
    c_values: Iterable[float],
    direction: str = 'higher_better',
    family_size: int | None = 18,
    subject_ids: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Compute paired B - C statistics with exact 2^n sign-flip permutation and LOO."""
    if direction not in _VALID_DIRECTIONS:
        raise ValueError('INVALID_DIRECTION')
    fam = _validate_family_size(family_size)

    b_arr = np.asarray(list(b_values), dtype=float)
    c_arr = np.asarray(list(c_values), dtype=float)
    if b_arr.ndim != 1 or c_arr.ndim != 1 or len(b_arr) != len(c_arr):
        raise ValueError('MISMATCHED_PAIR_LENGTH')

    sids_list: list[str] | None = None
    if subject_ids is not None:
        sids_list = [str(s) for s in subject_ids]
        if len(sids_list) != len(b_arr):
            raise ValueError('MISMATCHED_SUBJECT_IDS')

    finite = np.isfinite(b_arr) & np.isfinite(c_arr)
    b_clean = b_arr[finite]
    c_clean = c_arr[finite]
    kept_sids = (
        [s for s, keep in zip(sids_list, finite) if keep]
        if sids_list is not None
        else None
    )

    d = b_clean - c_clean
    n = int(len(d))

    n_tied = int(np.sum(d == 0.0))
    if direction == 'higher_better':
        n_favorable: int | None = int(np.sum(d > 0.0))
        n_unfavorable: int | None = int(np.sum(d < 0.0))
    elif direction == 'lower_better':
        n_favorable = int(np.sum(d < 0.0))
        n_unfavorable = int(np.sum(d > 0.0))
    else:
        n_favorable = None
        n_unfavorable = None

    favorable_fraction = (
        float(n_favorable / n)
        if (n > 0 and n_favorable is not None)
        else None
    )

    mean_diff = float(np.mean(d)) if n >= 1 else None
    sd_diff = float(np.std(d, ddof=1)) if n >= 2 else None
    median_diff = float(np.median(d)) if n >= 1 else None
    q1_diff = float(np.percentile(d, 25)) if n >= 1 else None
    q3_diff = float(np.percentile(d, 75)) if n >= 1 else None
    min_diff = float(np.min(d)) if n >= 1 else None
    max_diff = float(np.max(d)) if n >= 1 else None

    if n < 3:
        return dict(
            status='NOT_ESTIMABLE_N_LT_3',
            n=n,
            direction=direction,
            family_size=fam,
            mean_diff=mean_diff,
            sd_diff=sd_diff,
            median_diff=median_diff,
            q1_diff=q1_diff,
            q3_diff=q3_diff,
            min_diff=min_diff,
            max_diff=max_diff,
            ci_low=None,
            ci_high=None,
            paired_dz=None,
            p=None,
            p_bonferroni=None,
            p_method=None,
            n_favorable=n_favorable,
            n_unfavorable=n_unfavorable,
            n_tied=n_tied,
            favorable_fraction=favorable_fraction,
            loo_min=None,
            loo_max=None,
            loo_sign_flip=None,
            loo_by_subject={} if kept_sids is not None else None,
        )

    assert mean_diff is not None and sd_diff is not None
    se = sd_diff / np.sqrt(n)
    half = float(stats.t.ppf(0.975, n - 1) * se)
    ci_low = float(mean_diff - half)
    ci_high = float(mean_diff + half)
    paired_dz = float(mean_diff / sd_diff) if sd_diff > 0.0 else None

    if n <= 16:
        signs = 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1
        perm_means = (signs * d).mean(axis=1)
        p = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - 1e-12))
        p_method = 'exact_2n'
    else:
        rng = np.random.default_rng(0)
        signs = rng.choice((-1.0, 1.0), size=(100000, n))
        perm_means = (signs * d).mean(axis=1)
        p = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - 1e-12))
        p_method = 'monte_carlo_100k'

    p_bonferroni = float(min(1.0, p * fam)) if fam is not None else None

    loo_means = [float(np.delete(d, i).mean()) for i in range(n)]
    loo_min = float(min(loo_means))
    loo_max = float(max(loo_means))
    if mean_diff > 0.0:
        loo_sign_flip = bool(loo_min <= 0.0)
    elif mean_diff < 0.0:
        loo_sign_flip = bool(loo_max >= 0.0)
    else:
        loo_sign_flip = bool(loo_min < 0.0 and loo_max > 0.0)

    loo_by_subject = (
        {sid: float(m) for sid, m in zip(kept_sids, loo_means)}
        if kept_sids is not None
        else None
    )

    return dict(
        status='ESTIMATED',
        n=n,
        direction=direction,
        family_size=fam,
        mean_diff=mean_diff,
        sd_diff=sd_diff,
        median_diff=median_diff,
        q1_diff=q1_diff,
        q3_diff=q3_diff,
        min_diff=min_diff,
        max_diff=max_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        paired_dz=paired_dz,
        p=p,
        p_bonferroni=p_bonferroni,
        p_method=p_method,
        n_favorable=n_favorable,
        n_unfavorable=n_unfavorable,
        n_tied=n_tied,
        favorable_fraction=favorable_fraction,
        loo_min=loo_min,
        loo_max=loo_max,
        loo_sign_flip=loo_sign_flip,
        loo_by_subject=loo_by_subject,
    )


def speed_adjusted_contrast(
    delta_emg: Iterable[float],
    delta_speed: Iterable[float],
) -> dict[str, Any]:
    """Fit within-subject OLS `delta_emg ~ 1 + delta_speed` to estimate speed-adjusted intercept."""
    y_arr = np.asarray(list(delta_emg), dtype=float)
    x_arr = np.asarray(list(delta_speed), dtype=float)
    if y_arr.ndim != 1 or x_arr.ndim != 1 or len(y_arr) != len(x_arr):
        raise ValueError('MISMATCHED_VECTOR_LENGTH')

    finite = np.isfinite(y_arr) & np.isfinite(x_arr)
    y = y_arr[finite]
    x = x_arr[finite]
    n = int(len(y))

    if n < 4 or float(np.std(x)) <= 1e-12:
        return dict(
            status='NOT_ESTIMABLE',
            reason='INSUFFICIENT_N_LT_4' if n < 4 else 'ZERO_SPEED_VARIANCE',
            n=n,
            intercept_adj_diff=None,
            intercept_se=None,
            intercept_t=None,
            intercept_p=None,
            intercept_ci_low=None,
            intercept_ci_high=None,
            beta_speed=None,
            beta_speed_se=None,
            beta_speed_p=None,
            r_squared=None,
        )

    X = np.column_stack([np.ones(n, dtype=float), x])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    intercept = float(coef[0])
    beta_speed = float(coef[1])

    resid = y - (X @ coef)
    df = n - 2
    sse = float(np.dot(resid, resid))
    sst = float(np.sum((y - y.mean()) ** 2))
    y_scale = max(float(np.max(np.abs(y))), 1.0)
    if sse <= 1e-24 * max(sst, y_scale * y_scale):
        sse = 0.0
    s2 = sse / df
    xtx_inv = np.linalg.inv(X.T @ X)
    cov = xtx_inv * s2

    intercept_se = float(np.sqrt(max(0.0, float(cov[0, 0]))))
    beta_speed_se = float(np.sqrt(max(0.0, float(cov[1, 1]))))

    if intercept_se > 0.0:
        intercept_t = float(intercept / intercept_se)
        intercept_p = float(2.0 * stats.t.sf(abs(intercept_t), df))
    else:
        if abs(intercept) <= 1e-12 * y_scale:
            intercept = 0.0
            intercept_t = 0.0
            intercept_p = 1.0
        else:
            intercept_t = float(np.copysign(np.inf, intercept))
            intercept_p = 0.0

    t_crit = float(stats.t.ppf(0.975, df))
    intercept_ci_low = float(intercept - t_crit * intercept_se)
    intercept_ci_high = float(intercept + t_crit * intercept_se)

    if beta_speed_se > 0.0:
        beta_speed_t = float(beta_speed / beta_speed_se)
        beta_speed_p = float(2.0 * stats.t.sf(abs(beta_speed_t), df))
    else:
        beta_speed_p = 1.0 if abs(beta_speed) <= 1e-12 * y_scale else 0.0

    if sst > 0.0:
        r_squared = float(np.clip(1.0 - sse / sst, 0.0, 1.0))
    else:
        r_squared = 1.0 if sse <= 1e-24 else 0.0

    return dict(
        status='ESTIMATED',
        reason=None,
        n=n,
        intercept_adj_diff=intercept,
        intercept_se=intercept_se,
        intercept_t=intercept_t,
        intercept_p=intercept_p,
        intercept_ci_low=intercept_ci_low,
        intercept_ci_high=intercept_ci_high,
        beta_speed=beta_speed,
        beta_speed_se=beta_speed_se,
        beta_speed_p=beta_speed_p,
        r_squared=r_squared,
    )


def _pair_subject_values(
    df: pd.DataFrame,
    cond_b: str,
    cond_c: str,
    value_col: str,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Extract uniquely paired (subject, b_val, c_val) sorted by subject."""
    if df.empty or value_col not in df.columns:
        return [], np.array([], dtype=float), np.array([], dtype=float)

    sub_b = df[df['condition'] == cond_b][['subject', value_col]].copy()
    sub_c = df[df['condition'] == cond_c][['subject', value_col]].copy()

    if sub_b['subject'].duplicated().any() or sub_c['subject'].duplicated().any():
        raise ValueError('DUPLICATE_SUBJECT_CONDITION_ROW')

    merged = pd.merge(
        sub_b.rename(columns={value_col: '_val_b'}),
        sub_c.rename(columns={value_col: '_val_c'}),
        on='subject',
        how='inner',
    )
    if merged.empty:
        return [], np.array([], dtype=float), np.array([], dtype=float)

    merged = merged.sort_values('subject', kind='mergesort')
    b_vals = pd.to_numeric(merged['_val_b'], errors='coerce').to_numpy(dtype=float)
    c_vals = pd.to_numeric(merged['_val_c'], errors='coerce').to_numpy(dtype=float)
    sids = [str(s) for s in merged['subject'].tolist()]
    return sids, b_vals, c_vals


def _flatten_paired_row(
    meta: dict[str, Any],
    res: dict[str, Any],
) -> dict[str, Any]:
    row = dict(meta)
    for k, v in res.items():
        if k == 'loo_by_subject':
            row['loo_by_subject_json'] = (
                json.dumps(v, sort_keys=True) if v is not None else None
            )
        else:
            row[k] = v
    return row


def _run_paired_grid(
    df: pd.DataFrame,
    muscles: tuple[str, ...],
    metric_specs: list[tuple[str, str]],
    family_name: str,
    family_size: int | None,
    system_scope: str = 'All',
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for muscle in muscles:
        mdf = df[df['muscle'] == muscle] if not df.empty else df
        for metric_col, direction in metric_specs:
            for cond_b, cond_c in CONTRASTS:
                sids, b_vals, c_vals = _pair_subject_values(mdf, cond_b, cond_c, metric_col)
                res = paired_contrast_stats(
                    b_vals,
                    c_vals,
                    direction=direction,
                    family_size=family_size,
                    subject_ids=sids,
                )
                meta = dict(
                    family=family_name,
                    metric=metric_col,
                    muscle=muscle,
                    contrast=f'{cond_b}-{cond_c}',
                    cond_b=cond_b,
                    cond_c=cond_c,
                    system_scope=system_scope,
                )
                rows.append(_flatten_paired_row(meta, res))
    return pd.DataFrame(rows)


def _compute_jasa_quadrant_counts(primary_valid: pd.DataFrame) -> pd.DataFrame:
    if primary_valid.empty or 'jasa_quadrant' not in primary_valid.columns:
        return pd.DataFrame(columns=_QUADRANT_COUNT_COLUMNS)

    sub = primary_valid.dropna(subset=['muscle', 'condition', 'jasa_quadrant'])
    if sub.empty:
        return pd.DataFrame(columns=_QUADRANT_COUNT_COLUMNS)

    totals = (
        sub.groupby(['muscle', 'condition'], sort=False)
        .size()
        .rename('n_valid')
        .reset_index()
    )
    counts = (
        sub.groupby(['muscle', 'condition', 'jasa_quadrant'], sort=False)
        .size()
        .rename('count')
        .reset_index()
    )
    out = pd.merge(counts, totals, on=['muscle', 'condition'], how='left')
    out['proportion'] = out['count'].astype(float) / out['n_valid'].astype(float)

    out['_m_ord'] = out['muscle'].map(lambda m: (_MUSCLE_ORDER.get(m, 999), str(m)))
    out['_c_ord'] = out['condition'].map(lambda c: (_CONDITION_ORDER.get(c, 999), str(c)))
    out['_q_ord'] = out['jasa_quadrant'].map(lambda q: (_QUADRANT_ORDER.get(q, 999), str(q)))
    out = (
        out.sort_values(['_m_ord', '_c_ord', '_q_ord'], kind='mergesort')
        .drop(columns=['_m_ord', '_c_ord', '_q_ord'])
        .reset_index(drop=True)
    )
    return out[_QUADRANT_COUNT_COLUMNS]


def _filter_valid_kinematics(kinematics_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if kinematics_df is None:
        return None
    if kinematics_df.empty:
        return kinematics_df.copy()
    kdf = kinematics_df[kinematics_df['status'] == 'VALID'].copy()
    if 'epoch_sec' in kdf.columns:
        epoch_vals = pd.to_numeric(kdf['epoch_sec'], errors='coerce')
        kdf = kdf[np.isclose(epoch_vals.to_numpy(dtype=float), 10.0, equal_nan=False)].copy()
    return kdf


def _compute_speed_contrasts(kinematics_valid: pd.DataFrame | None) -> pd.DataFrame:
    if kinematics_valid is None:
        return pd.DataFrame(columns=_SPEED_CONTRAST_COLUMNS)

    rows: list[dict[str, Any]] = []
    for scope in ('All', 'Vicon', 'Cortex'):
        if scope == 'All' or kinematics_valid.empty:
            sub = kinematics_valid
        else:
            sub = kinematics_valid[kinematics_valid['system'] == scope]
        for cond_b, cond_c in CONTRASTS:
            sids, b_vals, c_vals = _pair_subject_values(
                sub, cond_b, cond_c, 'slope_speed_pct_min'
            )
            res = paired_contrast_stats(
                b_vals,
                c_vals,
                direction='two_sided',
                family_size=None,
                subject_ids=sids,
            )
            meta = dict(
                system_scope=scope,
                contrast=f'{cond_b}-{cond_c}',
                cond_b=cond_b,
                cond_c=cond_c,
            )
            rows.append(_flatten_paired_row(meta, res))
    return pd.DataFrame(rows, columns=_SPEED_CONTRAST_COLUMNS)


def _apply_retake_short_rest_exclusion(
    primary_valid: pd.DataFrame,
    cortex_meta_df: pd.DataFrame,
) -> pd.DataFrame:
    if primary_valid.empty or cortex_meta_df.empty:
        return primary_valid.copy()

    retake_subjects: set[str] = set()
    if 'has_extra_retake_subject' in cortex_meta_df.columns:
        flagged = cortex_meta_df[
            cortex_meta_df['has_extra_retake_subject'].fillna(False).astype(bool)
        ]
        retake_subjects = {str(s) for s in flagged['subject'].tolist()}

    short_rest_pairs: set[tuple[str, str]] = set()
    if 'short_rest_flag' in cortex_meta_df.columns and 'condition' in cortex_meta_df.columns:
        sr = cortex_meta_df[
            cortex_meta_df['short_rest_flag'].fillna(False).astype(bool)
        ]
        short_rest_pairs = {
            (str(s), str(c))
            for s, c in zip(sr['subject'].tolist(), sr['condition'].tolist())
        }

    keep_mask = [
        (str(s) not in retake_subjects) and ((str(s), str(c)) not in short_rest_pairs)
        for s, c in zip(primary_valid['subject'].tolist(), primary_valid['condition'].tolist())
    ]
    return primary_valid.loc[keep_mask].copy()


def _sensitivity_paired_rows(
    sensitivity_name: str,
    df: pd.DataFrame,
    mdf_col: str,
    rms_col: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    metric_defs = (
        ('MDF', mdf_col, 'higher_better'),
        ('RMS', rms_col, 'lower_better'),
    )
    for muscle in PRIMARY_MUSCLES:
        mdf = df[df['muscle'] == muscle] if not df.empty else df
        for metric_label, metric_col, direction in metric_defs:
            for cond_b, cond_c in CONTRASTS:
                sids, b_vals, c_vals = _pair_subject_values(mdf, cond_b, cond_c, metric_col)
                res = paired_contrast_stats(
                    b_vals,
                    c_vals,
                    direction=direction,
                    family_size=PRIMARY_FAMILY_SIZE,
                    subject_ids=sids,
                )
                row = dict(
                    sensitivity=sensitivity_name,
                    metric=metric_label,
                    metric_column=metric_col,
                    muscle=muscle,
                    contrast=f'{cond_b}-{cond_c}',
                    cond_b=cond_b,
                    cond_c=cond_c,
                    direction=direction,
                    status=res['status'],
                    reason=None,
                    n=res['n'],
                    family_size=res['family_size'],
                    estimate=res['mean_diff'],
                    mean_diff=res['mean_diff'],
                    sd_diff=res['sd_diff'],
                    median_diff=res['median_diff'],
                    q1_diff=res['q1_diff'],
                    q3_diff=res['q3_diff'],
                    min_diff=res['min_diff'],
                    max_diff=res['max_diff'],
                    ci_low=res['ci_low'],
                    ci_high=res['ci_high'],
                    paired_dz=res['paired_dz'],
                    p=res['p'],
                    p_bonferroni=res['p_bonferroni'],
                    p_method=res['p_method'],
                    n_favorable=res['n_favorable'],
                    n_unfavorable=res['n_unfavorable'],
                    n_tied=res['n_tied'],
                    favorable_fraction=res['favorable_fraction'],
                    loo_min=res['loo_min'],
                    loo_max=res['loo_max'],
                    loo_sign_flip=res['loo_sign_flip'],
                    intercept_adj_diff=None,
                    intercept_se=None,
                    intercept_t=None,
                    intercept_p=None,
                    intercept_ci_low=None,
                    intercept_ci_high=None,
                    beta_speed=None,
                    beta_speed_se=None,
                    beta_speed_p=None,
                    r_squared=None,
                )
                rows.append(row)
    return rows


def _sensitivity_speed_adjusted_rows(
    primary_valid: pd.DataFrame,
    kinematics_valid: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    metric_defs = (
        ('MDF', 'slope_mdf_pct_min', 'higher_better'),
        ('RMS', 'slope_rms_pct_min', 'lower_better'),
    )
    for muscle in PRIMARY_MUSCLES:
        mdf = primary_valid[primary_valid['muscle'] == muscle] if not primary_valid.empty else primary_valid
        for metric_label, metric_col, direction in metric_defs:
            for cond_b, cond_c in CONTRASTS:
                if kinematics_valid is None or kinematics_valid.empty:
                    adj = dict(
                        status='NOT_ESTIMABLE',
                        reason='NO_KINEMATICS_DATA',
                        n=0,
                        intercept_adj_diff=None,
                        intercept_se=None,
                        intercept_t=None,
                        intercept_p=None,
                        intercept_ci_low=None,
                        intercept_ci_high=None,
                        beta_speed=None,
                        beta_speed_se=None,
                        beta_speed_p=None,
                        r_squared=None,
                    )
                else:
                    emg_sids, emg_b, emg_c = _pair_subject_values(mdf, cond_b, cond_c, metric_col)
                    spd_sids, spd_b, spd_c = _pair_subject_values(
                        kinematics_valid, cond_b, cond_c, 'slope_speed_pct_min'
                    )
                    emg_map = {
                        s: float(b - c)
                        for s, b, c in zip(emg_sids, emg_b, emg_c)
                        if np.isfinite(b) and np.isfinite(c)
                    }
                    spd_map = {
                        s: float(b - c)
                        for s, b, c in zip(spd_sids, spd_b, spd_c)
                        if np.isfinite(b) and np.isfinite(c)
                    }
                    common = sorted(set(emg_map).intersection(spd_map))
                    delta_emg = [emg_map[s] for s in common]
                    delta_speed = [spd_map[s] for s in common]
                    adj = speed_adjusted_contrast(delta_emg, delta_speed)

                p_val = adj['intercept_p']
                p_bonf = (
                    float(min(1.0, p_val * PRIMARY_FAMILY_SIZE))
                    if p_val is not None
                    else None
                )
                row = dict(
                    sensitivity='speed_adjusted',
                    metric=metric_label,
                    metric_column=metric_col,
                    muscle=muscle,
                    contrast=f'{cond_b}-{cond_c}',
                    cond_b=cond_b,
                    cond_c=cond_c,
                    direction=direction,
                    status=adj['status'],
                    reason=adj['reason'],
                    n=adj['n'],
                    family_size=PRIMARY_FAMILY_SIZE,
                    estimate=adj['intercept_adj_diff'],
                    mean_diff=None,
                    sd_diff=None,
                    median_diff=None,
                    q1_diff=None,
                    q3_diff=None,
                    min_diff=None,
                    max_diff=None,
                    ci_low=adj['intercept_ci_low'],
                    ci_high=adj['intercept_ci_high'],
                    paired_dz=None,
                    p=p_val,
                    p_bonferroni=p_bonf,
                    p_method='ols_t' if adj['status'] == 'ESTIMATED' else None,
                    n_favorable=None,
                    n_unfavorable=None,
                    n_tied=None,
                    favorable_fraction=None,
                    loo_min=None,
                    loo_max=None,
                    loo_sign_flip=None,
                    intercept_adj_diff=adj['intercept_adj_diff'],
                    intercept_se=adj['intercept_se'],
                    intercept_t=adj['intercept_t'],
                    intercept_p=adj['intercept_p'],
                    intercept_ci_low=adj['intercept_ci_low'],
                    intercept_ci_high=adj['intercept_ci_high'],
                    beta_speed=adj['beta_speed'],
                    beta_speed_se=adj['beta_speed_se'],
                    beta_speed_p=adj['beta_speed_p'],
                    r_squared=adj['r_squared'],
                )
                rows.append(row)
    return rows


def _compute_cortex_order_summary(
    primary_valid: pd.DataFrame,
    cortex_meta_df: pd.DataFrame | None,
) -> pd.DataFrame:
    if cortex_meta_df is None or cortex_meta_df.empty:
        return pd.DataFrame(columns=_CORTEX_ORDER_COLUMNS)

    cortex_chan = (
        primary_valid[primary_valid['system'] == 'Cortex'].copy()
        if ('system' in primary_valid.columns and not primary_valid.empty)
        else primary_valid.copy()
    )
    if cortex_chan.empty:
        return pd.DataFrame(columns=_CORTEX_ORDER_COLUMNS)

    meta_cols = ['subject', 'condition'] + [
        c for c in ('condition_order_index', 'rest_before_s')
        if c in cortex_meta_df.columns
    ]
    meta_sub = cortex_meta_df[meta_cols].copy()
    if meta_sub.duplicated(subset=['subject', 'condition']).any():
        raise ValueError('DUPLICATE_CORTEX_META_ROW')

    merged = pd.merge(cortex_chan, meta_sub, on=['subject', 'condition'], how='inner')
    rows: list[dict[str, Any]] = []
    for muscle in PRIMARY_MUSCLES:
        sub = merged[merged['muscle'] == muscle]
        for predictor in ('condition_order_index', 'rest_before_s'):
            for metric in ('slope_mdf_pct_min', 'slope_rms_pct_min'):
                if predictor not in sub.columns or metric not in sub.columns:
                    rows.append(
                        dict(
                            muscle=muscle,
                            predictor=predictor,
                            metric=metric,
                            n=0,
                            status='NOT_ESTIMABLE',
                            spearman_rho=None,
                            spearman_p=None,
                            ols_slope=None,
                            ols_intercept=None,
                            ols_p=None,
                            r_squared=None,
                        )
                    )
                    continue

                x_raw = pd.to_numeric(sub[predictor], errors='coerce').to_numpy(dtype=float)
                y_raw = pd.to_numeric(sub[metric], errors='coerce').to_numpy(dtype=float)
                finite = np.isfinite(x_raw) & np.isfinite(y_raw)
                x = x_raw[finite]
                y = y_raw[finite]
                n = int(len(x))

                if n < 3 or float(np.std(x)) <= 1e-12:
                    rows.append(
                        dict(
                            muscle=muscle,
                            predictor=predictor,
                            metric=metric,
                            n=n,
                            status='NOT_ESTIMABLE',
                            spearman_rho=None,
                            spearman_p=None,
                            ols_slope=None,
                            ols_intercept=None,
                            ols_p=None,
                            r_squared=None,
                        )
                    )
                    continue

                lin = stats.linregress(x, y)
                ols_slope = float(lin.slope)
                ols_intercept = float(lin.intercept)
                ols_p = float(lin.pvalue) if np.isfinite(lin.pvalue) else None
                r_squared = float(lin.rvalue ** 2) if np.isfinite(lin.rvalue) else None

                if float(np.std(y)) > 1e-12:
                    sp = stats.spearmanr(x, y)
                    spearman_rho = float(sp.statistic) if np.isfinite(sp.statistic) else None
                    spearman_p = float(sp.pvalue) if np.isfinite(sp.pvalue) else None
                else:
                    spearman_rho = None
                    spearman_p = None

                rows.append(
                    dict(
                        muscle=muscle,
                        predictor=predictor,
                        metric=metric,
                        n=n,
                        status='ESTIMATED',
                        spearman_rho=spearman_rho,
                        spearman_p=spearman_p,
                        ols_slope=ols_slope,
                        ols_intercept=ols_intercept,
                        ols_p=ols_p,
                        r_squared=r_squared,
                    )
                )
    return pd.DataFrame(rows, columns=_CORTEX_ORDER_COLUMNS)


def run_all_contrasts_and_sensitivities(
    channel_df: pd.DataFrame,
    kinematics_df: pd.DataFrame | None = None,
    cortex_meta_df: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Run primary families F1/F2, secondary analyses, kinematics contrasts, and sensitivities."""
    valid_df = (
        channel_df[channel_df['status'] == 'VALID'].copy()
        if not channel_df.empty
        else channel_df.copy()
    )
    primary_valid = (
        valid_df[valid_df['variant'] == 'primary_10s_notched'].copy()
        if not valid_df.empty
        else valid_df.copy()
    )
    unnotched_valid = (
        valid_df[valid_df['variant'] == 'sens_10s_unnotched'].copy()
        if not valid_df.empty
        else valid_df.copy()
    )
    epoch5_valid = (
        valid_df[valid_df['variant'] == 'sens_5s_notched'].copy()
        if not valid_df.empty
        else valid_df.copy()
    )

    primary_f1_mdf = _run_paired_grid(
        primary_valid,
        PRIMARY_MUSCLES,
        [('slope_mdf_pct_min', 'higher_better')],
        family_name='F1_MDF',
        family_size=PRIMARY_FAMILY_SIZE,
    )
    primary_f2_rms = _run_paired_grid(
        primary_valid,
        PRIMARY_MUSCLES,
        [('slope_rms_pct_min', 'lower_better')],
        family_name='F2_RMS',
        family_size=PRIMARY_FAMILY_SIZE,
    )
    secondary_proximal = _run_paired_grid(
        primary_valid,
        SECONDARY_MUSCLES,
        [('slope_mdf_pct_min', 'higher_better'), ('slope_rms_pct_min', 'lower_better')],
        family_name='SECONDARY_PROXIMAL',
        family_size=None,
    )
    secondary_metrics = _run_paired_grid(
        primary_valid,
        PRIMARY_MUSCLES,
        [('slope_mnf_pct_min', 'higher_better'), ('jasa_fatigue_index', 'lower_better')],
        family_name='SECONDARY_METRICS',
        family_size=None,
    )
    jasa_quadrant_counts = _compute_jasa_quadrant_counts(primary_valid)

    kinematics_valid = _filter_valid_kinematics(kinematics_df)
    speed_contrasts = _compute_speed_contrasts(kinematics_valid)

    # Fixed sensitivity suite
    vicon_primary = (
        primary_valid[primary_valid['system'] == 'Vicon'].copy()
        if not primary_valid.empty
        else primary_valid.copy()
    )
    cortex_primary = (
        primary_valid[primary_valid['system'] == 'Cortex'].copy()
        if not primary_valid.empty
        else primary_valid.copy()
    )
    if not primary_valid.empty and 'low_snr_flag' in primary_valid.columns:
        exclude_low_snr_df = primary_valid[
            ~primary_valid['low_snr_flag'].fillna(False).astype(bool)
        ].copy()
    else:
        exclude_low_snr_df = primary_valid.copy()

    sens_rows: list[dict[str, Any]] = []
    sens_rows.extend(
        _sensitivity_paired_rows(
            'system_vicon', vicon_primary, 'slope_mdf_pct_min', 'slope_rms_pct_min'
        )
    )
    sens_rows.extend(
        _sensitivity_paired_rows(
            'system_cortex', cortex_primary, 'slope_mdf_pct_min', 'slope_rms_pct_min'
        )
    )
    sens_rows.extend(
        _sensitivity_paired_rows(
            'unnotched', unnotched_valid, 'slope_mdf_pct_min', 'slope_rms_pct_min'
        )
    )
    sens_rows.extend(
        _sensitivity_paired_rows(
            'theilsen', primary_valid, 'theilsen_mdf_pct_min', 'theilsen_rms_pct_min'
        )
    )
    sens_rows.extend(
        _sensitivity_paired_rows(
            'epoch_5s', epoch5_valid, 'slope_mdf_pct_min', 'slope_rms_pct_min'
        )
    )
    sens_rows.extend(
        _sensitivity_paired_rows(
            'exclude_low_snr', exclude_low_snr_df, 'slope_mdf_pct_min', 'slope_rms_pct_min'
        )
    )
    sens_rows.extend(
        _sensitivity_speed_adjusted_rows(primary_valid, kinematics_valid)
    )
    if cortex_meta_df is not None:
        filtered_retake_df = _apply_retake_short_rest_exclusion(primary_valid, cortex_meta_df)
        sens_rows.extend(
            _sensitivity_paired_rows(
                'exclude_retake_or_short_rest',
                filtered_retake_df,
                'slope_mdf_pct_min',
                'slope_rms_pct_min',
            )
        )

    sensitivities = pd.DataFrame(sens_rows)
    cortex_order_summary = _compute_cortex_order_summary(primary_valid, cortex_meta_df)

    return dict(
        primary_f1_mdf=primary_f1_mdf,
        primary_f2_rms=primary_f2_rms,
        secondary_proximal=secondary_proximal,
        secondary_metrics=secondary_metrics,
        jasa_quadrant_counts=jasa_quadrant_counts,
        speed_contrasts=speed_contrasts,
        sensitivities=sensitivities,
        cortex_order_summary=cortex_order_summary,
    )
