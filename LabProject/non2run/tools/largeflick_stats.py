"""LargeFlick 20 s EMG x Performance x Kinematics biostatistics and sensitivity suite.

Implements verification/largeflick_biomechanics/SPEC.md §3.3, §4.2, §4.3, and §5:
- Strict unique trial-key validation (`subject, task, condition, capture_trial`) and
  single-system subject integrity check (`Vicon` vs `Cortex`).
- Subject-level equal-weight condition aggregation followed by paired `B - C` inference
  with exact `2^n` sign-flip permutation, paired `t(n-1)` 95% CI, simultaneous Bonferroni
  95% CI (fixed family size `m`, never shrunk), paired `dz`, and leave-one-out (`LOO`)
  stability diagnostics.
- Gain-canceling wrist stabilization balances (`ext_flex_balance`, `rad_uln_balance`) on
  jointly valid same-trial muscles (`F3`, `m = 6`).
- Three-tier speed-accuracy / speed-EMG trade-off audit: kinematics contrasts (`K1`, `m = 9`),
  neuromuscular speed-efficiency `Delta log2(RMS / mean_speed)`, and analytic OLS
  speed-adjusted contrast intercepts evaluated at `Delta speed = 0`.
- Trial-level within-subject `FE + within-subject centering + condition indicators (B ref)
  + dynamic speed covariate + CR1 cluster-robust covariance / t(G - 1)` models (`F4a Score`,
  `F4b accuracy`, each `m = 6`) with Frisch-Waugh-Lovell partial regression vectors.
- Secondary biomechanics appendix (proximal muscles, distal-proximal division shift,
  burst-tonic ratio, Vicon single-C3D ballistic flick vs settling phase split),
  descriptive subject-level concordance (`DESCRIPTIVE_NON_CAUSAL`), repeatability SD,
  and all 7 pre-locked fixed sensitivity analyses.
- Contains zero real participant identifiers, filenames, or empirical study paths.
"""
from __future__ import annotations

from typing import Any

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

ALL_MUSCLES: tuple[str, ...] = PRIMARY_MUSCLES + SECONDARY_MUSCLES

CONDITIONS: tuple[str, ...] = ('B', 'I', 'DA', 'HS')

CONTRASTS: tuple[tuple[str, str], ...] = (
    ('B', 'I'),
    ('B', 'DA'),
    ('B', 'HS'),
)

SYSTEM_SCOPES: tuple[str, ...] = ('All', 'Vicon', 'Cortex')

FAMILY_SIZES: dict[str, int] = dict(
    F1_distal_rms=18,
    F2_distal_p95env=18,
    F3_wrist_balance=6,
    K1_kinematics=9,
    F4a_fe_score=6,
    F4b_fe_accuracy=6,
)

_ECR = 'Extensor Carpi Radialis'
_ECU = 'Extensor Carpi Ulnaris'
_FCR = 'Flexor Carpi Radialis'
_KINEMATICS_PRIMARY_METRICS: tuple[str, ...] = (
    'mean_speed_mm_s',
    'peak_speed_p95_mm_s',
    'low_speed_fraction_50',
)
_PERFORMANCE_ENDPOINTS: tuple[str, ...] = ('Score', 'accuracy', 'hittcount')


def _validate_positive_family_size(family_size: int) -> int:
    if isinstance(family_size, (bool, np.bool_)) or not isinstance(family_size, (int, np.integer)):
        raise ValueError('INVALID_FAMILY_SIZE')
    fam = int(family_size)
    if fam < 1:
        raise ValueError('INVALID_FAMILY_SIZE')
    return fam


def _normalize_positive_trial(val: Any) -> int:
    if val is None or isinstance(val, (bool, np.bool_)):
        raise ValueError('INVALID_CAPTURE_TRIAL')
    if isinstance(val, (int, np.integer)):
        ival = int(val)
        if ival < 1:
            raise ValueError('INVALID_CAPTURE_TRIAL')
        return ival
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not np.isfinite(fval) or not fval.is_integer() or int(fval) < 1:
            raise ValueError('INVALID_CAPTURE_TRIAL')
        return int(fval)
    if isinstance(val, str):
        txt = val.strip()
        if not txt.isascii() or not txt.isdigit() or int(txt) < 1:
            raise ValueError('INVALID_CAPTURE_TRIAL')
        return int(txt)
    raise ValueError('INVALID_CAPTURE_TRIAL')


def _bool_array(series: pd.Series) -> np.ndarray:
    return np.array(
        [bool(v) if pd.notna(v) else False for v in series.tolist()],
        dtype=bool,
    )


def validate_unique_trial_keys(
    df: pd.DataFrame,
    key_cols: tuple[str, ...] = ('subject', 'task', 'condition', 'capture_trial'),
    quarantine: bool = False,
) -> pd.DataFrame:
    """Validate required trial keys, positive integer capture_trial, system integrity, and uniqueness."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError('EXPECTED_DATAFRAME')

    missing_cols = [c for c in key_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f'MISSING_TRIAL_KEY_COLUMNS: {missing_cols}')

    out = df.copy()
    if out.empty:
        if 'capture_trial' in out.columns:
            out['capture_trial'] = out['capture_trial'].astype(int)
        return out

    for col in key_cols:
        if out[col].isna().any():
            raise ValueError('NULL_TRIAL_KEY')
        if col != 'capture_trial':
            vals = [str(v).strip() for v in out[col].tolist()]
            if any(v == '' for v in vals):
                raise ValueError('EMPTY_TRIAL_KEY')

    if 'capture_trial' in key_cols:
        out['capture_trial'] = np.array(
            [_normalize_positive_trial(v) for v in out['capture_trial'].tolist()],
            dtype=int,
        )

    if 'condition' in out.columns:
        if not set(out['condition'].unique().tolist()).issubset(set(CONDITIONS)):
            raise ValueError('INVALID_CONDITION')

    if 'system' in out.columns:
        if out['system'].isna().any():
            raise ValueError('NULL_SYSTEM')
        if not set(out['system'].unique().tolist()).issubset({'Vicon', 'Cortex'}):
            raise ValueError('INVALID_SYSTEM')
        if 'subject' in out.columns:
            sys_per_subj = out.groupby('subject')['system'].nunique()
            if (sys_per_subj > 1).any():
                raise ValueError('SUBJECT_CROSSES_SYSTEMS')

    dup_mask = out.duplicated(subset=list(key_cols), keep=False)
    if dup_mask.any():
        if quarantine:
            out = out.loc[~dup_mask].copy().reset_index(drop=True)
        else:
            raise ValueError('DUPLICATE_TRIAL_KEY')

    return out


def compute_paired_inference(
    diffs: np.ndarray | list[float],
    family_size: int,
) -> dict[str, Any]:
    """Compute paired B - C inference with exact 2^n sign-flip permutation, fixed Bonferroni, and LOO."""
    fam = _validate_positive_family_size(family_size)
    arr = np.asarray(diffs, dtype=float)
    if arr.ndim != 1:
        raise ValueError('DIFFS_MUST_BE_1D')

    d = arr[np.isfinite(arr)]
    n = int(len(d))
    n_negative = int(np.sum(d < 0.0))
    n_positive = int(np.sum(d > 0.0))
    n_zero = int(np.sum(d == 0.0))

    if n < 3:
        return dict(
            status='INSUFFICIENT_PAIRS',
            n_pairs=n,
            family_size=fam,
            mean_diff=float(np.mean(d)) if n else np.nan,
            median_diff=float(np.median(d)) if n else np.nan,
            sd_diff=np.nan,
            se_diff=np.nan,
            ci95_low=np.nan,
            ci95_high=np.nan,
            sim_ci95_low=np.nan,
            sim_ci95_high=np.nan,
            dz=np.nan,
            p_perm=np.nan,
            p_bonferroni=np.nan,
            p_t=np.nan,
            q25_diff=np.nan,
            q75_diff=np.nan,
            min_diff=np.nan,
            max_diff=np.nan,
            n_negative=n_negative,
            n_positive=n_positive,
            n_zero=n_zero,
            loo_min=np.nan,
            loo_max=np.nan,
            loo_sign_flip=False,
        )

    mean_diff = float(np.mean(d))
    sd_diff = float(np.std(d, ddof=1))
    se_diff = float(sd_diff / np.sqrt(n))
    median_diff = float(np.median(d))
    q25_diff, q75_diff = [float(v) for v in np.quantile(d, [0.25, 0.75], method='linear')]
    min_diff = float(np.min(d))
    max_diff = float(np.max(d))

    t_crit = float(stats.t.ppf(0.975, n - 1))
    sim_crit = float(stats.t.ppf(1.0 - 0.05 / (2.0 * fam), n - 1))
    ci95_low = float(mean_diff - t_crit * se_diff)
    ci95_high = float(mean_diff + t_crit * se_diff)
    sim_ci95_low = float(mean_diff - sim_crit * se_diff)
    sim_ci95_high = float(mean_diff + sim_crit * se_diff)

    dz = float(mean_diff / sd_diff) if sd_diff > 0.0 else np.nan
    p_t = (
        float(2.0 * stats.t.sf(abs(mean_diff / se_diff), n - 1))
        if se_diff > 0.0
        else (1.0 if mean_diff == 0.0 else 0.0)
    )

    if n <= 20:
        signs = 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1
        perm_means = (signs * d[None, :]).mean(axis=1)
        p_perm = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - 1e-12))
    else:
        rng = np.random.default_rng(0)
        signs = rng.choice((-1.0, 1.0), size=(100000, n))
        perm_means = (signs * d[None, :]).mean(axis=1)
        p_perm = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - 1e-12))

    p_bonferroni = float(min(1.0, p_perm * fam))

    loo_means = np.array([float(np.mean(np.delete(d, i))) for i in range(n)], dtype=float)
    loo_min = float(np.min(loo_means))
    loo_max = float(np.max(loo_means))
    loo_sign_flip = bool(np.any(loo_means * mean_diff < 0.0)) if mean_diff != 0.0 else False

    return dict(
        status='ESTIMATED',
        n_pairs=n,
        family_size=fam,
        mean_diff=mean_diff,
        median_diff=median_diff,
        sd_diff=sd_diff,
        se_diff=se_diff,
        ci95_low=ci95_low,
        ci95_high=ci95_high,
        sim_ci95_low=sim_ci95_low,
        sim_ci95_high=sim_ci95_high,
        dz=dz,
        p_perm=p_perm,
        p_bonferroni=p_bonferroni,
        p_t=p_t,
        q25_diff=q25_diff,
        q75_diff=q75_diff,
        min_diff=min_diff,
        max_diff=max_diff,
        n_negative=n_negative,
        n_positive=n_positive,
        n_zero=n_zero,
        loo_min=loo_min,
        loo_max=loo_max,
        loo_sign_flip=loo_sign_flip,
    )


def compute_speed_adjusted_contrast(
    d_emg: np.ndarray | list[float],
    d_speed: np.ndarray | list[float],
) -> dict[str, Any]:
    """Fit subject-level OLS `d_emg = alpha + beta * d_speed` and evaluate intercept at `d_speed = 0`."""
    y_arr = np.asarray(d_emg, dtype=float)
    x_arr = np.asarray(d_speed, dtype=float)
    if y_arr.ndim != 1 or x_arr.ndim != 1 or len(y_arr) != len(x_arr):
        raise ValueError('MISMATCHED_VECTOR_LENGTH')

    finite = np.isfinite(y_arr) & np.isfinite(x_arr)
    y = y_arr[finite]
    x = x_arr[finite]
    n = int(len(y))

    ssx = float(np.sum((x - np.mean(x)) ** 2)) if n >= 1 else 0.0
    if n < 4 or ssx <= 1e-12:
        return dict(
            status='NOT_ESTIMABLE_SPEED_ADJ',
            n_pairs=n,
            adj_intercept_at_zero_dspeed=np.nan,
            adj_intercept_se=np.nan,
            adj_ci95_low=np.nan,
            adj_ci95_high=np.nan,
            adj_p_t=np.nan,
            slope_beta=np.nan,
            slope_se=np.nan,
            slope_p_t=np.nan,
            r_squared=np.nan,
        )

    xbar = float(np.mean(x))
    ybar = float(np.mean(y))
    beta = float(np.sum((x - xbar) * (y - ybar)) / ssx)
    alpha = float(ybar - beta * xbar)

    resid = y - (alpha + beta * x)
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - ybar) ** 2))
    s2 = max(0.0, sse / (n - 2))

    se_alpha = float(np.sqrt(s2 * (1.0 / n + (xbar ** 2) / ssx)))
    se_beta = float(np.sqrt(s2 / ssx))
    t_crit = float(stats.t.ppf(0.975, n - 2))

    adj_ci95_low = float(alpha - t_crit * se_alpha)
    adj_ci95_high = float(alpha + t_crit * se_alpha)
    adj_p_t = (
        float(2.0 * stats.t.sf(abs(alpha / se_alpha), n - 2))
        if se_alpha > 0.0
        else (1.0 if abs(alpha) <= 1e-15 else 0.0)
    )
    slope_p_t = (
        float(2.0 * stats.t.sf(abs(beta / se_beta), n - 2))
        if se_beta > 0.0
        else (1.0 if abs(beta) <= 1e-15 else 0.0)
    )

    if sst > 1e-24:
        r_squared = float(np.clip(1.0 - sse / sst, 0.0, 1.0))
    else:
        r_squared = 1.0 if sse <= 1e-24 else 0.0

    return dict(
        status='ESTIMATED',
        n_pairs=n,
        adj_intercept_at_zero_dspeed=alpha,
        adj_intercept_se=se_alpha,
        adj_ci95_low=adj_ci95_low,
        adj_ci95_high=adj_ci95_high,
        adj_p_t=adj_p_t,
        slope_beta=beta,
        slope_se=se_beta,
        slope_p_t=slope_p_t,
        r_squared=r_squared,
    )


def _compute_wrist_balance_subject_cells(
    valid_chan_df: pd.DataFrame,
    metric: str,
    min_joint_trials: int = 1,
) -> pd.DataFrame:
    """Compute subject-condition wrist balance from jointly valid same-trial muscles."""
    if metric == 'ext_flex_balance':
        req_muscles = (_ECR, _ECU, _FCR)
    elif metric == 'rad_uln_balance':
        req_muscles = (_ECR, _ECU)
    else:
        raise ValueError(f'UNKNOWN_BALANCE_METRIC: {metric}')

    cols = ['subject', 'system', 'condition', 'n_trials', 'balance_val']
    if valid_chan_df.empty:
        return pd.DataFrame(columns=cols)

    sub = valid_chan_df[valid_chan_df['muscle'].isin(req_muscles)].copy()
    if sub.empty:
        return pd.DataFrame(columns=cols)

    has_sys = 'system' in sub.columns
    if not has_sys:
        sub['system'] = 'All'

    piv = sub.pivot_table(
        index=['subject', 'system', 'condition', 'capture_trial'],
        columns='muscle',
        values='rms_uv',
        aggfunc='first',
    )
    if any(m not in piv.columns for m in req_muscles):
        return pd.DataFrame(columns=cols)

    piv = piv[list(req_muscles)].dropna(how='any')
    if piv.empty:
        return pd.DataFrame(columns=cols)

    pos_mask = np.ones(len(piv), dtype=bool)
    for m in req_muscles:
        arr = piv[m].to_numpy(dtype=float)
        pos_mask &= np.isfinite(arr) & (arr > 0.0)
    piv = piv.loc[pos_mask]
    if piv.empty:
        return pd.DataFrame(columns=cols)

    piv_reset = piv.reset_index()
    rows: list[dict[str, Any]] = []
    for (subj, sys_val, cond), grp in piv_reset.groupby(
        ['subject', 'system', 'condition'], sort=True
    ):
        n_tr = int(len(grp))
        if n_tr < min_joint_trials:
            continue
        mean_ecr = float(np.mean(grp[_ECR].to_numpy(dtype=float)))
        mean_ecu = float(np.mean(grp[_ECU].to_numpy(dtype=float)))
        if metric == 'ext_flex_balance':
            mean_fcr = float(np.mean(grp[_FCR].to_numpy(dtype=float)))
            bal = 0.5 * (np.log2(mean_ecr) + np.log2(mean_ecu)) - np.log2(mean_fcr)
        else:
            bal = np.log2(mean_ecr) - np.log2(mean_ecu)
        rows.append(
            dict(
                subject=str(subj),
                system=str(sys_val),
                condition=str(cond),
                n_trials=n_tr,
                balance_val=float(bal),
            )
        )
    return pd.DataFrame(rows, columns=cols)


def _pair_cells_b_minus_c(
    cells_df: pd.DataFrame,
    cond_b: str,
    cond_c: str,
    value_col: str,
    transform: str = 'diff',
) -> pd.DataFrame:
    """Pair subject condition cells for B - C (`diff`: val_B - val_C; `log2_ratio`: log2(val_B / val_C))."""
    pair_cols = ['subject', 'system', 'val_b', 'val_c', 'diff', 'n_trials_b', 'n_trials_c']
    if cells_df.empty:
        return pd.DataFrame(columns=pair_cols)

    sub_b = cells_df[cells_df['condition'] == cond_b].copy()
    sub_c = cells_df[cells_df['condition'] == cond_c].copy()
    if sub_b.empty or sub_c.empty:
        return pd.DataFrame(columns=pair_cols)

    merged = pd.merge(
        sub_b[['subject', 'system', value_col, 'n_trials']].rename(
            columns={value_col: 'val_b', 'n_trials': 'n_trials_b'}
        ),
        sub_c[['subject', value_col, 'n_trials']].rename(
            columns={value_col: 'val_c', 'n_trials': 'n_trials_c'}
        ),
        on='subject',
        how='inner',
        validate='one_to_one',
    )
    if merged.empty:
        return pd.DataFrame(columns=pair_cols)

    merged = merged.sort_values('subject', kind='mergesort').reset_index(drop=True)
    vb = merged['val_b'].to_numpy(dtype=float)
    vc = merged['val_c'].to_numpy(dtype=float)
    if transform == 'log2_ratio':
        valid = np.isfinite(vb) & np.isfinite(vc) & (vb > 0.0) & (vc > 0.0)
        merged = merged.loc[valid].copy().reset_index(drop=True)
        vb = merged['val_b'].to_numpy(dtype=float)
        vc = merged['val_c'].to_numpy(dtype=float)
        merged['diff'] = np.log2(vb / vc)
    elif transform == 'diff':
        valid = np.isfinite(vb) & np.isfinite(vc)
        merged = merged.loc[valid].copy().reset_index(drop=True)
        merged['diff'] = merged['val_b'].to_numpy(dtype=float) - merged['val_c'].to_numpy(dtype=float)
    else:
        raise ValueError(f'UNKNOWN_PAIR_TRANSFORM: {transform}')

    return merged[pair_cols]


def compute_wrist_balance_contrasts(
    channel_df: pd.DataFrame,
    variant: str = 'primary_notched',
    exclude_low_snr: bool = False,
    min_joint_trials: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute F3 gain-canceling wrist stabilization balance contrasts (`family_size = 6`)."""
    req = {'subject', 'condition', 'capture_trial', 'muscle', 'rms_uv'}
    missing = sorted(req - set(channel_df.columns))
    if missing:
        raise ValueError(f'MISSING_CHANNEL_COLUMNS: {missing}')

    sub = channel_df.copy()
    if 'variant' in sub.columns:
        sub = sub[sub['variant'] == variant].copy()

    key_cols = tuple(
        c for c in ('subject', 'task', 'condition', 'capture_trial', 'muscle') if c in sub.columns
    )
    sub = validate_unique_trial_keys(sub, key_cols=key_cols)
    if 'task' in sub.columns and not sub.empty and sub['task'].nunique() > 1:
        raise ValueError('SINGLE_TASK_REQUIRED')

    has_system_col = 'system' in sub.columns
    if 'status' in sub.columns:
        sub = sub[sub['status'] == 'VALID'].copy()
    if exclude_low_snr and 'low_snr_flag' in sub.columns:
        sub = sub.loc[~_bool_array(sub['low_snr_flag'])].copy()

    if not sub.empty:
        rms_vals = pd.to_numeric(sub['rms_uv'], errors='coerce')
        ok = np.isfinite(rms_vals.to_numpy(dtype=float)) & (rms_vals.to_numpy(dtype=float) > 0.0)
        sub = sub.loc[ok].copy()
        sub['rms_uv'] = rms_vals.loc[sub.index].astype(float)

    fam_f3 = FAMILY_SIZES['F3_wrist_balance']
    summary_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    cells_by_metric = {
        m: _compute_wrist_balance_subject_cells(sub, m, min_joint_trials=min_joint_trials)
        for m in ('ext_flex_balance', 'rad_uln_balance')
    }

    for metric in ('ext_flex_balance', 'rad_uln_balance'):
        cells_all = cells_by_metric[metric]
        for cond_b, cond_c in CONTRASTS:
            paired_all = _pair_cells_b_minus_c(
                cells_all, cond_b, cond_c, 'balance_val', transform='diff'
            )
            for _, r in paired_all.iterrows():
                pair_rows.append(
                    dict(
                        family='F3_wrist_balance',
                        variant=variant,
                        exclude_low_snr=bool(exclude_low_snr),
                        metric=metric,
                        entity=metric,
                        subject=str(r['subject']),
                        system=str(r['system']),
                        contrast=f'{cond_b}-{cond_c}',
                        cond_b=cond_b,
                        cond_c=cond_c,
                        val_b=float(r['val_b']),
                        val_c=float(r['val_c']),
                        diff=float(r['diff']),
                        n_trials_b=int(r['n_trials_b']),
                        n_trials_c=int(r['n_trials_c']),
                    )
                )

            for scope in SYSTEM_SCOPES:
                if scope == 'All':
                    scoped_pairs = paired_all
                elif has_system_col and not paired_all.empty:
                    scoped_pairs = paired_all[paired_all['system'] == scope]
                else:
                    scoped_pairs = paired_all.iloc[0:0]

                diffs = scoped_pairs['diff'].to_numpy(dtype=float) if not scoped_pairs.empty else np.array([], dtype=float)
                inf = compute_paired_inference(diffs, family_size=fam_f3)
                summary_rows.append(
                    dict(
                        family='F3_wrist_balance',
                        variant=variant,
                        exclude_low_snr=bool(exclude_low_snr),
                        system_scope=scope,
                        metric=metric,
                        entity=metric,
                        contrast=f'{cond_b}-{cond_c}',
                        cond_b=cond_b,
                        cond_c=cond_c,
                        **inf,
                    )
                )

    return pd.DataFrame(summary_rows), pd.DataFrame(pair_rows)


def fit_fe_cr1_model(
    df: pd.DataFrame,
    outcome: str,
    predictor_col: str,
    speed_col: str | None = 'mean_speed_mm_s',
    family_size: int = 6,
    min_subjects: int = 6,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit trial-level within-subject centered FE + condition indicators (B ref) + CR1 / t(G-1) model."""
    fam = _validate_positive_family_size(family_size)
    clean_df = validate_unique_trial_keys(
        df, key_cols=('subject', 'task', 'condition', 'capture_trial')
    )
    if not clean_df.empty and clean_df['task'].nunique() > 1:
        raise ValueError('SINGLE_TASK_REQUIRED')

    req_cols = [outcome, predictor_col] + ([speed_col] if speed_col is not None else [])
    missing_cols = [c for c in req_cols if c not in clean_df.columns]

    def _base_not_estimable(reason: str, n_obs: int = 0, n_subj: int = 0) -> dict[str, Any]:
        return dict(
            status='NOT_ESTIMABLE',
            reason=reason,
            outcome=outcome,
            predictor_col=predictor_col,
            speed_col=speed_col,
            family_size=fam,
            n_obs=int(n_obs),
            n_subjects=int(n_subj),
            df_cluster=max(0, int(n_subj) - 1),
            n_params=0,
            beta_emg=np.nan,
            beta_W=np.nan,
            se_emg=np.nan,
            se_W=np.nan,
            t_emg=np.nan,
            p_emg=np.nan,
            p_bonferroni=np.nan,
            ci95_low=np.nan,
            ci95_high=np.nan,
            sim_ci95_low=np.nan,
            sim_ci95_high=np.nan,
            beta_speed=np.nan,
            se_speed=np.nan,
            t_speed=np.nan,
            p_speed=np.nan,
            speed_ci95_low=np.nan,
            speed_ci95_high=np.nan,
            vif_emg=np.nan,
            vif_speed=np.nan,
            condition_number=np.nan,
            r_squared_within=np.nan,
            design_columns=[],
            coefficients={},
        )

    if missing_cols:
        if clean_df.empty:
            return _base_not_estimable('EMPTY_INPUT'), pd.DataFrame()
        raise ValueError(f'MISSING_MODEL_COLUMNS: {missing_cols}')

    sub = clean_df.copy()
    finite_mask = np.ones(len(sub), dtype=bool)
    for col in req_cols:
        sub[col] = pd.to_numeric(sub[col], errors='coerce')
        finite_mask &= np.isfinite(sub[col].to_numpy(dtype=float))
    sub = sub.loc[finite_mask].copy()

    if not sub.empty:
        counts = sub.groupby('subject').size()
        keep_subjects = set(counts[counts >= 2].index.tolist())
        sub = sub.loc[sub['subject'].isin(keep_subjects)].copy()

    if sub.empty:
        return _base_not_estimable('INSUFFICIENT_OBSERVATIONS'), pd.DataFrame()

    sub = sub.sort_values(['subject', 'condition', 'capture_trial'], kind='mergesort').reset_index(
        drop=True
    )
    sorted_subjects = sorted(str(s) for s in sub['subject'].unique().tolist())
    sub['subject'] = sub['subject'].astype(str)
    n_obs = int(len(sub))
    g_clusters = int(len(sorted_subjects))
    present_conditions = set(sub['condition'].unique().tolist())

    if g_clusters < min_subjects:
        return _base_not_estimable('INSUFFICIENT_CLUSTERS_G_LT_MIN', n_obs, g_clusters), pd.DataFrame()
    if 'B' not in present_conditions or len(present_conditions) < 2:
        return (
            _base_not_estimable('INSUFFICIENT_CONDITIONS_OR_MISSING_B', n_obs, g_clusters),
            pd.DataFrame(),
        )

    # Exact within-subject centering on the retained estimation subset
    sub['emg_subject_mean'] = sub.groupby('subject')[predictor_col].transform('mean')
    sub['emg_W'] = sub[predictor_col].to_numpy(dtype=float) - sub['emg_subject_mean'].to_numpy(dtype=float)
    if speed_col is not None:
        sub['speed_subject_mean'] = sub.groupby('subject')[speed_col].transform('mean')
        sub['speed_W'] = sub[speed_col].to_numpy(dtype=float) - sub['speed_subject_mean'].to_numpy(dtype=float)

    # Build design matrix X in exact locked column order
    design_parts: dict[str, np.ndarray] = {
        'intercept': np.ones(n_obs, dtype=float),
    }
    for subj_id in sorted_subjects[1:]:
        design_parts[f'subject_{subj_id}'] = (sub['subject'].to_numpy() == subj_id).astype(float)
    for cond in ('I', 'DA', 'HS'):
        if cond in present_conditions:
            design_parts[f'condition_{cond}'] = (sub['condition'].to_numpy() == cond).astype(float)
    if speed_col is not None:
        design_parts['speed_W'] = sub['speed_W'].to_numpy(dtype=float)
    design_parts['emg_W'] = sub['emg_W'].to_numpy(dtype=float)

    X_df = pd.DataFrame(design_parts)
    design_cols = list(X_df.columns)
    X = np.ascontiguousarray(X_df.to_numpy(dtype=float))
    y = np.ascontiguousarray(sub[outcome].to_numpy(dtype=float))
    _, k_params = X.shape

    res = _base_not_estimable('UNINITIALIZED', n_obs, g_clusters)
    res['n_params'] = int(k_params)
    res['design_columns'] = design_cols

    rank = int(np.linalg.matrix_rank(X))
    if n_obs <= k_params or rank != k_params:
        res['reason'] = 'RANK_DEFICIENT_OR_NO_RESIDUAL_DF'
        return res, pd.DataFrame()

    col_norms = np.linalg.norm(X, axis=0)
    if np.any(col_norms <= 1e-15):
        res['reason'] = 'ZERO_VARIANCE_DESIGN_COLUMN'
        return res, pd.DataFrame()

    cond_number = float(np.linalg.cond(X / col_norms))
    res['condition_number'] = cond_number

    def _partial_and_vif(col_name: str) -> tuple[np.ndarray, np.ndarray, float]:
        idx = design_cols.index(col_name)
        x_col = X[:, idx]
        X_rest = np.delete(X, idx, axis=1)
        resid_x = x_col - X_rest @ np.linalg.lstsq(X_rest, x_col, rcond=None)[0]
        resid_y = y - X_rest @ np.linalg.lstsq(X_rest, y, rcond=None)[0]
        tss_x = float(np.sum((x_col - np.mean(x_col)) ** 2))
        rss_x = float(resid_x @ resid_x)
        vif_val = float(tss_x / rss_x) if rss_x > 1e-20 else np.inf
        return resid_x, resid_y, vif_val

    emg_partial, outcome_partial, vif_emg = _partial_and_vif('emg_W')
    sub['emg_partial'] = emg_partial
    sub['outcome_partial'] = outcome_partial
    res['vif_emg'] = float(vif_emg)

    vif_speed = np.nan
    if speed_col is not None:
        speed_partial, _, vif_speed = _partial_and_vif('speed_W')
        sub['speed_partial'] = speed_partial
        res['vif_speed'] = float(vif_speed)

    if (
        cond_number >= 1e8
        or not np.isfinite(vif_emg)
        or vif_emg >= 20.0
        or (speed_col is not None and (not np.isfinite(vif_speed) or vif_speed >= 20.0))
    ):
        res['reason'] = 'HIGH_COLLINEARITY_OR_ILL_CONDITIONED'
        return res, sub

    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fitted = X @ beta
    e = y - fitted
    sub['fitted'] = fitted
    sub['residual'] = e

    bread = np.linalg.inv(X.T @ X)
    subj_arr = sub['subject'].to_numpy()
    scores = np.stack([X[subj_arr == g].T @ e[subj_arr == g] for g in sorted_subjects])
    cov = (
        (g_clusters / (g_clusters - 1.0))
        * ((n_obs - 1.0) / (n_obs - k_params))
        * (bread @ (scores.T @ scores) @ bread)
    )

    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) < -1e-10):
        res['reason'] = 'INVALID_CR1_COVARIANCE'
        return res, sub

    df_cl = g_clusters - 1
    t_crit = float(stats.t.ppf(0.975, df_cl))
    sim_crit = float(stats.t.ppf(1.0 - 0.05 / (2.0 * fam), df_cl))

    se_vec = np.sqrt(np.maximum(0.0, np.diag(cov)))
    coef_dict: dict[str, dict[str, Any]] = {}
    for idx, col_name in enumerate(design_cols):
        est = float(beta[idx])
        se_val = float(se_vec[idx])
        if se_val > 0.0:
            t_val = float(est / se_val)
            p_val = float(2.0 * stats.t.sf(abs(t_val), df_cl))
        else:
            t_val = 0.0 if abs(est) <= 1e-15 else float(np.copysign(np.inf, est))
            p_val = 1.0 if abs(est) <= 1e-15 else 0.0
        p_bonf = float(min(1.0, p_val * fam))
        coef_dict[col_name] = dict(
            estimate=est,
            se=se_val,
            t=t_val,
            p=p_val,
            p_bonferroni=p_bonf,
            ci95_low=float(est - t_crit * se_val),
            ci95_high=float(est + t_crit * se_val),
            sim_ci95_low=float(est - sim_crit * se_val),
            sim_ci95_high=float(est + sim_crit * se_val),
        )

    y_within = y - sub.groupby('subject')[outcome].transform('mean').to_numpy(dtype=float)
    sst_within = float(y_within @ y_within)
    sse = float(e @ e)
    r2_within = float(np.clip(1.0 - sse / sst_within, 0.0, 1.0)) if sst_within > 1e-20 else np.nan

    emg_c = coef_dict['emg_W']
    res.update(
        status='ESTIMATED',
        reason=None,
        beta_emg=emg_c['estimate'],
        beta_W=emg_c['estimate'],
        se_emg=emg_c['se'],
        se_W=emg_c['se'],
        t_emg=emg_c['t'],
        p_emg=emg_c['p'],
        p_bonferroni=emg_c['p_bonferroni'],
        ci95_low=emg_c['ci95_low'],
        ci95_high=emg_c['ci95_high'],
        sim_ci95_low=emg_c['sim_ci95_low'],
        sim_ci95_high=emg_c['sim_ci95_high'],
        r_squared_within=r2_within,
        coefficients=coef_dict,
        covariance=cov.tolist(),
    )

    if speed_col is not None and 'speed_W' in coef_dict:
        spd_c = coef_dict['speed_W']
        res.update(
            beta_speed=spd_c['estimate'],
            se_speed=spd_c['se'],
            t_speed=spd_c['t'],
            p_speed=spd_c['p'],
            speed_ci95_low=spd_c['ci95_low'],
            speed_ci95_high=spd_c['ci95_high'],
        )

    return res, sub


def _aggregate_subject_condition_cells(
    df: pd.DataFrame,
    metric_col: str,
    require_positive: bool = False,
    min_trials: int = 1,
) -> pd.DataFrame:
    """Equal-weight average valid trials within `(subject, system, condition)`."""
    cols = ['subject', 'system', 'condition', 'n_trials', 'cell_mean', 'cell_sd']
    if df.empty or metric_col not in df.columns:
        return pd.DataFrame(columns=cols)

    sub = df.copy()
    if 'system' not in sub.columns:
        sub['system'] = 'All'

    vals = pd.to_numeric(sub[metric_col], errors='coerce')
    arr = vals.to_numpy(dtype=float)
    mask = np.isfinite(arr)
    if require_positive:
        mask &= arr > 0.0
    sub = sub.loc[mask].copy()
    if sub.empty:
        return pd.DataFrame(columns=cols)
    sub['_v'] = vals.loc[sub.index].astype(float)

    rows: list[dict[str, Any]] = []
    for (subj, sys_val, cond), grp in sub.groupby(['subject', 'system', 'condition'], sort=True):
        v = grp['_v'].to_numpy(dtype=float)
        n_tr = int(len(v))
        if n_tr < min_trials:
            continue
        rows.append(
            dict(
                subject=str(subj),
                system=str(sys_val),
                condition=str(cond),
                n_trials=n_tr,
                cell_mean=float(np.mean(v)),
                cell_sd=float(np.std(v, ddof=1)) if n_tr >= 2 else np.nan,
            )
        )
    return pd.DataFrame(rows, columns=cols)


def _run_entity_contrast_grid(
    cells_by_entity: dict[str, pd.DataFrame],
    entities: tuple[str, ...],
    family_name: str,
    metric_name: str,
    family_size: int,
    transform: str,
    has_system_col: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate paired B - C contrasts across entities, contrasts, and system scopes."""
    summary_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    meta_extra = dict(extra_meta or {})

    for entity in entities:
        cells = cells_by_entity.get(
            entity,
            pd.DataFrame(columns=['subject', 'system', 'condition', 'n_trials', 'cell_mean', 'cell_sd']),
        )
        for cond_b, cond_c in CONTRASTS:
            paired_all = _pair_cells_b_minus_c(
                cells, cond_b, cond_c, 'cell_mean', transform=transform
            )
            for _, r in paired_all.iterrows():
                pair_rows.append(
                    dict(
                        family=family_name,
                        metric=metric_name,
                        entity=entity,
                        subject=str(r['subject']),
                        system=str(r['system']),
                        contrast=f'{cond_b}-{cond_c}',
                        cond_b=cond_b,
                        cond_c=cond_c,
                        val_b=float(r['val_b']),
                        val_c=float(r['val_c']),
                        diff=float(r['diff']),
                        n_trials_b=int(r['n_trials_b']),
                        n_trials_c=int(r['n_trials_c']),
                        **meta_extra,
                    )
                )

            for scope in SYSTEM_SCOPES:
                if scope == 'All':
                    scoped = paired_all
                elif has_system_col and not paired_all.empty:
                    scoped = paired_all[paired_all['system'] == scope]
                else:
                    scoped = paired_all.iloc[0:0]

                diffs = scoped['diff'].to_numpy(dtype=float) if not scoped.empty else np.array([], dtype=float)
                inf = compute_paired_inference(diffs, family_size=family_size)
                summary_rows.append(
                    dict(
                        family=family_name,
                        metric=metric_name,
                        entity=entity,
                        muscle=entity if entity in ALL_MUSCLES else None,
                        system_scope=scope,
                        contrast=f'{cond_b}-{cond_c}',
                        cond_b=cond_b,
                        cond_c=cond_c,
                        **meta_extra,
                        **inf,
                    )
                )

    return pd.DataFrame(summary_rows), pd.DataFrame(pair_rows)


def _safe_pearson_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Compute Pearson r and Spearman rho analytically without ConstantInputWarning."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    n = int(len(xv))
    if n < 3:
        return np.nan, np.nan, np.nan, np.nan

    def _corr_and_p(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        am = a - float(np.mean(a))
        bm = b - float(np.mean(b))
        ssa = float(am @ am)
        ssb = float(bm @ bm)
        scale_a = max(1.0, float(np.max(np.abs(a))))
        scale_b = max(1.0, float(np.max(np.abs(b))))
        if ssa <= 1e-22 * scale_a * scale_a or ssb <= 1e-22 * scale_b * scale_b:
            return np.nan, np.nan
        r_val = float(np.clip((am @ bm) / np.sqrt(ssa * ssb), -1.0, 1.0))
        if abs(r_val) >= 1.0 - 1e-15:
            p_val = 0.0
        else:
            t_stat = r_val * np.sqrt((n - 2.0) / max(1e-30, 1.0 - r_val * r_val))
            p_val = float(2.0 * stats.t.sf(abs(t_stat), n - 2))
        return r_val, p_val

    pearson_r, pearson_p = _corr_and_p(xv, yv)
    rx = stats.rankdata(xv)
    ry = stats.rankdata(yv)
    spearman_rho, spearman_p = _corr_and_p(rx, ry)
    return pearson_r, pearson_p, spearman_rho, spearman_p


def _compute_distal_proximal_shift_cells(
    valid_chan_df: pd.DataFrame,
    proximal_muscle: str,
) -> pd.DataFrame:
    """Compute log2(geom_mean(6 distal)) - log2(proximal) on jointly valid same-trial rows."""
    req_muscles = (*PRIMARY_MUSCLES, proximal_muscle)
    cols = ['subject', 'system', 'condition', 'n_trials', 'cell_mean', 'cell_sd']
    if valid_chan_df.empty:
        return pd.DataFrame(columns=cols)

    sub = valid_chan_df[valid_chan_df['muscle'].isin(req_muscles)].copy()
    if sub.empty:
        return pd.DataFrame(columns=cols)
    if 'system' not in sub.columns:
        sub['system'] = 'All'

    piv = sub.pivot_table(
        index=['subject', 'system', 'condition', 'capture_trial'],
        columns='muscle',
        values='rms_uv',
        aggfunc='first',
    )
    if any(m not in piv.columns for m in req_muscles):
        return pd.DataFrame(columns=cols)

    piv = piv[list(req_muscles)].dropna(how='any')
    if piv.empty:
        return pd.DataFrame(columns=cols)

    pos_mask = np.ones(len(piv), dtype=bool)
    for m in req_muscles:
        arr = piv[m].to_numpy(dtype=float)
        pos_mask &= np.isfinite(arr) & (arr > 0.0)
    piv = piv.loc[pos_mask]
    if piv.empty:
        return pd.DataFrame(columns=cols)

    piv_reset = piv.reset_index()
    rows: list[dict[str, Any]] = []
    for (subj, sys_val, cond), grp in piv_reset.groupby(
        ['subject', 'system', 'condition'], sort=True
    ):
        distal_logs = [
            float(np.log2(np.mean(grp[m].to_numpy(dtype=float)))) for m in PRIMARY_MUSCLES
        ]
        prox_log = float(np.log2(np.mean(grp[proximal_muscle].to_numpy(dtype=float))))
        shift_val = float(np.mean(distal_logs) - prox_log)
        rows.append(
            dict(
                subject=str(subj),
                system=str(sys_val),
                condition=str(cond),
                n_trials=int(len(grp)),
                cell_mean=shift_val,
                cell_sd=np.nan,
            )
        )
    return pd.DataFrame(rows, columns=cols)


def _joint_trial_speed_cells(
    valid_chan_df: pd.DataFrame,
    kin_valid_df: pd.DataFrame,
    family: str,
    entity: str,
) -> pd.DataFrame:
    """Subject x condition cells on trials where the EMG metric AND the kinematics are valid.

    Single definition of the speed-adjusted contrast (SPEC §4.2(3), reused by §5.3(6) / S6,
    DECISIONS D007): a trial enters only if every required muscle's metric is finite and > 0 on
    that trial AND it is kinematics-valid with finite mean_speed_mm_s > 0 (the §4.2(3) joint
    rule). EMG amplitude(s), mean speed and peak-speed P95 are then equal-weight averaged over
    that SAME trial set, so Delta-EMG and Delta-speed always describe the same trials.
    `value` is the cell amplitude mean (F1 `rms_uv`, F2 `p95_env_uv`) or the gain-canceling
    balance from cell amplitude means (F3).
    """
    cols = ['subject', 'system', 'condition', 'n_trials', 'value', 'mean_speed', 'mean_p95_speed']
    if family == 'F3_wrist_balance':
        if entity == 'ext_flex_balance':
            req_muscles: tuple[str, ...] = (_ECR, _ECU, _FCR)
        elif entity == 'rad_uln_balance':
            req_muscles = (_ECR, _ECU)
        else:
            raise ValueError(f'UNKNOWN_BALANCE_METRIC: {entity}')
        metric_col = 'rms_uv'
    elif family in ('F1_distal_rms', 'F2_distal_p95env'):
        req_muscles = (entity,)
        metric_col = 'rms_uv' if family == 'F1_distal_rms' else 'p95_env_uv'
    else:
        raise ValueError(f'UNKNOWN_SPEED_ADJ_FAMILY: {family}')

    keys = ['subject', 'task', 'condition', 'capture_trial']
    if (
        valid_chan_df.empty
        or kin_valid_df.empty
        or metric_col not in valid_chan_df.columns
        or 'mean_speed_mm_s' not in kin_valid_df.columns
    ):
        return pd.DataFrame(columns=cols)

    sub = valid_chan_df[valid_chan_df['muscle'].isin(req_muscles)].copy()
    if sub.empty:
        return pd.DataFrame(columns=cols)
    if 'system' not in sub.columns:
        sub['system'] = 'All'
    sub[metric_col] = pd.to_numeric(sub[metric_col], errors='coerce')
    piv = sub.pivot_table(
        index=['subject', 'system', *keys[1:]],
        columns='muscle',
        values=metric_col,
        aggfunc='first',
    )
    if any(m not in piv.columns for m in req_muscles):
        return pd.DataFrame(columns=cols)
    piv = piv[list(req_muscles)]
    ok = np.ones(len(piv), dtype=bool)
    for m in req_muscles:
        arr = piv[m].to_numpy(dtype=float)
        ok &= np.isfinite(arr) & (arr > 0.0)
    piv = piv.loc[ok].reset_index()
    if piv.empty:
        return pd.DataFrame(columns=cols)

    kin_cols = keys + [c for c in ('mean_speed_mm_s', 'peak_speed_p95_mm_s') if c in kin_valid_df.columns]
    joint = pd.merge(piv, kin_valid_df[kin_cols], on=keys, how='inner')
    if joint.empty:
        return pd.DataFrame(columns=cols)
    spd = pd.to_numeric(joint['mean_speed_mm_s'], errors='coerce').to_numpy(dtype=float)
    joint = joint.loc[np.isfinite(spd) & (spd > 0.0)].copy()
    if joint.empty:
        return pd.DataFrame(columns=cols)
    joint['mean_speed_mm_s'] = pd.to_numeric(joint['mean_speed_mm_s'], errors='coerce')
    if 'peak_speed_p95_mm_s' in joint.columns:
        joint['peak_speed_p95_mm_s'] = pd.to_numeric(joint['peak_speed_p95_mm_s'], errors='coerce')

    rows: list[dict[str, Any]] = []
    for (subj, sys_val, cond), grp in joint.groupby(['subject', 'system', 'condition'], sort=True):
        means = {m: float(np.mean(grp[m].to_numpy(dtype=float))) for m in req_muscles}
        if family == 'F3_wrist_balance':
            if entity == 'ext_flex_balance':
                value = 0.5 * (np.log2(means[_ECR]) + np.log2(means[_ECU])) - np.log2(means[_FCR])
            else:
                value = np.log2(means[_ECR]) - np.log2(means[_ECU])
        else:
            value = means[req_muscles[0]]
        p95_arr = (
            grp['peak_speed_p95_mm_s'].to_numpy(dtype=float)
            if 'peak_speed_p95_mm_s' in grp.columns
            else np.array([], dtype=float)
        )
        p95_fin = p95_arr[np.isfinite(p95_arr)]
        rows.append(
            dict(
                subject=str(subj),
                system=str(sys_val),
                condition=str(cond),
                n_trials=int(len(grp)),
                value=float(value),
                mean_speed=float(np.mean(grp['mean_speed_mm_s'].to_numpy(dtype=float))),
                mean_p95_speed=float(np.mean(p95_fin)) if len(p95_fin) else np.nan,
            )
        )
    return pd.DataFrame(rows, columns=cols)


def _filter_cortex_order_exclusions(
    chan_df: pd.DataFrame,
    cortex_order_df: pd.DataFrame,
    exclude_retake_subjects: bool = False,
) -> pd.DataFrame:
    """Exclude flagged short-washout trials, trigger-sensitive trials, and optionally retake subjects."""
    if chan_df.empty or cortex_order_df.empty:
        return chan_df.copy()

    retake_subjects: set[str] = set()
    if exclude_retake_subjects:
        for col in ('has_extra_retake_subject', 'has_unselected_retake', 'retake_flag'):
            if col in cortex_order_df.columns:
                flagged = cortex_order_df.loc[_bool_array(cortex_order_df[col])]
                retake_subjects.update(str(s) for s in flagged['subject'].tolist())

    has_trial_col = 'capture_trial' in cortex_order_df.columns
    short_trial_keys: set[tuple[str, str, int]] = set()
    short_cond_pairs: set[tuple[str, str]] = set()
    for col in ('short_washout_flag', 'short_rest_flag'):
        if col in cortex_order_df.columns and 'condition' in cortex_order_df.columns:
            flagged = cortex_order_df.loc[_bool_array(cortex_order_df[col])]
            if has_trial_col:
                for s, c, tr in zip(
                    flagged['subject'].tolist(),
                    flagged['condition'].tolist(),
                    flagged['capture_trial'].tolist(),
                ):
                    short_trial_keys.add((str(s), str(c), _normalize_positive_trial(tr)))
            else:
                short_cond_pairs.update(
                    (str(s), str(c))
                    for s, c in zip(flagged['subject'].tolist(), flagged['condition'].tolist())
                )
    for col in ('washout_sec', 'between_condition_washout_s'):
        if col in cortex_order_df.columns and 'condition' in cortex_order_df.columns:
            w = pd.to_numeric(cortex_order_df[col], errors='coerce')
            flagged = cortex_order_df.loc[np.isfinite(w.to_numpy(dtype=float)) & (w.to_numpy(dtype=float) < 60.0)]
            if has_trial_col:
                for s, c, tr in zip(
                    flagged['subject'].tolist(),
                    flagged['condition'].tolist(),
                    flagged['capture_trial'].tolist(),
                ):
                    short_trial_keys.add((str(s), str(c), _normalize_positive_trial(tr)))
            else:
                short_cond_pairs.update(
                    (str(s), str(c))
                    for s, c in zip(flagged['subject'].tolist(), flagged['condition'].tolist())
                )

    trig_trial_keys: set[tuple[str, str, int]] = set()
    for col in ('trigger_sensitivity_flag', 'trigger1_diff_flag'):
        if (
            col in cortex_order_df.columns
            and 'condition' in cortex_order_df.columns
            and has_trial_col
        ):
            flagged = cortex_order_df.loc[_bool_array(cortex_order_df[col])]
            for s, c, tr in zip(
                flagged['subject'].tolist(),
                flagged['condition'].tolist(),
                flagged['capture_trial'].tolist(),
            ):
                trig_trial_keys.add((str(s), str(c), _normalize_positive_trial(tr)))

    keep = [
        (str(s) not in retake_subjects)
        and ((str(s), str(c)) not in short_cond_pairs)
        and ((str(s), str(c), int(tr)) not in short_trial_keys)
        and ((str(s), str(c), int(tr)) not in trig_trial_keys)
        for s, c, tr in zip(
            chan_df['subject'].tolist(),
            chan_df['condition'].tolist(),
            chan_df['capture_trial'].tolist(),
        )
    ]
    return chan_df.loc[keep].copy()


def _build_snr_and_coverage_audits(
    primary_all_chan: pd.DataFrame,
    trial_clean: pd.DataFrame,
    kin_valid_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute 8-muscle LOW_SNR_FLAG stratification table and system coverage table."""
    snr_rows: list[dict[str, Any]] = []
    for scope in SYSTEM_SCOPES:
        c_sub = (
            primary_all_chan
            if scope == 'All'
            else primary_all_chan[primary_all_chan['system'] == scope]
        )
        for muscle in ALL_MUSCLES:
            m_sub = c_sub[c_sub['muscle'] == muscle] if not c_sub.empty else c_sub
            n_total = int(len(m_sub))
            if not m_sub.empty and 'status' in m_sub.columns:
                valid_sub = m_sub[m_sub['status'] == 'VALID']
            else:
                valid_sub = m_sub
            n_valid = int(len(valid_sub))
            if not valid_sub.empty and 'low_snr_flag' in valid_sub.columns:
                n_low_snr = int(np.sum(_bool_array(valid_sub['low_snr_flag'])))
            else:
                n_low_snr = 0
            snr_rows.append(
                dict(
                    system_scope=scope,
                    muscle=muscle,
                    stratum='Primary_Distal_6' if muscle in PRIMARY_MUSCLES else 'Secondary_Proximal_2',
                    n_total_trials=n_total,
                    n_valid_trials=n_valid,
                    n_rejected_trials=n_total - n_valid,
                    n_low_snr_valid=n_low_snr,
                    low_snr_rate_pct=float(100.0 * n_low_snr / n_valid) if n_valid > 0 else np.nan,
                    median_rms_uv=(
                        float(np.nanmedian(pd.to_numeric(valid_sub['rms_uv'], errors='coerce').to_numpy(dtype=float)))
                        if (not valid_sub.empty and 'rms_uv' in valid_sub.columns and n_valid > 0)
                        else np.nan
                    ),
                )
            )

    cov_rows: list[dict[str, Any]] = []
    for scope in SYSTEM_SCOPES:
        t_sub = trial_clean if scope == 'All' else trial_clean[trial_clean['system'] == scope]
        k_sub = kin_valid_df if scope == 'All' else kin_valid_df[kin_valid_df['system'] == scope]
        c_sub = (
            primary_all_chan
            if scope == 'All'
            else primary_all_chan[primary_all_chan['system'] == scope]
        )
        n_subj = int(t_sub['subject'].nunique()) if not t_sub.empty else 0
        n_trials = int(len(t_sub))
        n_kin_valid = int(len(k_sub))
        n_ch_total = int(len(c_sub))
        valid_ch = c_sub[c_sub['status'] == 'VALID'] if (not c_sub.empty and 'status' in c_sub.columns) else c_sub
        n_ch_valid = int(len(valid_ch))
        n_low_snr = (
            int(np.sum(_bool_array(valid_ch['low_snr_flag'])))
            if (not valid_ch.empty and 'low_snr_flag' in valid_ch.columns)
            else 0
        )
        cov_rows.append(
            dict(
                system_scope=scope,
                n_subjects=n_subj,
                n_trials=n_trials,
                n_valid_kinematics_trials=n_kin_valid,
                n_channel_rows=n_ch_total,
                n_valid_channels=n_ch_valid,
                n_rejected_channels=n_ch_total - n_ch_valid,
                n_low_snr_channels=n_low_snr,
                order_verification_status=(
                    'ORDER_UNVERIFIED'
                    if scope == 'Vicon'
                    else ('HPF_7DIGIT_RECORDING_DATE' if scope == 'Cortex' else 'MIXED_VICON_UNVERIFIED_CORTEX_HPF')
                ),
            )
        )
    return pd.DataFrame(snr_rows), pd.DataFrame(cov_rows)


def run_largeflick_statistical_suite(
    channel_df: pd.DataFrame,
    trial_df: pd.DataFrame,
    phase_df: pd.DataFrame | None = None,
    cortex_order_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Execute the complete pre-locked LargeFlick 20 s statistical and sensitivity suite."""
    trial_clean = validate_unique_trial_keys(
        trial_df, key_cols=('subject', 'task', 'condition', 'capture_trial')
    )
    if not trial_clean.empty and trial_clean['task'].nunique() > 1:
        raise ValueError('SINGLE_TASK_REQUIRED')
    if 'system' not in trial_clean.columns:
        trial_clean['system'] = 'All'

    chan_keys = ('subject', 'task', 'condition', 'capture_trial', 'muscle') + (
        ('variant',) if 'variant' in channel_df.columns else ()
    )
    chan_clean = validate_unique_trial_keys(channel_df, key_cols=chan_keys)
    if not chan_clean.empty and chan_clean['task'].nunique() > 1:
        raise ValueError('SINGLE_TASK_REQUIRED')
    if 'variant' not in chan_clean.columns:
        chan_clean['variant'] = 'primary_notched'
    if 'status' not in chan_clean.columns:
        chan_clean['status'] = 'VALID'
    if 'system' not in chan_clean.columns:
        subj_sys = dict(zip(trial_clean['subject'].astype(str), trial_clean['system'].astype(str)))
        chan_clean['system'] = [subj_sys.get(str(s), 'All') for s in chan_clean['subject'].tolist()]

    # Verify cross-table subject-system consistency
    combined_sys = pd.concat(
        [
            trial_clean[['subject', 'system']].astype(str),
            chan_clean[['subject', 'system']].astype(str),
        ],
        ignore_index=True,
    )
    if not combined_sys.empty and (combined_sys.groupby('subject')['system'].nunique() > 1).any():
        raise ValueError('SUBJECT_CROSSES_SYSTEMS')

    # Derived helper columns if omitted
    if 'burst_tonic_ratio' not in chan_clean.columns and {'p95_env_uv', 'p50_env_uv'}.issubset(chan_clean.columns):
        p95_v = pd.to_numeric(chan_clean['p95_env_uv'], errors='coerce').to_numpy(dtype=float)
        p50_v = pd.to_numeric(chan_clean['p50_env_uv'], errors='coerce').to_numpy(dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            chan_clean['burst_tonic_ratio'] = np.where(
                np.isfinite(p95_v) & np.isfinite(p50_v) & (p50_v > 0.0),
                p95_v / p50_v,
                np.nan,
            )
    if 'iemg_uv_s' not in chan_clean.columns and 'mav_uv' in chan_clean.columns:
        mav_v = pd.to_numeric(chan_clean['mav_uv'], errors='coerce').to_numpy(dtype=float)
        chan_clean['iemg_uv_s'] = np.where(np.isfinite(mav_v), 20.0 * mav_v, np.nan)

    primary_all_chan = chan_clean[chan_clean['variant'] == 'primary_notched'].copy()
    primary_valid_chan = primary_all_chan[primary_all_chan['status'] == 'VALID'].copy()
    unnotched_valid_chan = chan_clean[
        (chan_clean['variant'] == 'sens_unnotched') & (chan_clean['status'] == 'VALID')
    ].copy()

    if 'kinematics_status' in trial_clean.columns:
        kin_valid_df = trial_clean[trial_clean['kinematics_status'].isin(('VALID', 'VALID_KINEMATICS'))].copy()
    elif 'status' in trial_clean.columns:
        kin_valid_df = trial_clean[trial_clean['status'].isin(('VALID', 'VALID_KINEMATICS'))].copy()
    else:
        kin_valid_df = trial_clean.copy()

    snr_audit_df, coverage_df = _build_snr_and_coverage_audits(
        primary_all_chan, trial_clean, kin_valid_df
    )

    # --- 1. F1_distal_rms (m = 18) & F2_distal_p95env (m = 18) ---
    f1_cells = {
        m: _aggregate_subject_condition_cells(
            primary_valid_chan[primary_valid_chan['muscle'] == m], 'rms_uv', require_positive=True
        )
        for m in PRIMARY_MUSCLES
    }
    f1_df, f1_pairs = _run_entity_contrast_grid(
        f1_cells,
        PRIMARY_MUSCLES,
        family_name='F1_distal_rms',
        metric_name='log2_rms_ratio',
        family_size=FAMILY_SIZES['F1_distal_rms'],
        transform='log2_ratio',
    )

    f2_cells = {
        m: _aggregate_subject_condition_cells(
            primary_valid_chan[primary_valid_chan['muscle'] == m],
            'p95_env_uv',
            require_positive=True,
        )
        for m in PRIMARY_MUSCLES
    }
    f2_df, f2_pairs = _run_entity_contrast_grid(
        f2_cells,
        PRIMARY_MUSCLES,
        family_name='F2_distal_p95env',
        metric_name='log2_p95env_ratio',
        family_size=FAMILY_SIZES['F2_distal_p95env'],
        transform='log2_ratio',
    )

    # --- 2. F3_wrist_balance (m = 6) ---
    f3_df, f3_pairs = compute_wrist_balance_contrasts(
        chan_clean, variant='primary_notched', exclude_low_snr=False
    )

    # --- 3. K1_kinematics (m = 9) ---
    k1_cells = {
        km: _aggregate_subject_condition_cells(kin_valid_df, km, require_positive=False)
        for km in _KINEMATICS_PRIMARY_METRICS
    }
    k1_df, k1_pairs = _run_entity_contrast_grid(
        k1_cells,
        _KINEMATICS_PRIMARY_METRICS,
        family_name='K1_kinematics',
        metric_name='kinematics_diff',
        family_size=FAMILY_SIZES['K1_kinematics'],
        transform='diff',
    )

    # --- 4. Performance reference contrasts (m = 3 per endpoint, plus m = 9 column) ---
    perf_cells = {
        ep: _aggregate_subject_condition_cells(trial_clean, ep, require_positive=False)
        for ep in _PERFORMANCE_ENDPOINTS
    }
    perf_contrasts_df, perf_pairs = _run_entity_contrast_grid(
        perf_cells,
        _PERFORMANCE_ENDPOINTS,
        family_name='PERF_reference',
        metric_name='endpoint_diff',
        family_size=3,
        transform='diff',
    )
    if not perf_contrasts_df.empty:
        p_vals = pd.to_numeric(perf_contrasts_df['p_perm'], errors='coerce').to_numpy(dtype=float)
        perf_contrasts_df['p_bonferroni_m9'] = np.where(
            np.isfinite(p_vals), np.minimum(1.0, p_vals * 9.0), np.nan
        )

    # --- 5. Speed-Efficiency & Speed-Covariate-Adjusted Contrasts ---
    kin_trial_cols = ['subject', 'task', 'condition', 'capture_trial'] + [
        c for c in ('mean_speed_mm_s', 'peak_speed_p95_mm_s') if c in kin_valid_df.columns
    ]
    joint_chan_kin = pd.merge(
        primary_valid_chan,
        kin_valid_df[kin_trial_cols],
        on=['subject', 'task', 'condition', 'capture_trial'],
        how='inner',
    )
    speed_eff_rows: list[dict[str, Any]] = []
    for muscle in PRIMARY_MUSCLES:
        msub = joint_chan_kin[joint_chan_kin['muscle'] == muscle].copy() if not joint_chan_kin.empty else joint_chan_kin
        if not msub.empty and {'rms_uv', 'mean_speed_mm_s'}.issubset(msub.columns):
            rms_v = pd.to_numeric(msub['rms_uv'], errors='coerce').to_numpy(dtype=float)
            spd_v = pd.to_numeric(msub['mean_speed_mm_s'], errors='coerce').to_numpy(dtype=float)
            keep_j = np.isfinite(rms_v) & (rms_v > 0.0) & np.isfinite(spd_v) & (spd_v > 0.0)
            msub = msub.loc[keep_j].copy()
            msub['rms_uv'] = rms_v[keep_j]
            msub['mean_speed_mm_s'] = spd_v[keep_j]
            if 'peak_speed_p95_mm_s' in msub.columns:
                msub['peak_speed_p95_mm_s'] = pd.to_numeric(
                    msub['peak_speed_p95_mm_s'], errors='coerce'
                )
        else:
            msub = pd.DataFrame()

        # Aggregate jointly valid trials per (subject, system, condition)
        cell_rows: list[dict[str, Any]] = []
        if not msub.empty:
            for (subj, sys_val, cond), grp in msub.groupby(
                ['subject', 'system', 'condition'], sort=True
            ):
                mean_rms = float(np.mean(grp['rms_uv'].to_numpy(dtype=float)))
                mean_spd = float(np.mean(grp['mean_speed_mm_s'].to_numpy(dtype=float)))
                p95_arr = (
                    grp['peak_speed_p95_mm_s'].to_numpy(dtype=float)
                    if 'peak_speed_p95_mm_s' in grp.columns
                    else np.array([], dtype=float)
                )
                p95_fin = p95_arr[np.isfinite(p95_arr)]
                mean_p95_spd = float(np.mean(p95_fin)) if len(p95_fin) else np.nan
                cell_rows.append(
                    dict(
                        subject=str(subj),
                        system=str(sys_val),
                        condition=str(cond),
                        n_trials=int(len(grp)),
                        mean_rms=mean_rms,
                        mean_speed=mean_spd,
                        mean_p95_speed=mean_p95_spd,
                        rms_per_speed=mean_rms / mean_spd,
                    )
                )
        jcells = pd.DataFrame(cell_rows)

        for cond_b, cond_c in CONTRASTS:
            for scope in SYSTEM_SCOPES:
                sc_cells = (
                    jcells
                    if (scope == 'All' or jcells.empty)
                    else jcells[jcells['system'] == scope]
                )
                paired_eff = _pair_cells_b_minus_c(
                    sc_cells, cond_b, cond_c, 'rms_per_speed', transform='log2_ratio'
                )
                paired_rms = _pair_cells_b_minus_c(
                    sc_cells, cond_b, cond_c, 'mean_rms', transform='log2_ratio'
                )
                paired_mspd = _pair_cells_b_minus_c(
                    sc_cells, cond_b, cond_c, 'mean_speed', transform='diff'
                )
                paired_pspd = _pair_cells_b_minus_c(
                    sc_cells, cond_b, cond_c, 'mean_p95_speed', transform='diff'
                )

                eff_diffs = (
                    paired_eff['diff'].to_numpy(dtype=float)
                    if not paired_eff.empty
                    else np.array([], dtype=float)
                )
                eff_inf = compute_paired_inference(eff_diffs, family_size=18)

                # Align by subject for speed-adjusted OLS
                rms_map = dict(zip(paired_rms['subject'], paired_rms['diff'])) if not paired_rms.empty else {}
                mspd_map = dict(zip(paired_mspd['subject'], paired_mspd['diff'])) if not paired_mspd.empty else {}
                pspd_map = dict(zip(paired_pspd['subject'], paired_pspd['diff'])) if not paired_pspd.empty else {}

                common_m = sorted(set(rms_map) & set(mspd_map))
                adj_mean = compute_speed_adjusted_contrast(
                    [rms_map[s] for s in common_m],
                    [mspd_map[s] for s in common_m],
                )
                common_p = sorted(set(rms_map) & set(pspd_map))
                adj_p95 = compute_speed_adjusted_contrast(
                    [rms_map[s] for s in common_p],
                    [pspd_map[s] for s in common_p],
                )

                speed_eff_rows.append(
                    dict(
                        system_scope=scope,
                        muscle=muscle,
                        contrast=f'{cond_b}-{cond_c}',
                        cond_b=cond_b,
                        cond_c=cond_c,
                        n_joint_pairs=eff_inf['n_pairs'],
                        raw_dlog2_rms_mean=(
                            float(np.mean(list(rms_map.values()))) if rms_map else np.nan
                        ),
                        raw_dmean_speed_mean=(
                            float(np.mean(list(mspd_map.values()))) if mspd_map else np.nan
                        ),
                        raw_dp95_speed_mean=(
                            float(np.mean(list(pspd_map.values()))) if pspd_map else np.nan
                        ),
                        eff_status=eff_inf['status'],
                        eff_mean_diff=eff_inf['mean_diff'],
                        eff_sd_diff=eff_inf['sd_diff'],
                        eff_ci95_low=eff_inf['ci95_low'],
                        eff_ci95_high=eff_inf['ci95_high'],
                        eff_sim_ci95_low=eff_inf['sim_ci95_low'],
                        eff_sim_ci95_high=eff_inf['sim_ci95_high'],
                        eff_dz=eff_inf['dz'],
                        eff_p_perm=eff_inf['p_perm'],
                        eff_p_bonferroni=eff_inf['p_bonferroni'],
                        eff_loo_min=eff_inf['loo_min'],
                        eff_loo_max=eff_inf['loo_max'],
                        eff_loo_sign_flip=eff_inf['loo_sign_flip'],
                        adj_mean_speed_status=adj_mean['status'],
                        adj_mean_speed_n=adj_mean['n_pairs'],
                        adj_mean_speed_intercept=adj_mean['adj_intercept_at_zero_dspeed'],
                        adj_mean_speed_se=adj_mean['adj_intercept_se'],
                        adj_mean_speed_ci95_low=adj_mean['adj_ci95_low'],
                        adj_mean_speed_ci95_high=adj_mean['adj_ci95_high'],
                        adj_mean_speed_p_t=adj_mean['adj_p_t'],
                        adj_mean_speed_p_bonf18=(
                            float(min(1.0, adj_mean['adj_p_t'] * 18.0))
                            if np.isfinite(adj_mean['adj_p_t'])
                            else np.nan
                        ),
                        adj_mean_speed_slope=adj_mean['slope_beta'],
                        adj_mean_speed_slope_p_t=adj_mean['slope_p_t'],
                        adj_mean_speed_r2=adj_mean['r_squared'],
                        adj_p95_speed_status=adj_p95['status'],
                        adj_p95_speed_n=adj_p95['n_pairs'],
                        adj_p95_speed_intercept=adj_p95['adj_intercept_at_zero_dspeed'],
                        adj_p95_speed_se=adj_p95['adj_intercept_se'],
                        adj_p95_speed_ci95_low=adj_p95['adj_ci95_low'],
                        adj_p95_speed_ci95_high=adj_p95['adj_ci95_high'],
                        adj_p95_speed_p_t=adj_p95['adj_p_t'],
                        adj_p95_speed_p_bonf18=(
                            float(min(1.0, adj_p95['adj_p_t'] * 18.0))
                            if np.isfinite(adj_p95['adj_p_t'])
                            else np.nan
                        ),
                        adj_p95_speed_slope=adj_p95['slope_beta'],
                        adj_p95_speed_slope_p_t=adj_p95['slope_p_t'],
                        adj_p95_speed_r2=adj_p95['r_squared'],
                    )
                )
    speed_efficiency_and_adj_df = pd.DataFrame(speed_eff_rows)

    # --- 6. Trial-level FE + CR1 / t(G-1) Models (F4a, F4b, Secondary & Sensitivities) ---
    trial_merge_cols = ['subject', 'task', 'condition', 'capture_trial'] + [
        c
        for c in ('Score', 'accuracy', 'hittcount', 'mean_speed_mm_s', 'peak_speed_p95_mm_s')
        if c in trial_clean.columns
    ]
    trial_for_fe = trial_clean[trial_merge_cols].copy()
    if 'kinematics_status' in trial_clean.columns:
        bad_kin = ~trial_clean['kinematics_status'].isin(('VALID', 'VALID_KINEMATICS'))
        for kc in ('mean_speed_mm_s', 'peak_speed_p95_mm_s'):
            if kc in trial_for_fe.columns:
                trial_for_fe.loc[bad_kin, kc] = np.nan

    fe_model_rows: list[dict[str, Any]] = []
    fe_partial_frames: list[pd.DataFrame] = []

    def _record_fe_run(
        family_label: str,
        model_tag: str,
        scope: str,
        entity_name: str,
        panel_df: pd.DataFrame,
        outcome_col: str,
        pred_col: str,
        spd_col: str | None,
        fam_sz: int,
        keep_partials: bool = False,
    ) -> None:
        for req_c in (outcome_col, pred_col, *([spd_col] if spd_col is not None else [])):
            if req_c not in panel_df.columns:
                panel_df = panel_df.copy()
                panel_df[req_c] = np.nan
        res_fe, diag_fe = fit_fe_cr1_model(
            panel_df,
            outcome=outcome_col,
            predictor_col=pred_col,
            speed_col=spd_col,
            family_size=fam_sz,
            min_subjects=6,
        )
        row_fe = {
            k: v
            for k, v in res_fe.items()
            if k not in ('coefficients', 'covariance', 'design_columns')
        }
        row_fe.update(
            family=family_label,
            model_tag=model_tag,
            system_scope=scope,
            entity=entity_name,
            muscle=entity_name if entity_name in ALL_MUSCLES else None,
        )
        fe_model_rows.append(row_fe)
        if keep_partials and not diag_fe.empty and res_fe['status'] == 'ESTIMATED':
            d_copy = diag_fe[
                [
                    c
                    for c in (
                        'subject',
                        'system',
                        'condition',
                        'capture_trial',
                        outcome_col,
                        pred_col,
                        'emg_W',
                        'emg_partial',
                        'outcome_partial',
                        'fitted',
                        'residual',
                    )
                    if c in diag_fe.columns
                ]
            ].copy()
            d_copy['family'] = family_label
            d_copy['model_tag'] = model_tag
            d_copy['system_scope'] = scope
            d_copy['entity'] = entity_name
            d_copy['outcome_name'] = outcome_col
            d_copy['outcome_value'] = d_copy[outcome_col]
            d_copy['beta_emg'] = res_fe['beta_emg']
            d_copy['p_bonferroni'] = res_fe['p_bonferroni']
            fe_partial_frames.append(d_copy)

    def _muscle_trial_panel(
        chan_source: pd.DataFrame,
        muscle_name: str,
        scope: str = 'All',
    ) -> pd.DataFrame:
        csub = chan_source[chan_source['muscle'] == muscle_name].copy()
        if scope != 'All':
            csub = csub[csub['system'] == scope].copy()
        if csub.empty:
            out_empty = pd.DataFrame(
                columns=['subject', 'system', 'task', 'condition', 'capture_trial', 'log2_rms', 'log2_p95_env']
            )
            return pd.merge(out_empty, trial_for_fe, on=['subject', 'task', 'condition', 'capture_trial'], how='inner')
        rms_a = pd.to_numeric(csub['rms_uv'], errors='coerce').to_numpy(dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            csub['log2_rms'] = np.where(np.isfinite(rms_a) & (rms_a > 0.0), np.log2(rms_a), np.nan)
        if 'p95_env_uv' in csub.columns:
            p95_a = pd.to_numeric(csub['p95_env_uv'], errors='coerce').to_numpy(dtype=float)
            with np.errstate(divide='ignore', invalid='ignore'):
                csub['log2_p95_env'] = np.where(
                    np.isfinite(p95_a) & (p95_a > 0.0), np.log2(p95_a), np.nan
                )
        else:
            csub['log2_p95_env'] = np.nan
        keep_c = ['subject', 'system', 'task', 'condition', 'capture_trial', 'log2_rms', 'log2_p95_env']
        return pd.merge(
            csub[keep_c],
            trial_for_fe,
            on=['subject', 'task', 'condition', 'capture_trial'],
            how='inner',
        )

    # Primary F4a (Score, m=6) and F4b (accuracy, m=6) across All, Vicon, Cortex
    for fam_code, out_col in (('F4a_fe_score', 'Score'), ('F4b_fe_accuracy', 'accuracy')):
        for scope in SYSTEM_SCOPES:
            for muscle in PRIMARY_MUSCLES:
                panel = _muscle_trial_panel(primary_valid_chan, muscle, scope=scope)
                _record_fe_run(
                    fam_code,
                    'primary_mean_speed_adj',
                    scope,
                    muscle,
                    panel,
                    out_col,
                    'log2_rms',
                    'mean_speed_mm_s',
                    FAMILY_SIZES[fam_code],
                    keep_partials=(scope == 'All'),
                )

    # Secondary FE: hittcount (m=6), log2_p95_env (m=6), proximal (m=2), sensitivities
    for muscle in PRIMARY_MUSCLES:
        panel_all = _muscle_trial_panel(primary_valid_chan, muscle, scope='All')
        _record_fe_run(
            'SEC_fe_hittcount', 'secondary_hittcount', 'All', muscle,
            panel_all, 'hittcount', 'log2_rms', 'mean_speed_mm_s', 6
        )
        for out_col in ('Score', 'accuracy'):
            _record_fe_run(
                f'SEC_fe_p95env_{out_col.lower()}', 'secondary_p95_env', 'All', muscle,
                panel_all, out_col, 'log2_p95_env', 'mean_speed_mm_s', 6
            )
            _record_fe_run(
                f'SENS_fe_p95speed_{out_col.lower()}', 'sens_peak_speed_p95', 'All', muscle,
                panel_all, out_col, 'log2_rms', 'peak_speed_p95_mm_s', 6
            )
            # Same estimation sample as the primary mean-speed-adjusted model (DECISIONS D008):
            # keep only trials with finite mean speed, so the comparison isolates the covariate.
            if 'mean_speed_mm_s' in panel_all.columns:
                spd_unadj = pd.to_numeric(panel_all['mean_speed_mm_s'], errors='coerce').to_numpy(dtype=float)
                panel_unadj = panel_all.loc[np.isfinite(spd_unadj)].copy()
            else:
                panel_unadj = panel_all.iloc[0:0].copy()
            _record_fe_run(
                f'SENS_fe_unadj_speed_{out_col.lower()}', 'sens_unadjusted_speed', 'All', muscle,
                panel_unadj, out_col, 'log2_rms', None, 6
            )

    excl_snr_chan = (
        primary_valid_chan.loc[~_bool_array(primary_valid_chan['low_snr_flag'])].copy()
        if 'low_snr_flag' in primary_valid_chan.columns
        else primary_valid_chan.copy()
    )
    for muscle in PRIMARY_MUSCLES:
        panel_nosnr = _muscle_trial_panel(excl_snr_chan, muscle, scope='All')
        for out_col in ('Score', 'accuracy'):
            _record_fe_run(
                f'SENS_fe_excl_low_snr_{out_col.lower()}', 'sens_excl_low_snr', 'All', muscle,
                panel_nosnr, out_col, 'log2_rms', 'mean_speed_mm_s', 6
            )

    for prox_m in SECONDARY_MUSCLES:
        panel_prox = _muscle_trial_panel(primary_valid_chan, prox_m, scope='All')
        for out_col in ('Score', 'accuracy'):
            _record_fe_run(
                f'SEC_fe_proximal_{out_col.lower()}', 'secondary_proximal', 'All', prox_m,
                panel_prox, out_col, 'log2_rms', 'mean_speed_mm_s', 2
            )

    # Trial-level wrist balance FE models (m = 2)
    if not primary_valid_chan.empty:
        wb_sub = primary_valid_chan[primary_valid_chan['muscle'].isin((_ECR, _ECU, _FCR))].copy()
        rms_wb = pd.to_numeric(wb_sub['rms_uv'], errors='coerce').to_numpy(dtype=float)
        wb_sub = wb_sub.loc[np.isfinite(rms_wb) & (rms_wb > 0.0)].copy()
    else:
        wb_sub = pd.DataFrame()

    if not wb_sub.empty:
        piv_wb = wb_sub.pivot_table(
            index=['subject', 'system', 'task', 'condition', 'capture_trial'],
            columns='muscle',
            values='rms_uv',
            aggfunc='first',
        ).reset_index()
        if {_ECR, _ECU, _FCR}.issubset(piv_wb.columns):
            ecr_v = pd.to_numeric(piv_wb[_ECR], errors='coerce').to_numpy(dtype=float)
            ecu_v = pd.to_numeric(piv_wb[_ECU], errors='coerce').to_numpy(dtype=float)
            fcr_v = pd.to_numeric(piv_wb[_FCR], errors='coerce').to_numpy(dtype=float)
            with np.errstate(divide='ignore', invalid='ignore'):
                piv_wb['ext_flex_balance'] = np.where(
                    np.isfinite(ecr_v) & np.isfinite(ecu_v) & np.isfinite(fcr_v)
                    & (ecr_v > 0) & (ecu_v > 0) & (fcr_v > 0),
                    0.5 * (np.log2(ecr_v) + np.log2(ecu_v)) - np.log2(fcr_v),
                    np.nan,
                )
        else:
            piv_wb['ext_flex_balance'] = np.nan
        if {_ECR, _ECU}.issubset(piv_wb.columns):
            ecr_v = pd.to_numeric(piv_wb[_ECR], errors='coerce').to_numpy(dtype=float)
            ecu_v = pd.to_numeric(piv_wb[_ECU], errors='coerce').to_numpy(dtype=float)
            with np.errstate(divide='ignore', invalid='ignore'):
                piv_wb['rad_uln_balance'] = np.where(
                    np.isfinite(ecr_v) & np.isfinite(ecu_v) & (ecr_v > 0) & (ecu_v > 0),
                    np.log2(ecr_v) - np.log2(ecu_v),
                    np.nan,
                )
        else:
            piv_wb['rad_uln_balance'] = np.nan
        wb_panel = pd.merge(
            piv_wb[['subject', 'system', 'task', 'condition', 'capture_trial', 'ext_flex_balance', 'rad_uln_balance']],
            trial_for_fe,
            on=['subject', 'task', 'condition', 'capture_trial'],
            how='inner',
        )
    else:
        wb_panel = pd.merge(
            pd.DataFrame(columns=['subject', 'system', 'task', 'condition', 'capture_trial', 'ext_flex_balance', 'rad_uln_balance']),
            trial_for_fe,
            on=['subject', 'task', 'condition', 'capture_trial'],
            how='inner',
        )

    for bal_col in ('ext_flex_balance', 'rad_uln_balance'):
        for out_col in ('Score', 'accuracy'):
            _record_fe_run(
                f'SEC_fe_balance_{out_col.lower()}', 'secondary_wrist_balance', 'All', bal_col,
                wb_panel, out_col, bal_col, 'mean_speed_mm_s', 2
            )

    fe_models_df = pd.DataFrame(fe_model_rows)
    fe_partials_df = (
        pd.concat(fe_partial_frames, ignore_index=True)
        if fe_partial_frames
        else pd.DataFrame()
    )

    # --- 7. Secondary Biomechanics Appendix & Vicon Phase-Split ---
    sec_frames: list[pd.DataFrame] = []

    prox_rms_cells = {
        m: _aggregate_subject_condition_cells(
            primary_valid_chan[primary_valid_chan['muscle'] == m], 'rms_uv', require_positive=True
        )
        for m in SECONDARY_MUSCLES
    }
    prox_rms_df, prox_rms_pairs = _run_entity_contrast_grid(
        prox_rms_cells, SECONDARY_MUSCLES, 'SEC_proximal_rms', 'log2_rms_ratio', 6, 'log2_ratio'
    )
    sec_frames.append(prox_rms_df)

    prox_p95_cells = {
        m: _aggregate_subject_condition_cells(
            primary_valid_chan[primary_valid_chan['muscle'] == m], 'p95_env_uv', require_positive=True
        )
        for m in SECONDARY_MUSCLES
    }
    prox_p95_df, _ = _run_entity_contrast_grid(
        prox_p95_cells, SECONDARY_MUSCLES, 'SEC_proximal_p95env', 'log2_p95env_ratio', 6, 'log2_ratio'
    )
    sec_frames.append(prox_p95_df)

    dp_shift_cells = {
        f'Distal6_vs_{m}': _compute_distal_proximal_shift_cells(primary_valid_chan, m)
        for m in SECONDARY_MUSCLES
    }
    dp_shift_df, _ = _run_entity_contrast_grid(
        dp_shift_cells,
        tuple(dp_shift_cells.keys()),
        'SEC_distal_proximal_shift',
        'log2_distal_minus_proximal',
        6,
        'diff',
    )
    sec_frames.append(dp_shift_df)

    for sec_col, sec_fam, sec_metric in (
        ('burst_tonic_ratio', 'SEC_burst_tonic_ratio', 'log2_btr_ratio'),
        ('p90_env_uv', 'SEC_distal_p90env', 'log2_p90env_ratio'),
        ('iemg_uv_s', 'SEC_distal_iemg', 'log2_iemg_ratio'),
    ):
        if sec_col in primary_valid_chan.columns:
            sc_cells = {
                m: _aggregate_subject_condition_cells(
                    primary_valid_chan[primary_valid_chan['muscle'] == m],
                    sec_col,
                    require_positive=True,
                )
                for m in PRIMARY_MUSCLES
            }
            sc_df, _ = _run_entity_contrast_grid(
                sc_cells, PRIMARY_MUSCLES, sec_fam, sec_metric, 18, 'log2_ratio'
            )
            sec_frames.append(sc_df)

    extra_ls_cols = tuple(
        c for c in ('low_speed_fraction_25', 'low_speed_fraction_100', 'low_speed_fraction_150')
        if c in kin_valid_df.columns
    )
    if extra_ls_cols:
        ls_cells = {
            c: _aggregate_subject_condition_cells(kin_valid_df, c, require_positive=False)
            for c in extra_ls_cols
        }
        ls_df, _ = _run_entity_contrast_grid(
            ls_cells, extra_ls_cols, 'SEC_kinematics_thresholds', 'low_speed_fraction_diff', 9, 'diff'
        )
        sec_frames.append(ls_df)

    vicon_phase_pairs_list: list[pd.DataFrame] = []
    if phase_df is not None and not phase_df.empty:
        p_sub = phase_df.copy()
        if 'task' not in p_sub.columns:
            p_sub['task'] = 'LargeFlick'
        p_keys = tuple(
            c for c in ('subject', 'task', 'condition', 'capture_trial', 'muscle') if c in p_sub.columns
        )
        p_sub = validate_unique_trial_keys(p_sub, key_cols=p_keys)
        if 'system' not in p_sub.columns:
            subj_sys = dict(zip(trial_clean['subject'].astype(str), trial_clean['system'].astype(str)))
            p_sub['system'] = [subj_sys.get(str(s), 'Vicon') for s in p_sub['subject'].tolist()]
        p_sub = p_sub[p_sub['system'] == 'Vicon'].copy()
        if 'status' in p_sub.columns:
            p_sub = p_sub[p_sub['status'].isin(('VALID', 'VALID_PHASE'))].copy()

        if not p_sub.empty and 'log2_flick_to_settle' not in p_sub.columns and {
            'flick_rms_uv',
            'settle_rms_uv',
        }.issubset(p_sub.columns):
            fl_v = pd.to_numeric(p_sub['flick_rms_uv'], errors='coerce').to_numpy(dtype=float)
            st_v = pd.to_numeric(p_sub['settle_rms_uv'], errors='coerce').to_numpy(dtype=float)
            with np.errstate(divide='ignore', invalid='ignore'):
                p_sub['log2_flick_to_settle'] = np.where(
                    np.isfinite(fl_v) & np.isfinite(st_v) & (fl_v > 0.0) & (st_v > 0.0),
                    np.log2(fl_v / st_v),
                    np.nan,
                )

        for ph_col, ph_metric, ph_trans in (
            ('flick_rms_uv', 'log2_flick_rms_ratio', 'log2_ratio'),
            ('settle_rms_uv', 'log2_settle_rms_ratio', 'log2_ratio'),
            ('log2_flick_to_settle', 'diff_log2_flick_to_settle', 'diff'),
        ):
            if ph_col in p_sub.columns:
                ph_cells = {
                    m: _aggregate_subject_condition_cells(
                        p_sub[p_sub['muscle'] == m],
                        ph_col,
                        require_positive=(ph_trans == 'log2_ratio'),
                    )
                    for m in PRIMARY_MUSCLES
                }
                ph_df, ph_pairs = _run_entity_contrast_grid(
                    ph_cells, PRIMARY_MUSCLES, 'SEC_vicon_phase_split', ph_metric, 18, ph_trans
                )
                ph_df = ph_df[ph_df['system_scope'] == 'Vicon'].copy()
                sec_frames.append(ph_df)
                if not ph_pairs.empty:
                    vicon_phase_pairs_list.append(ph_pairs)

    non_empty_sec = [f for f in sec_frames if not f.empty]
    secondary_appendix_df = (
        pd.concat(non_empty_sec, ignore_index=True) if non_empty_sec else pd.DataFrame()
    )
    vicon_phase_pairs_df = (
        pd.concat(vicon_phase_pairs_list, ignore_index=True)
        if vicon_phase_pairs_list
        else pd.DataFrame()
    )

    # --- 8. Consolidated Subject-Level Paired Differences ---
    pair_frames = [
        f
        for f in (f1_pairs, f2_pairs, f3_pairs, k1_pairs, perf_pairs, prox_rms_pairs)
        if not f.empty
    ]
    subject_paired_diffs_df = (
        pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
    )

    # --- 9. Subject-Level Joint Concordance (DESCRIPTIVE_NON_CAUSAL) ---
    concordance_rows: list[dict[str, Any]] = []
    x_sources: list[tuple[str, str, pd.DataFrame]] = []
    for muscle in PRIMARY_MUSCLES:
        x_sources.append(
            (
                muscle,
                'd_log2_rms',
                f1_pairs[f1_pairs['entity'] == muscle] if not f1_pairs.empty else pd.DataFrame(),
            )
        )
    x_sources.append(
        (
            'mean_speed_mm_s',
            'd_mean_speed_mm_s',
            k1_pairs[k1_pairs['entity'] == 'mean_speed_mm_s'] if not k1_pairs.empty else pd.DataFrame(),
        )
    )

    for cond_b, cond_c in CONTRASTS:
        c_tag = f'{cond_b}-{cond_c}'
        for x_ent, x_met, x_df in x_sources:
            x_c = x_df[x_df['contrast'] == c_tag] if not x_df.empty else pd.DataFrame()
            for y_out in ('accuracy', 'Score', 'hittcount'):
                y_c = (
                    perf_pairs[(perf_pairs['entity'] == y_out) & (perf_pairs['contrast'] == c_tag)]
                    if not perf_pairs.empty
                    else pd.DataFrame()
                )
                if not x_c.empty and not y_c.empty:
                    xy = pd.merge(
                        x_c[['subject', 'system', 'diff']].rename(columns={'diff': 'dx'}),
                        y_c[['subject', 'diff']].rename(columns={'diff': 'dy'}),
                        on='subject',
                        how='inner',
                    )
                else:
                    xy = pd.DataFrame(columns=['subject', 'system', 'dx', 'dy'])

                for scope in SYSTEM_SCOPES:
                    xy_sc = xy if (scope == 'All' or xy.empty) else xy[xy['system'] == scope]
                    dx = xy_sc['dx'].to_numpy(dtype=float) if not xy_sc.empty else np.array([], dtype=float)
                    dy = xy_sc['dy'].to_numpy(dtype=float) if not xy_sc.empty else np.array([], dtype=float)
                    fin = np.isfinite(dx) & np.isfinite(dy)
                    dx, dy = dx[fin], dy[fin]
                    n_p = int(len(dx))
                    pr, pp, sr, sp = _safe_pearson_spearman(dx, dy)
                    concordance_rows.append(
                        dict(
                            system_scope=scope,
                            contrast=c_tag,
                            x_entity=x_ent,
                            x_metric=x_met,
                            y_outcome=y_out,
                            n_pairs=n_p,
                            q_xneg_ypos=int(np.sum((dx < 0.0) & (dy > 0.0))),
                            q_xpos_ypos=int(np.sum((dx > 0.0) & (dy > 0.0))),
                            q_xneg_yneg=int(np.sum((dx < 0.0) & (dy < 0.0))),
                            q_xpos_yneg=int(np.sum((dx > 0.0) & (dy < 0.0))),
                            n_tie_zero=int(np.sum((dx == 0.0) | (dy == 0.0))),
                            pearson_r=pr,
                            pearson_p=pp,
                            spearman_rho=sr,
                            spearman_p=sp,
                            claim_boundary='DESCRIPTIVE_NON_CAUSAL',
                        )
                    )
    joint_concordance_df = pd.DataFrame(concordance_rows)

    # --- 10. Repeatability SD (Within-Condition Across-Repeat Sample SD, ddof=1) ---
    rep_rows: list[dict[str, Any]] = []

    def _append_rep_cells(domain: str, entity: str, metric_col: str, src_df: pd.DataFrame) -> None:
        cells = _aggregate_subject_condition_cells(src_df, metric_col, require_positive=False)
        for _, r in cells.iterrows():
            n_tr = int(r['n_trials'])
            sd_v = float(r['cell_sd']) if n_tr >= 2 and np.isfinite(r['cell_sd']) else np.nan
            mean_v = float(r['cell_mean'])
            rep_rows.append(
                dict(
                    domain=domain,
                    entity=entity,
                    metric=metric_col,
                    subject=str(r['subject']),
                    system=str(r['system']),
                    condition=str(r['condition']),
                    n_valid_trials=n_tr,
                    complete_3_trials=bool(n_tr >= 3),
                    cell_mean=mean_v,
                    within_condition_sd=sd_v,
                    within_condition_cv_pct=(
                        float(100.0 * sd_v / abs(mean_v))
                        if (np.isfinite(sd_v) and abs(mean_v) > 1e-12)
                        else np.nan
                    ),
                )
            )

    for ep in _PERFORMANCE_ENDPOINTS:
        if ep in trial_clean.columns:
            _append_rep_cells('Performance', ep, ep, trial_clean)
    for km in _KINEMATICS_PRIMARY_METRICS:
        if km in kin_valid_df.columns:
            _append_rep_cells('Kinematics', km, km, kin_valid_df)
    for muscle in PRIMARY_MUSCLES:
        msub = primary_valid_chan[primary_valid_chan['muscle'] == muscle]
        for em in ('rms_uv', 'p95_env_uv'):
            if em in msub.columns:
                _append_rep_cells('Distal_EMG', muscle, em, msub)
    repeatability_sd_df = pd.DataFrame(rep_rows)

    # --- 11. Seven Pre-Locked Fixed Sensitivities Consolidated Table ---
    sens_rows: list[dict[str, Any]] = []

    def _add_sens_from_summary(sens_id: str, sens_label: str, sum_df: pd.DataFrame, scope_filter: str = 'All') -> None:
        if sum_df.empty:
            return
        sub_s = sum_df[sum_df['system_scope'] == scope_filter]
        for _, r in sub_s.iterrows():
            sens_rows.append(
                dict(
                    sensitivity_id=sens_id,
                    sensitivity_label=sens_label,
                    family=str(r['family']),
                    entity=str(r['entity']),
                    metric=str(r['metric']),
                    contrast=str(r['contrast']),
                    system_scope=scope_filter,
                    status=str(r['status']),
                    n_pairs=int(r['n_pairs']),
                    family_size=int(r['family_size']),
                    estimate=float(r['mean_diff']) if pd.notna(r['mean_diff']) else np.nan,
                    ci95_low=float(r['ci95_low']) if pd.notna(r['ci95_low']) else np.nan,
                    ci95_high=float(r['ci95_high']) if pd.notna(r['ci95_high']) else np.nan,
                    p_val=float(r['p_perm']) if pd.notna(r['p_perm']) else np.nan,
                    p_bonferroni=float(r['p_bonferroni']) if pd.notna(r['p_bonferroni']) else np.nan,
                    loo_min=float(r['loo_min']) if pd.notna(r['loo_min']) else np.nan,
                    loo_max=float(r['loo_max']) if pd.notna(r['loo_max']) else np.nan,
                    loo_sign_flip=bool(r['loo_sign_flip']),
                )
            )

    def _eval_f1_f2_f3_on_subset(
        sens_id: str,
        sens_label: str,
        chan_subset: pd.DataFrame,
        variant_name: str,
        excl_snr_flag: bool = False,
        min_trials_req: int = 1,
    ) -> None:
        s_f1_cells = {
            m: _aggregate_subject_condition_cells(
                chan_subset[chan_subset['muscle'] == m],
                'rms_uv',
                require_positive=True,
                min_trials=min_trials_req,
            )
            for m in PRIMARY_MUSCLES
        }
        s_f1, _ = _run_entity_contrast_grid(
            s_f1_cells, PRIMARY_MUSCLES, 'F1_distal_rms', 'log2_rms_ratio', 18, 'log2_ratio'
        )
        _add_sens_from_summary(sens_id, sens_label, s_f1, 'All')

        s_f2_cells = {
            m: _aggregate_subject_condition_cells(
                chan_subset[chan_subset['muscle'] == m],
                'p95_env_uv',
                require_positive=True,
                min_trials=min_trials_req,
            )
            for m in PRIMARY_MUSCLES
        }
        s_f2, _ = _run_entity_contrast_grid(
            s_f2_cells, PRIMARY_MUSCLES, 'F2_distal_p95env', 'log2_p95env_ratio', 18, 'log2_ratio'
        )
        _add_sens_from_summary(sens_id, sens_label, s_f2, 'All')

        s_f3, _ = compute_wrist_balance_contrasts(
            chan_subset,
            variant=variant_name,
            exclude_low_snr=excl_snr_flag,
            min_joint_trials=min_trials_req,
        )
        _add_sens_from_summary(sens_id, sens_label, s_f3, 'All')

    # (1) Primary All, Vicon, Cortex + (2) LOO bounds
    for prim_df in (f1_df, f2_df, f3_df):
        _add_sens_from_summary('S0_primary_all', 'Primary All (Notched)', prim_df, 'All')
        _add_sens_from_summary('S1a_system_vicon', 'Sensitivity 1a: Vicon-only', prim_df, 'Vicon')
        _add_sens_from_summary('S1b_system_cortex', 'Sensitivity 1b: Cortex-only', prim_df, 'Cortex')
        for _, r in prim_df[prim_df['system_scope'] == 'All'].iterrows():
            sens_rows.append(
                dict(
                    sensitivity_id='S2_loo_stability',
                    sensitivity_label='Sensitivity 2: Leave-One-Out (LOO) Range',
                    family=str(r['family']),
                    entity=str(r['entity']),
                    metric=str(r['metric']),
                    contrast=str(r['contrast']),
                    system_scope='All',
                    status=str(r['status']),
                    n_pairs=int(r['n_pairs']),
                    family_size=int(r['family_size']),
                    estimate=float(r['mean_diff']) if pd.notna(r['mean_diff']) else np.nan,
                    ci95_low=float(r['loo_min']) if pd.notna(r['loo_min']) else np.nan,
                    ci95_high=float(r['loo_max']) if pd.notna(r['loo_max']) else np.nan,
                    p_val=float(r['p_perm']) if pd.notna(r['p_perm']) else np.nan,
                    p_bonferroni=float(r['p_bonferroni']) if pd.notna(r['p_bonferroni']) else np.nan,
                    loo_min=float(r['loo_min']) if pd.notna(r['loo_min']) else np.nan,
                    loo_max=float(r['loo_max']) if pd.notna(r['loo_max']) else np.nan,
                    loo_sign_flip=bool(r['loo_sign_flip']),
                )
            )

    # (3) Unnotched sensitivity
    _eval_f1_f2_f3_on_subset(
        'S3_sens_unnotched',
        'Sensitivity 3: Bandpass Only (Unnotched)',
        unnotched_valid_chan,
        variant_name='sens_unnotched',
    )

    # (4) Exclude LOW_SNR_FLAG
    _eval_f1_f2_f3_on_subset(
        'S4_excl_low_snr',
        'Sensitivity 4: Exclude LOW_SNR_FLAG',
        excl_snr_chan,
        variant_name='primary_notched',
        excl_snr_flag=True,
    )

    # (5) Complete 3 valid repeats only
    _eval_f1_f2_f3_on_subset(
        'S5_complete_3_repeats_only',
        'Sensitivity 5: Complete 3 Valid Repeats Only',
        primary_valid_chan,
        variant_name='primary_notched',
        min_trials_req=3,
    )

    # (6) Speed-covariate-adjusted intercepts at Delta mean_speed = 0 and Delta peak_speed_p95 = 0.
    # Same joint-trial definition as the §4.2(3) table (DECISIONS D007): Delta-EMG and Delta-speed
    # come from the SAME EMG-valid AND kinematics-valid trials of each subject x condition cell.
    for fam_name, fam_sz in (
        ('F1_distal_rms', 18),
        ('F2_distal_p95env', 18),
        ('F3_wrist_balance', 6),
    ):
        entities_list = PRIMARY_MUSCLES if fam_name != 'F3_wrist_balance' else ('ext_flex_balance', 'rad_uln_balance')
        met_label = (
            'log2_rms_ratio'
            if fam_name == 'F1_distal_rms'
            else ('log2_p95env_ratio' if fam_name == 'F2_distal_p95env' else 'wrist_balance_diff')
        )
        emg_transform = 'diff' if fam_name == 'F3_wrist_balance' else 'log2_ratio'
        for ent in entities_list:
            jcells_s6 = _joint_trial_speed_cells(primary_valid_chan, kin_valid_df, fam_name, ent)
            for cond_b, cond_c in CONTRASTS:
                c_tag = f'{cond_b}-{cond_c}'
                ep = _pair_cells_b_minus_c(jcells_s6, cond_b, cond_c, 'value', transform=emg_transform)
                emap = dict(zip(ep['subject'], ep['diff'])) if not ep.empty else {}

                for s_id, s_lbl, spd_cell_col in (
                    ('S6a_adj_zero_dmean_speed', 'Sensitivity 6a: OLS Adjusted at Delta mean_speed = 0', 'mean_speed'),
                    ('S6b_adj_zero_dp95_speed', 'Sensitivity 6b: OLS Adjusted at Delta peak_speed_p95 = 0', 'mean_p95_speed'),
                ):
                    sp = _pair_cells_b_minus_c(jcells_s6, cond_b, cond_c, spd_cell_col, transform='diff')
                    smap = dict(zip(sp['subject'], sp['diff'])) if not sp.empty else {}
                    common_s = sorted(set(emap) & set(smap))
                    adj_res = compute_speed_adjusted_contrast(
                        [emap[s] for s in common_s],
                        [smap[s] for s in common_s],
                    )
                    p_t = adj_res['adj_p_t']
                    sens_rows.append(
                        dict(
                            sensitivity_id=s_id,
                            sensitivity_label=s_lbl,
                            family=fam_name,
                            entity=ent,
                            metric=met_label,
                            contrast=c_tag,
                            system_scope='All',
                            status=adj_res['status'],
                            n_pairs=int(adj_res['n_pairs']),
                            family_size=fam_sz,
                            estimate=adj_res['adj_intercept_at_zero_dspeed'],
                            ci95_low=adj_res['adj_ci95_low'],
                            ci95_high=adj_res['adj_ci95_high'],
                            p_val=p_t,
                            p_bonferroni=(
                                float(min(1.0, p_t * fam_sz)) if np.isfinite(p_t) else np.nan
                            ),
                            loo_min=np.nan,
                            loo_max=np.nan,
                            loo_sign_flip=False,
                        )
                    )

    # (7) Cortex order / short washout / unselected retake / trigger audit subset
    cortex_order_audit_df = pd.DataFrame()
    if cortex_order_df is not None and not cortex_order_df.empty:
        cortex_order_audit_df = cortex_order_df.copy()
        filtered_order_chan = _filter_cortex_order_exclusions(
            primary_valid_chan, cortex_order_df, exclude_retake_subjects=False
        )
        _eval_f1_f2_f3_on_subset(
            'S7_excl_cortex_order_washout_retake',
            'Sensitivity 7: Exclude Cortex Short-Washout (<60s Switch) & Trigger-Flagged Trials',
            filtered_order_chan,
            variant_name='primary_notched',
        )
        filtered_retake_chan = _filter_cortex_order_exclusions(
            primary_valid_chan, cortex_order_df, exclude_retake_subjects=True
        )
        _eval_f1_f2_f3_on_subset(
            'S7b_excl_cortex_retake_subjects_and_washout',
            'Sensitivity 7b: Also Exclude Cortex Subjects With Unselected Retake Files',
            filtered_retake_chan,
            variant_name='primary_notched',
        )

    sensitivities_summary_df = pd.DataFrame(sens_rows)

    return dict(
        f1_df=f1_df,
        f2_df=f2_df,
        f3_df=f3_df,
        k1_df=k1_df,
        perf_contrasts_df=perf_contrasts_df,
        speed_efficiency_and_adj_df=speed_efficiency_and_adj_df,
        fe_models_df=fe_models_df,
        fe_partials_df=fe_partials_df,
        secondary_appendix_df=secondary_appendix_df,
        subject_paired_diffs_df=subject_paired_diffs_df,
        joint_concordance_df=joint_concordance_df,
        repeatability_sd_df=repeatability_sd_df,
        sensitivities_summary_df=sensitivities_summary_df,
        snr_audit_df=snr_audit_df,
        coverage_df=coverage_df,
        vicon_phase_pairs_df=vicon_phase_pairs_df,
        cortex_order_audit_df=cortex_order_audit_df,
    )
