"""Independent verification oracles and post-seal archive validator for GridShot 150 s JASA.

Implements SPEC.md §§7–8:
- Independent oracle functions that NEVER import or call helpers from
  `gridshot_jasa_signal.py`, `gridshot_jasa_kinematics.py`, or `gridshot_jasa_stats.py`:
    1. `oracle_welch_psd_mdf_mnf`: per-segment `scipy.signal.periodogram` + manual cumulative
       trapezoidal integration and linear-interpolated MDF / power-weighted MNF.
    2. `oracle_ols_and_theilsen`: manual closed-form `cov(t, y) / var(t)` OLS + `theilslopes`.
    3. `oracle_paired_sign_flip_and_ci`: brute-force `itertools.product([-1, 1], repeat=n)`
       exact two-sided sign-flip permutation `p` + `scipy.stats.ttest_1samp` 95% CI + Bonferroni.
    4. `oracle_mouse_speed_ba`: `scipy.signal.butter(..., output='ba')` + `scipy.signal.filtfilt`
       on horizontal XY centroid + finite-difference norm × fs.
- Post-seal archive validator CLI (`--data-root`, `--report`, `--report-seal`, `--output`):
  verifies `FINAL_HASHES.json` against `--report-seal`, independently recomputes F1/F2 and
  speed contrast tables (`rtol=1e-9, atol=1e-9`), re-verifies representative raw Vicon C3D and
  Cortex HPF+CSV channels and kinematics directly from immutable raw sources using BA/periodogram/
  manual-OLS oracles (`rtol=1e-7, atol=1e-7`), verifies all 5 PNG + 5 SVG figures and REPORT
  links, writes `validation_checks.json` and `run.json`, and seals via `reproduction_io.seal`.

No participant IDs or source filenames are ever printed to stdout.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import itertools
import json
import math
from pathlib import Path
import re
import sys
import traceback
from typing import Any, Iterable

import ezc3d
import numpy as np
import pandas as pd
from scipy import signal, stats

from hpf_export import decode_hpf
from reproduction_io import (
    load,
    new_archive,
    no_links,
    provenance,
    seal,
    sha,
    snapshot,
    source,
    verify_archive,
)

# Pre-specified SPEC constants declared independently of production modules.
ORACLE_PRIMARY_MUSCLES: tuple[str, ...] = (
    'Extensor Carpi Radialis',
    'Extensor Carpi Ulnaris',
    'Flexor Carpi Radialis',
    '1st Dorsal Interosseous',
    'Abductor Digiti Quinti',
    'Extensor Indicis',
)
ORACLE_CONTRASTS: tuple[tuple[str, str], ...] = (
    ('B', 'I'),
    ('B', 'DA'),
    ('B', 'HS'),
)
ORACLE_FAMILY_SIZE: int = 18
ORACLE_BANDPASS_HZ: list[float] = [20.0 / 0.802, 450.0 / 0.802]
ORACLE_NOTCH: dict[str, list[list[float]]] = {
    'Vicon': [
        [49.0, 51.0],
        [99.5, 100.5],
        [149.5, 150.5],
        [199.5, 200.5],
        [249.5, 250.5],
        [299.5, 300.5],
        [349.5, 350.5],
        [295.0, 297.0],
        [369.0, 371.0],
        [73.0, 75.0],
        [399.0, 401.0],
    ],
    'Cortex': [
        [59.0, 61.0],
        [295.5, 296.5],
        [369.5, 370.5],
        [179.0, 181.0],
        [299.0, 301.0],
        [419.0, 421.0],
    ],
}
ORACLE_FIGURE_STEMS: tuple[str, ...] = (
    'fig01_f1_f2_forest',
    'fig02_jasa_quadrants',
    'fig03_trajectories_150s',
    'fig04_mouse_speed_150s',
    'fig05_system_sensitivity',
)
ORACLE_UNIT_TO_MM: dict[str, float] = {'mm': 1.0, 'cm': 10.0, 'm': 1000.0}


# ---------------------------------------------------------------------------
# 1. Independent Oracle Functions
# ---------------------------------------------------------------------------

def oracle_welch_psd_mdf_mnf(
    z: np.ndarray | Iterable[float],
    bad_mask: np.ndarray | Iterable[bool],
    fs: float,
    epoch_lo: int,
    epoch_hi: int,
    welch_sec: float = 1.0,
    welch_step_sec: float = 0.5,
    psd_band_hz: tuple[float, float] = (20.0, 450.0),
) -> dict[str, Any]:
    """Independent epoch RMS and clean-segment periodogram Welch MDF / MNF oracle.

    Extracts 100%-clean `welch_sec` segments stepping by `welch_step_sec` inside
    `[epoch_lo, epoch_hi)`, calls `scipy.signal.periodogram(..., window='hann',
    detrend='constant', scaling='density', return_onesided=True)` on each clean
    segment, averages PSDs equally, then computes cumulative trapezoidal area and
    linearly interpolated MDF and MNF over `psd_band_hz` manually.
    """
    arr = np.asarray(z, dtype=np.float64)
    bad = np.asarray(bad_mask, dtype=bool)
    if arr.ndim != 1 or bad.ndim != 1 or arr.size != bad.size:
        raise ValueError('ORACLE_SIGNAL_MASK_SHAPE_MISMATCH')
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError('ORACLE_INVALID_FS')

    lo = max(0, int(epoch_lo))
    hi = min(arr.size, int(epoch_hi))
    if hi <= lo:
        return dict(
            valid_sample_frac=0.0,
            rms=None,
            n_clean_welch=0,
            n_total_welch=0,
            mdf_hz=None,
            mnf_hz=None,
            valid_rms=False,
            valid_spectral=False,
            valid_epoch=False,
        )

    ep_z = arr[lo:hi]
    ep_bad = bad[lo:hi]
    valid_sample_frac = float(np.mean(~ep_bad))

    rms: float | None = None
    valid_rms = False
    if valid_sample_frac >= 0.50:
        clean_samples = ep_z[~ep_bad]
        if clean_samples.size > 0 and np.isfinite(clean_samples).all():
            rms = float(math.sqrt(float(np.mean(clean_samples ** 2))))
            valid_rms = True

    n_seg = int(round(welch_sec * fs))
    step = int(round(welch_step_sec * fs))
    if n_seg < 2 or step < 1:
        raise ValueError('ORACLE_INVALID_WELCH_PARAMS')

    starts = list(range(lo, hi - n_seg + 1, step)) if (hi - lo) >= n_seg else []
    n_total_welch = len(starts)
    clean_starts = [
        s
        for s in starts
        if (not np.any(bad[s : s + n_seg])) and np.isfinite(arr[s : s + n_seg]).all()
    ]
    n_clean_welch = len(clean_starts)

    mdf_hz: float | None = None
    mnf_hz: float | None = None
    valid_spectral = False
    min_clean = int(math.ceil(0.50 * n_total_welch)) if n_total_welch > 0 else 1
    if n_total_welch > 0 and n_clean_welch >= min_clean:
        freqs_ref: np.ndarray | None = None
        psd_sum: np.ndarray | None = None
        for s in clean_starts:
            f_seg, p_seg = signal.periodogram(
                arr[s : s + n_seg],
                fs=fs,
                window='hann',
                detrend='constant',
                return_onesided=True,
                scaling='density',
            )
            if freqs_ref is None:
                freqs_ref = f_seg
                psd_sum = np.array(p_seg, dtype=np.float64)
            else:
                psd_sum += p_seg

        assert freqs_ref is not None and psd_sum is not None
        psd_mean = psd_sum / float(n_clean_welch)
        in_band = (freqs_ref >= psd_band_hz[0]) & (freqs_ref <= psd_band_hz[1])
        f_band = freqs_ref[in_band]
        p_band = psd_mean[in_band]

        if f_band.size >= 2 and np.isfinite(p_band).all():
            p_total = float(np.sum(p_band))
            if p_total > 0.0 and np.isfinite(p_total):
                mnf_val = float(np.sum(f_band * p_band) / p_total)

                # Manual cumulative trapezoidal area (no scipy.integrate dependency)
                cum = np.zeros(f_band.size, dtype=np.float64)
                for idx in range(1, f_band.size):
                    df = float(f_band[idx] - f_band[idx - 1])
                    cum[idx] = cum[idx - 1] + 0.5 * float(p_band[idx - 1] + p_band[idx]) * df

                total_area = float(cum[-1])
                if total_area > 0.0 and np.isfinite(total_area):
                    half_area = 0.5 * total_area
                    mdf_val: float | None = None
                    for idx in range(f_band.size):
                        if cum[idx] >= half_area:
                            if idx == 0 or cum[idx] == half_area:
                                mdf_val = float(f_band[idx])
                            else:
                                c0 = float(cum[idx - 1])
                                c1 = float(cum[idx])
                                f0 = float(f_band[idx - 1])
                                f1 = float(f_band[idx])
                                frac = (half_area - c0) / (c1 - c0)
                                mdf_val = float(f0 + frac * (f1 - f0))
                            break
                    if mdf_val is not None:
                        mdf_hz = mdf_val
                        mnf_hz = mnf_val
                        valid_spectral = True

    return dict(
        valid_sample_frac=valid_sample_frac,
        rms=rms,
        n_clean_welch=n_clean_welch,
        n_total_welch=n_total_welch,
        mdf_hz=mdf_hz,
        mnf_hz=mnf_hz,
        valid_rms=valid_rms,
        valid_spectral=valid_spectral,
        valid_epoch=bool(valid_rms and valid_spectral),
    )


def oracle_ols_and_theilsen(
    t: np.ndarray | Iterable[float],
    y: np.ndarray | Iterable[float],
) -> dict[str, float]:
    """Independent closed-form OLS (`cov(t, y) / var(t)`) and Theil-Sen slope oracle."""
    t_list = [float(v) for v in t]
    y_list = [float(v) for v in y]
    n = len(t_list)
    if n != len(y_list) or n < 2:
        raise ValueError('ORACLE_INVALID_REGRESSION_INPUT')

    t_bar = sum(t_list) / n
    y_bar = sum(y_list) / n
    cov_num = sum((ti - t_bar) * (yi - y_bar) for ti, yi in zip(t_list, y_list))
    var_num = sum((ti - t_bar) ** 2 for ti in t_list)
    if var_num <= 0.0 or not math.isfinite(var_num):
        raise ValueError('ORACLE_ZERO_TIME_VARIANCE')

    cov_ty = cov_num / (n - 1)
    var_t = var_num / (n - 1)
    ols_slope = float(cov_ty / var_t)
    ols_intercept = float(y_bar - ols_slope * t_bar)

    ts = stats.theilslopes(np.asarray(y_list, dtype=np.float64), np.asarray(t_list, dtype=np.float64))
    return dict(
        ols_slope=ols_slope,
        ols_intercept=ols_intercept,
        theilsen_slope=float(ts.slope),
        theilsen_intercept=float(ts.intercept),
    )


def oracle_paired_sign_flip_and_ci(
    b: np.ndarray | Iterable[float],
    c: np.ndarray | Iterable[float],
    family_size: int | None = 18,
) -> dict[str, Any]:
    """Independent brute-force 2^n sign-flip permutation, t-CI, and Bonferroni oracle."""
    b_arr = np.asarray(list(b), dtype=np.float64)
    c_arr = np.asarray(list(c), dtype=np.float64)
    if b_arr.ndim != 1 or c_arr.ndim != 1 or b_arr.size != c_arr.size:
        raise ValueError('ORACLE_MISMATCHED_PAIR_LENGTH')

    finite = np.isfinite(b_arr) & np.isfinite(c_arr)
    d = b_arr[finite] - c_arr[finite]
    n = int(d.size)

    mean_diff = float(np.mean(d)) if n >= 1 else None
    sd_diff = float(np.std(d, ddof=1)) if n >= 2 else None
    median_diff = float(np.median(d)) if n >= 1 else None

    if n < 3:
        return dict(
            status='NOT_ESTIMABLE_N_LT_3',
            n=n,
            family_size=family_size,
            mean_diff=mean_diff,
            sd_diff=sd_diff,
            median_diff=median_diff,
            ci_low=None,
            ci_high=None,
            paired_dz=None,
            p=None,
            p_bonferroni=None,
        )

    assert mean_diff is not None and sd_diff is not None
    if sd_diff == 0.0:
        ci_low = mean_diff
        ci_high = mean_diff
        paired_dz = None
    else:
        ci = stats.ttest_1samp(d, 0.0).confidence_interval(confidence_level=0.95)
        ci_low = float(ci.low)
        ci_high = float(ci.high)
        paired_dz = float(mean_diff / sd_diff)

    if n > 16:
        raise ValueError('ORACLE_BRUTE_FORCE_LIMIT_EXCEEDED')

    d_list = [float(v) for v in d]
    obs = abs(mean_diff)
    extreme = 0
    total = 0
    for signs in itertools.product((-1, 1), repeat=n):
        total += 1
        perm_mean = sum(s * v for s, v in zip(signs, d_list)) / n
        if abs(perm_mean) >= obs - 1e-12:
            extreme += 1
    p = float(extreme / total)
    p_bonferroni = float(min(1.0, p * family_size)) if family_size is not None else None

    return dict(
        status='ESTIMATED',
        n=n,
        family_size=family_size,
        mean_diff=mean_diff,
        sd_diff=sd_diff,
        median_diff=median_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        paired_dz=paired_dz,
        p=p,
        p_bonferroni=p_bonferroni,
    )


def oracle_mouse_speed_ba(
    points_mm: np.ndarray,
    fs: float,
    cutoff_hz: float = 10.0 / 0.802,
) -> dict[str, Any]:
    """Independent BA-form Butterworth + filtfilt horizontal centroid mouse speed oracle."""
    pts = np.asarray(points_mm, dtype=np.float64)
    if not np.isfinite(fs) or fs <= 0.0 or not np.isfinite(cutoff_hz) or cutoff_hz >= fs / 2.0:
        raise ValueError('ORACLE_INVALID_KINEMATICS_FILTER')

    if pts.ndim == 3 and pts.shape[2] >= 2:
        centroid_xy = np.mean(pts[:, :, :2], axis=1)
    elif pts.ndim == 2 and pts.shape[1] >= 2:
        centroid_xy = pts[:, :2].copy()
    else:
        raise ValueError('ORACLE_INVALID_POINTS_SHAPE')

    if centroid_xy.shape[0] <= 9 or not np.isfinite(centroid_xy).all():
        raise ValueError('ORACLE_INVALID_CENTROID_SERIES')

    b, a = signal.butter(2, cutoff_hz, btype='lowpass', fs=fs, output='ba')
    filtered_xy = signal.filtfilt(b, a, centroid_xy, axis=0, padtype='odd', padlen=9)
    diffs = np.diff(filtered_xy, axis=0)
    speed = np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2) * fs
    return dict(
        speed=speed,
        centroid_xy_mm=filtered_xy,
        mean_speed_mm_s=float(np.mean(speed)),
        total_path_mm=float(np.sum(speed) / fs),
    )


# ---------------------------------------------------------------------------
# 2. Internal Independent Helpers for Post-Seal Archive Validation
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, obj: Any) -> None:
    Path(path).write_text(
        json.dumps(_sanitize_json(obj), ensure_ascii=True, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )


def _is_null(v: Any) -> bool:
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except Exception:
        return False


def _close_or_both_null(a: Any, b: Any, rtol: float = 1e-9, atol: float = 1e-9) -> tuple[bool, float | None]:
    a_null = _is_null(a)
    b_null = _is_null(b)
    if a_null and b_null:
        return True, 0.0
    if a_null != b_null:
        return False, None
    fa = float(a)
    fb = float(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return False, None
    diff = abs(fa - fb)
    ok = bool(math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol))
    return ok, diff


def _oracle_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for idx, val in enumerate(mask):
        if val and not in_run:
            start = idx
            in_run = True
        elif not val and in_run:
            runs.append((start, idx))
            in_run = False
    if in_run:
        runs.append((start, len(mask)))
    return runs


def _oracle_build_masks(
    x: np.ndarray,
    fs: float,
    blank_ts_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    finite = np.isfinite(arr)
    raw_bad = ~finite
    if blank_ts_mask is not None:
        raw_bad |= np.asarray(blank_ts_mask, dtype=bool)

    for s, e in _oracle_true_runs(finite & (arr == 0.0)):
        if (e - s) >= 10:
            raw_bad[s:e] = True

    const_min = max(2, int(math.ceil(0.01 * fs - 1e-12)))
    if n >= const_min:
        same_next = finite[:-1] & finite[1:] & (arr[:-1] == arr[1:])
        for s, e in _oracle_true_runs(same_next):
            if ((e - s) + 1) >= const_min:
                raw_bad[s : e + 1] = True

    guard_n = int(round(0.05 * fs))
    guarded = raw_bad.copy()
    if guard_n > 0:
        for s, e in _oracle_true_runs(raw_bad):
            guarded[max(0, s - guard_n) : min(n, e + guard_n)] = True
    return raw_bad, guarded


def _oracle_segmented_filter_ba(
    x: np.ndarray,
    raw_bad: np.ndarray,
    fs: float,
    system: str,
    apply_notch: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent BA-form segmented zero-phase bandpass + notch filter."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    bp_b, bp_a = signal.butter(2, ORACLE_BANDPASS_HZ, btype='bandpass', fs=fs, output='ba')
    notch_ba = (
        [signal.butter(2, band, btype='bandstop', fs=fs, output='ba') for band in ORACLE_NOTCH[system]]
        if apply_notch
        else []
    )
    out = np.zeros(n, dtype=np.float64)
    short_mask = np.zeros(n, dtype=bool)
    for s, e in _oracle_true_runs(~raw_bad):
        if (e - s) < 31:
            short_mask[s:e] = True
            continue
        seg = signal.filtfilt(bp_b, bp_a, arr[s:e], padtype='odd', padlen=15)
        for nb, na in notch_ba:
            seg = signal.filtfilt(nb, na, seg, padtype='odd', padlen=15)
        out[s:e] = seg
    return out, short_mask


def _oracle_full_channel_ba(
    x: np.ndarray,
    fs: float,
    system: str,
    blank_ts_mask: np.ndarray | None = None,
    apply_notch: bool = True,
    epoch_sec: float = 10.0,
    total_sec: float = 150.0,
) -> dict[str, Any]:
    raw_bad, guarded = _oracle_build_masks(x, fs, blank_ts_mask=blank_ts_mask)
    z_fin, short_mask = _oracle_segmented_filter_ba(x, raw_bad, fs, system=system, apply_notch=apply_notch)
    eff_bad = guarded | short_mask

    n_epochs = int(round(total_sec / epoch_sec))
    valid_epochs: list[dict[str, Any]] = []
    for k in range(n_epochs):
        w_lo = int(round(k * epoch_sec * fs))
        w_hi = min(len(z_fin), int(round((k + 1) * epoch_sec * fs)))
        ep = oracle_welch_psd_mdf_mnf(z_fin, eff_bad, fs=fs, epoch_lo=w_lo, epoch_hi=w_hi)
        ep['t_start_s'] = float(k * epoch_sec)
        ep['t_stop_s'] = float((k + 1) * epoch_sec)
        ep['t_mid_min'] = float(((k + 0.5) * epoch_sec) / 60.0)
        if ep['valid_epoch']:
            valid_epochs.append(ep)

    start_eps = [ep for ep in valid_epochs if ep['t_stop_s'] <= 30.0 + 1e-6]
    end_eps = [ep for ep in valid_epochs if ep['t_start_s'] >= total_sec - 30.0 - 1e-6]
    scale = 10.0 / float(epoch_sec)
    min_valid = int(round(10 * scale))
    min_end = int(round(2 * scale))
    if (
        float(np.mean(raw_bad)) >= 0.05
        or len(valid_epochs) < min_valid
        or len(start_eps) < min_end
        or len(end_eps) < min_end
    ):
        return dict(status='REJECTED', reason='INSUFFICIENT_CLEAN_SUPPORT')

    rms_0 = float(np.median([ep['rms'] for ep in start_eps]))
    mdf_0 = float(np.median([ep['mdf_hz'] for ep in start_eps]))
    mnf_0 = float(np.median([ep['mnf_hz'] for ep in start_eps]))
    t = [ep['t_mid_min'] for ep in valid_epochs]
    rms_pct = [100.0 * (ep['rms'] - rms_0) / rms_0 for ep in valid_epochs]
    mdf_pct = [100.0 * (ep['mdf_hz'] - mdf_0) / mdf_0 for ep in valid_epochs]
    mnf_pct = [100.0 * (ep['mnf_hz'] - mnf_0) / mnf_0 for ep in valid_epochs]

    rms_fit = oracle_ols_and_theilsen(t, rms_pct)
    mdf_fit = oracle_ols_and_theilsen(t, mdf_pct)
    mnf_fit = oracle_ols_and_theilsen(t, mnf_pct)
    return dict(
        status='VALID',
        n_valid_epochs=len(valid_epochs),
        rms_0=rms_0,
        mdf_0=mdf_0,
        mnf_0=mnf_0,
        slope_rms_pct_min=rms_fit['ols_slope'],
        slope_mdf_pct_min=mdf_fit['ols_slope'],
        slope_mnf_pct_min=mnf_fit['ols_slope'],
        theilsen_rms_pct_min=rms_fit['theilsen_slope'],
        theilsen_mdf_pct_min=mdf_fit['theilsen_slope'],
    )


def _ceil_sample_snap(value: float) -> int:
    nearest = round(value)
    return int(nearest) if abs(value - nearest) < 1e-8 else math.ceil(value)


def _oracle_locate_mouse_indices(labels: list[str], system: str) -> list[int]:
    indices: list[int] = []
    for k in range(1, 4):
        allowed = {f'M{k}', f'MOS{k}'} if system == 'Vicon' else {f'M{k}'}
        hits = [i for i, lbl in enumerate(labels) if lbl.split(':')[-1] in allowed]
        if len(hits) != 1:
            raise ValueError('ORACLE_MOUSE_MARKER_MISSING_OR_AMBIGUOUS')
        indices.append(hits[0])
    return indices


def _oracle_full_kinematics_ba(
    c3d_path: Path,
    system: str,
    start_1based: int,
    seconds: int = 150,
    epoch_sec: float = 10.0,
) -> dict[str, Any]:
    c = ezc3d.c3d(str(c3d_path))
    pt_params = c['parameters']['POINT']
    labels = [str(x).strip() for x in pt_params['LABELS']['value']]
    for suffix in ('2', '3'):
        k = f'LABELS{suffix}'
        if k in pt_params and 'value' in pt_params[k]:
            labels.extend(str(x).strip() for x in pt_params[k]['value'])
    fs = float(pt_params['RATE']['value'][0])
    unit = str(pt_params['UNITS']['value'][0]).strip().lower()
    if unit not in ORACLE_UNIT_TO_MM:
        raise ValueError('ORACLE_UNSUPPORTED_POINT_UNIT')
    scale_mm = ORACLE_UNIT_TO_MM[unit]
    m_idx = _oracle_locate_mouse_indices(labels, system)
    pts = np.asarray(c['data']['points'][:3, m_idx, :].transpose(2, 1, 0), dtype=np.float64)
    res = np.asarray(c['data']['meta_points']['residuals'][0, m_idx, :].T, dtype=np.float64)

    start0 = int(start_1based) - 1
    lo = _ceil_sample_snap(float(start0))
    hi = _ceil_sample_snap(float(start0) + float(seconds) * fs)
    if lo < 0 or hi > pts.shape[0] or hi <= lo:
        raise ValueError('ORACLE_KINEMATICS_WINDOW_OUT_OF_BOUNDS')
    raw_pts = pts[lo:hi]
    raw_res = res[lo:hi]
    if not np.isfinite(raw_pts).all() or not np.isfinite(raw_res).all() or np.any(raw_res < 0.0):
        raise ValueError('ORACLE_INVALID_MOUSE_MARKER')

    spd_out = oracle_mouse_speed_ba(raw_pts * scale_mm, fs=fs)
    speed = spd_out['speed']

    n_epochs = int(round(seconds / epoch_sec))
    ep_means: list[float] = []
    ep_t_mid: list[float] = []
    base_vals: list[float] = []
    for k in range(n_epochs):
        e_lo = int(round(k * epoch_sec * fs))
        e_hi = min(len(speed), int(round((k + 1) * epoch_sec * fs)))
        m_spd = float(np.mean(speed[e_lo:e_hi]))
        ep_means.append(m_spd)
        ep_t_mid.append(float(((k + 0.5) * epoch_sec) / 60.0))
        if (k + 1) * epoch_sec <= 30.0 + 1e-6:
            base_vals.append(m_spd)
    speed_0 = float(np.median(base_vals))
    speed_pct = [100.0 * (v - speed_0) / speed_0 for v in ep_means]
    fit = oracle_ols_and_theilsen(ep_t_mid, speed_pct)
    return dict(
        status='VALID',
        speed_0_mm_s=speed_0,
        mean_speed_mm_s=spd_out['mean_speed_mm_s'],
        slope_speed_pct_min=fit['ols_slope'],
        theilsen_speed_pct_min=fit['theilsen_slope'],
    )


def _pair_values_independent(
    df: pd.DataFrame,
    cond_b: str,
    cond_c: str,
    value_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    if df.empty or value_col not in df.columns:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    b_map: dict[str, float] = {}
    c_map: dict[str, float] = {}
    for _, row in df.iterrows():
        subj = str(row['subject'])
        cond = str(row['condition'])
        val = pd.to_numeric(row[value_col], errors='coerce')
        fval = float(val) if not _is_null(val) else float('nan')
        if cond == cond_b:
            if subj in b_map:
                raise ValueError('ORACLE_DUPLICATE_SUBJECT_CONDITION')
            b_map[subj] = fval
        elif cond == cond_c:
            if subj in c_map:
                raise ValueError('ORACLE_DUPLICATE_SUBJECT_CONDITION')
            c_map[subj] = fval
    common = sorted(set(b_map).intersection(c_map))
    b_vals = np.array([b_map[s] for s in common], dtype=np.float64)
    c_vals = np.array([c_map[s] for s in common], dtype=np.float64)
    return b_vals, c_vals


def _verify_paired_table(
    table_name: str,
    table_df: pd.DataFrame,
    source_df: pd.DataFrame,
    muscles: tuple[str, ...] | None,
    scopes: tuple[str, ...],
    value_col: str,
    direction: str,
    family_size: int | None,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    rows_checked = 0
    max_abs_diff = 0.0

    expected_count = (len(muscles) if muscles is not None else 1) * len(scopes) * len(ORACLE_CONTRASTS)
    if len(table_df) != expected_count:
        mismatches.append(dict(issue='ROW_COUNT_MISMATCH', expected=expected_count, actual=len(table_df)))

    muscle_iter: tuple[str | None, ...] = muscles if muscles is not None else (None,)
    for scope in scopes:
        if scope == 'All' or source_df.empty:
            scoped_src = source_df
        else:
            scoped_src = source_df[source_df['system'] == scope]

        for muscle in muscle_iter:
            m_src = scoped_src[scoped_src['muscle'] == muscle] if (muscle is not None and not scoped_src.empty) else scoped_src
            for cond_b, cond_c in ORACLE_CONTRASTS:
                contrast = f'{cond_b}-{cond_c}'
                sel = table_df[table_df['contrast'] == contrast]
                if 'system_scope' in table_df.columns:
                    sel = sel[sel['system_scope'] == scope]
                if muscle is not None:
                    sel = sel[sel['muscle'] == muscle]
                if len(sel) != 1:
                    mismatches.append(
                        dict(scope=scope, muscle=muscle, contrast=contrast, issue='MISSING_OR_DUPLICATE_ROW', found=len(sel))
                    )
                    continue
                rec = sel.iloc[0]
                rows_checked += 1

                b_vals, c_vals = _pair_values_independent(m_src, cond_b, cond_c, value_col)
                oracle = oracle_paired_sign_flip_and_ci(b_vals, c_vals, family_size=family_size)

                # Check discrete metadata
                if str(rec['status']) != str(oracle['status']):
                    mismatches.append(dict(scope=scope, muscle=muscle, contrast=contrast, field='status', expected=oracle['status'], actual=str(rec['status'])))
                if int(rec['n']) != int(oracle['n']):
                    mismatches.append(dict(scope=scope, muscle=muscle, contrast=contrast, field='n', expected=oracle['n'], actual=int(rec['n'])))
                fam_ok, _ = _close_or_both_null(rec.get('family_size'), family_size, rtol=0.0, atol=0.0)
                if not fam_ok:
                    mismatches.append(dict(scope=scope, muscle=muscle, contrast=contrast, field='family_size', expected=family_size, actual=rec.get('family_size')))

                # Check directional counts independently
                finite = np.isfinite(b_vals) & np.isfinite(c_vals)
                d = b_vals[finite] - c_vals[finite]
                exp_tied = int(np.sum(d == 0.0))
                if direction == 'higher_better':
                    exp_fav: int | None = int(np.sum(d > 0.0))
                    exp_unfav: int | None = int(np.sum(d < 0.0))
                elif direction == 'lower_better':
                    exp_fav = int(np.sum(d < 0.0))
                    exp_unfav = int(np.sum(d > 0.0))
                else:
                    exp_fav = None
                    exp_unfav = None

                for cname, exp_val in (('n_favorable', exp_fav), ('n_unfavorable', exp_unfav), ('n_tied', exp_tied)):
                    ok_c, _ = _close_or_both_null(rec.get(cname), exp_val, rtol=0.0, atol=0.0)
                    if not ok_c:
                        mismatches.append(dict(scope=scope, muscle=muscle, contrast=contrast, field=cname, expected=exp_val, actual=rec.get(cname)))

                # Check numeric estimates within rtol/atol
                for field in ('mean_diff', 'sd_diff', 'median_diff', 'ci_low', 'ci_high', 'paired_dz', 'p', 'p_bonferroni'):
                    ok_f, diff = _close_or_both_null(rec.get(field), oracle[field], rtol=rtol, atol=atol)
                    if diff is not None and diff > max_abs_diff:
                        max_abs_diff = diff
                    if not ok_f:
                        mismatches.append(
                            dict(
                                scope=scope,
                                muscle=muscle,
                                contrast=contrast,
                                field=field,
                                expected=oracle[field],
                                actual=rec.get(field),
                                abs_diff=diff,
                            )
                        )

    return dict(
        check=f'recompute_{table_name}',
        rows_checked=rows_checked,
        expected_rows=expected_count,
        rtol=rtol,
        atol=atol,
        max_abs_diff=max_abs_diff,
        mismatch_count=len(mismatches),
        mismatches=mismatches[:20],
        passed=len(mismatches) == 0,
    )


def _verify_figures_and_reports(report_dir: Path) -> dict[str, Any]:
    issues: list[str] = []
    fig_checked = 0
    for stem in ORACLE_FIGURE_STEMS:
        for ext in ('.png', '.svg'):
            p = report_dir / 'figures' / f'{stem}{ext}'
            fig_checked += 1
            if not p.is_file():
                issues.append(f'MISSING_FIGURE:{stem}{ext}')
            elif p.stat().st_size <= 0:
                issues.append(f'EMPTY_FIGURE:{stem}{ext}')

    md_path = report_dir / 'REPORT.md'
    html_path = report_dir / 'REPORT.html'
    md_links_checked = 0
    html_links_checked = 0

    if not md_path.is_file() or md_path.stat().st_size <= 0:
        issues.append('MISSING_OR_EMPTY_REPORT_MD')
    else:
        md_text = md_path.read_text(encoding='utf-8')
        if 'PROVISIONAL' not in md_text:
            issues.append('REPORT_MD_MISSING_PROVISIONAL')
        md_links = re.findall(r'!?\[[^\]]*\]\((figures/[^)]+)\)', md_text)
        if not md_links:
            issues.append('REPORT_MD_NO_FIGURE_LINKS')
        for rel in md_links:
            md_links_checked += 1
            target = (report_dir / rel).resolve()
            if not target.is_relative_to(report_dir.resolve()) or not target.is_file() or target.stat().st_size <= 0:
                issues.append(f'BROKEN_MD_LINK:{rel}')

    if not html_path.is_file() or html_path.stat().st_size <= 0:
        issues.append('MISSING_OR_EMPTY_REPORT_HTML')
    else:
        html_text = html_path.read_text(encoding='utf-8')
        if 'PROVISIONAL' not in html_text:
            issues.append('REPORT_HTML_MISSING_PROVISIONAL')
        html_links = re.findall(r'(?:src|href)="(figures/[^"]+)"', html_text)
        if not html_links:
            issues.append('REPORT_HTML_NO_FIGURE_LINKS')
        for rel in html_links:
            html_links_checked += 1
            target = (report_dir / rel).resolve()
            if not target.is_relative_to(report_dir.resolve()) or not target.is_file() or target.stat().st_size <= 0:
                issues.append(f'BROKEN_HTML_LINK:{rel}')

    return dict(
        check='figures_and_report_links',
        figures_checked=fig_checked,
        md_links_checked=md_links_checked,
        html_links_checked=html_links_checked,
        issues=issues,
        passed=len(issues) == 0,
    )


def _select_representative_channels(primary_valid: pd.DataFrame) -> list[pd.Series]:
    """Deterministically select representative channels per (system, rounded rate_hz)."""
    if primary_valid.empty:
        return []
    work = primary_valid.copy()
    rate_col = 'rate_hz' if 'rate_hz' in work.columns else 'fs'
    work['_rate_key'] = pd.to_numeric(work[rate_col], errors='coerce').round(2)
    sort_cols = [c for c in ('system', '_rate_key', 'subject', 'condition', 'muscle') if c in work.columns]
    work = work.sort_values(sort_cols, kind='mergesort')
    selected: list[pd.Series] = []
    seen_groups: set[tuple[str, float]] = set()
    for _, row in work.iterrows():
        grp = (str(row['system']), float(row['_rate_key']) if not _is_null(row['_rate_key']) else -1.0)
        if grp in seen_groups:
            continue
        seen_groups.add(grp)
        selected.append(row)
    return selected


def _verify_representative_raw_channels(
    root: Path,
    primary_valid: pd.DataFrame,
    rtol: float = 1e-7,
    atol: float = 1e-7,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    selected_rows = _select_representative_channels(primary_valid)
    if not selected_rows:
        checks.append(dict(check='raw_channel_reverification', passed=False, reason='NO_VALID_PRIMARY_CHANNELS'))
        return checks

    for idx_sel, row in enumerate(selected_rows, start=1):
        system = str(row['system'])
        src_rel = str(row['source_path'])
        raw_channel = str(row['raw_channel'])
        lo = int(row['raw_start'])
        hi = int(row['raw_stop'])
        rate_hz = float(row['rate_hz']) if 'rate_hz' in row and not _is_null(row['rate_hz']) else float(row['fs'])
        expected_sha = str(row['source_sha256']) if 'source_sha256' in row and not _is_null(row['source_sha256']) else None

        src_path = source(root, src_rel)
        snap_before = snapshot(src_path)
        aux_before: dict[str, Any] | None = None
        aux_path: Path | None = None

        try:
            if expected_sha and snap_before['sha256'] != expected_sha:
                raise ValueError('RAW_SOURCE_SHA_MISMATCH')

            if system == 'Vicon':
                c = ezc3d.c3d(str(src_path))
                an_params = c['parameters']['ANALOG']
                labels = [str(x).strip() for x in an_params['LABELS']['value']]
                for suffix in ('2', '3'):
                    k = f'LABELS{suffix}'
                    if k in an_params and 'value' in an_params[k]:
                        labels.extend(str(x).strip() for x in an_params[k]['value'])
                if raw_channel not in labels:
                    raise ValueError('ORACLE_VICON_CHANNEL_NOT_FOUND')
                ch_idx = labels.index(raw_channel)
                fa = float(c['header']['analogs']['frame_rate'])
                if not math.isclose(fa, rate_hz, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError('ORACLE_VICON_RATE_MISMATCH')
                x_seg = np.asarray(c['data']['analogs'][0, ch_idx][lo:hi], dtype=np.float64)
                blank_mask = None
                del c
                gc.collect()
            elif system == 'Cortex':
                hpf_path = src_path.with_suffix('.hpf')
                aux_path = hpf_path
                aux_before = snapshot(hpf_path)
                frame = pd.read_csv(src_path)
                hpf_info, hpf_arrays = decode_hpf(hpf_path.read_bytes())
                cols = list(frame.columns)
                if raw_channel not in cols or cols.count(raw_channel) != 1:
                    raise ValueError('ORACLE_CORTEX_CSV_CHANNEL_NOT_FOUND')
                col_idx = cols.index(raw_channel)
                if col_idx < 1 or not str(cols[col_idx - 1]).startswith('X[s]'):
                    raise ValueError('ORACLE_CORTEX_TIMESTAMP_COL_MISSING')
                ts_csv = pd.to_numeric(frame.iloc[:, col_idx - 1], errors='coerce').to_numpy(dtype=np.float64)
                x_csv = pd.to_numeric(frame[raw_channel], errors='coerce').to_numpy(dtype=np.float64)
                arr = np.asarray(hpf_arrays[raw_channel], dtype=np.float64)
                if not (len(arr) <= len(x_csv) and np.isfinite(x_csv[:len(arr)]).all() and np.allclose(arr, x_csv[:len(arr)], rtol=6e-7, atol=1e-12)):
                    raise ValueError('ORACLE_HPF_CSV_MISMATCH')
                ch_meta = {r['Name']: r for r in hpf_info['channels']}[raw_channel]
                fs_hpf = float(ch_meta['PerChannelSampleRate'])
                if not math.isclose(fs_hpf, rate_hz, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError('ORACLE_CORTEX_RATE_MISMATCH')
                x_seg = arr[lo:hi].copy()
                blank_mask = ~np.isfinite(ts_csv[lo:hi])
            else:
                raise ValueError(f'ORACLE_UNKNOWN_SYSTEM:{system}')

            oracle = _oracle_full_channel_ba(
                x_seg,
                fs=rate_hz,
                system=system,
                blank_ts_mask=blank_mask,
                apply_notch=True,
                epoch_sec=10.0,
                total_sec=150.0,
            )

            snap_after = snapshot(src_path)
            unchanged = snap_before == snap_after
            if aux_path is not None and aux_before is not None:
                unchanged = unchanged and (aux_before == snapshot(aux_path))

            field_diffs: dict[str, float | None] = {}
            all_ok = unchanged and (oracle['status'] == 'VALID')
            for field in (
                'rms_0',
                'mdf_0',
                'mnf_0',
                'slope_rms_pct_min',
                'slope_mdf_pct_min',
                'slope_mnf_pct_min',
                'theilsen_rms_pct_min',
                'theilsen_mdf_pct_min',
            ):
                if field in row:
                    ok_f, diff = _close_or_both_null(row[field], oracle.get(field), rtol=rtol, atol=atol)
                    field_diffs[field] = diff
                    if not ok_f:
                        all_ok = False

            checks.append(
                dict(
                    check='raw_channel_reverification_ba_periodogram',
                    selection_index=idx_sel,
                    system=system,
                    rate_hz=rate_hz,
                    muscle=str(row['muscle']),
                    source_unchanged=unchanged,
                    oracle_status=oracle['status'],
                    rtol=rtol,
                    atol=atol,
                    field_abs_diffs=field_diffs,
                    passed=all_ok,
                )
            )
        except Exception as exc:
            checks.append(
                dict(
                    check='raw_channel_reverification_ba_periodogram',
                    selection_index=idx_sel,
                    system=system,
                    rate_hz=rate_hz,
                    muscle=str(row['muscle']),
                    error=str(exc),
                    passed=False,
                )
            )

    return checks


def _verify_representative_raw_kinematics(
    root: Path,
    kinematics_df: pd.DataFrame,
    rtol: float = 1e-7,
    atol: float = 1e-7,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if kinematics_df.empty or 'motion_path' not in kinematics_df.columns:
        return checks

    k10 = kinematics_df[kinematics_df['status'] == 'VALID'].copy()
    if 'epoch_sec' in k10.columns:
        k10 = k10[np.isclose(pd.to_numeric(k10['epoch_sec'], errors='coerce').to_numpy(dtype=float), 10.0, equal_nan=False)]
    if k10.empty:
        return checks

    sort_cols = [c for c in ('system', 'subject', 'condition') if c in k10.columns]
    k10 = k10.sort_values(sort_cols, kind='mergesort')
    seen_sys: set[str] = set()
    sel_idx = 0
    for _, row in k10.iterrows():
        system = str(row['system'])
        if system in seen_sys or _is_null(row.get('motion_path')):
            continue
        seen_sys.add(system)
        sel_idx += 1
        m_path = source(root, str(row['motion_path']))
        snap_before = snapshot(m_path)
        try:
            start_1based = int(row['start_1based']) if ('start_1based' in row and not _is_null(row['start_1based'])) else 1
            oracle = _oracle_full_kinematics_ba(m_path, system=system, start_1based=start_1based, seconds=150, epoch_sec=10.0)
            unchanged = snap_before == snapshot(m_path)
            field_diffs: dict[str, float | None] = {}
            all_ok = unchanged
            for field in ('speed_0_mm_s', 'mean_speed_mm_s', 'slope_speed_pct_min', 'theilsen_speed_pct_min'):
                if field in row:
                    ok_f, diff = _close_or_both_null(row[field], oracle.get(field), rtol=rtol, atol=atol)
                    field_diffs[field] = diff
                    if not ok_f:
                        all_ok = False
            checks.append(
                dict(
                    check='raw_kinematics_reverification_ba',
                    selection_index=sel_idx,
                    system=system,
                    source_unchanged=unchanged,
                    rtol=rtol,
                    atol=atol,
                    field_abs_diffs=field_diffs,
                    passed=all_ok,
                )
            )
        except Exception as exc:
            checks.append(
                dict(
                    check='raw_kinematics_reverification_ba',
                    selection_index=sel_idx,
                    system=system,
                    error=str(exc),
                    passed=False,
                )
            )
    return checks


# ---------------------------------------------------------------------------
# 3. Post-Seal Archive Validation Entrypoint
# ---------------------------------------------------------------------------

def _resolve_inside_root(root: Path, candidate: str | Path) -> Path:
    p = Path(candidate)
    if p.is_absolute():
        resolved = p.resolve()
        no_links(resolved, root)
        if not resolved.is_relative_to(root):
            raise ValueError('PATH_OUTSIDE_ROOT')
        return resolved
    return source(root, str(candidate))


def validate_report_archive(
    data_root: str | Path,
    report_path: str | Path,
    report_seal: str,
    output_path: str | Path,
) -> dict[str, Any]:
    """Run full independent post-seal verification on a GridShot JASA report archive."""
    started_at = datetime.now().astimezone().isoformat()
    root = Path(data_root).resolve()
    report_dir = _resolve_inside_root(root, report_path)

    out_candidate = Path(output_path)
    if not out_candidate.is_absolute():
        out_candidate = (root / out_candidate).resolve()
    else:
        out_candidate = out_candidate.resolve()
    out_dir = new_archive(root, out_candidate)

    checks: list[dict[str, Any]] = []
    try:
        # 1. Verify report archive seal and manifest members
        manifest_records = verify_archive(report_dir, expected_seal=report_seal)
        observed_seal = sha(report_dir / 'FINAL_HASHES.json')
        checks.append(
            dict(
                check='report_archive_seal',
                report_seal_sha256=observed_seal,
                manifest_files=len(manifest_records),
                passed=(observed_seal == report_seal),
            )
        )

        # 2. Verify raw inputs recorded in inputs_after.json remain unchanged on disk
        inputs_after_path = report_dir / 'inputs_after.json'
        if inputs_after_path.is_file():
            recorded_inputs = load(inputs_after_path)
            changed_count = 0
            for rel_name, rec_snap in recorded_inputs.items():
                cur_snap = snapshot(source(root, rel_name))
                if cur_snap != rec_snap:
                    changed_count += 1
            checks.append(
                dict(
                    check='raw_inputs_invariance_since_report',
                    files_checked=len(recorded_inputs),
                    changed_files=changed_count,
                    passed=(changed_count == 0),
                )
            )

        # 3. Independently recompute primary_f1_mdf, primary_f2_rms, and speed_contrasts
        channel_df = pd.read_csv(report_dir / 'channel_results.csv')
        kinematics_df = pd.read_csv(report_dir / 'kinematics_results.csv')
        f1_df = pd.read_csv(report_dir / 'primary_f1_mdf.csv')
        f2_df = pd.read_csv(report_dir / 'primary_f2_rms.csv')
        speed_df = pd.read_csv(report_dir / 'speed_contrasts.csv')

        primary_valid = channel_df[
            (channel_df['status'] == 'VALID') & (channel_df['variant'] == 'primary_10s_notched')
        ].copy()

        checks.append(
            _verify_paired_table(
                table_name='primary_f1_mdf',
                table_df=f1_df,
                source_df=primary_valid,
                muscles=ORACLE_PRIMARY_MUSCLES,
                scopes=('All',),
                value_col='slope_mdf_pct_min',
                direction='higher_better',
                family_size=ORACLE_FAMILY_SIZE,
                rtol=1e-9,
                atol=1e-9,
            )
        )
        checks.append(
            _verify_paired_table(
                table_name='primary_f2_rms',
                table_df=f2_df,
                source_df=primary_valid,
                muscles=ORACLE_PRIMARY_MUSCLES,
                scopes=('All',),
                value_col='slope_rms_pct_min',
                direction='lower_better',
                family_size=ORACLE_FAMILY_SIZE,
                rtol=1e-9,
                atol=1e-9,
            )
        )

        if kinematics_df.empty and speed_df.empty:
            checks.append(
                dict(
                    check='recompute_speed_contrasts',
                    rows_checked=0,
                    expected_rows=0,
                    passed=True,
                )
            )
        else:
            kin_valid = kinematics_df[kinematics_df['status'] == 'VALID'].copy()
            if 'epoch_sec' in kin_valid.columns:
                kin_valid = kin_valid[
                    np.isclose(
                        pd.to_numeric(kin_valid['epoch_sec'], errors='coerce').to_numpy(dtype=float),
                        10.0,
                        equal_nan=False,
                    )
                ].copy()
            checks.append(
                _verify_paired_table(
                    table_name='speed_contrasts',
                    table_df=speed_df,
                    source_df=kin_valid,
                    muscles=None,
                    scopes=('All', 'Vicon', 'Cortex'),
                    value_col='slope_speed_pct_min',
                    direction='two_sided',
                    family_size=None,
                    rtol=1e-9,
                    atol=1e-9,
                )
            )

        # 4. Representative raw Vicon C3D & Cortex HPF+CSV re-verification (rtol=1e-7, atol=1e-7)
        checks.extend(_verify_representative_raw_channels(root, primary_valid, rtol=1e-7, atol=1e-7))
        checks.extend(_verify_representative_raw_kinematics(root, kinematics_df, rtol=1e-7, atol=1e-7))

        # 5. Figures (5 PNG + 5 SVG) & REPORT.md / REPORT.html links
        checks.append(_verify_figures_and_reports(report_dir))

        # 6. Post-run seal invariance check on report archive
        verify_archive(report_dir, expected_seal=report_seal)
        checks.append(dict(check='report_archive_post_seal', report_seal_sha256=report_seal, passed=True))

        passed_count = sum(1 for c in checks if c.get('passed') is True)
        all_passed = passed_count == len(checks) and len(checks) > 0
        completed_at = datetime.now().astimezone().isoformat()

        _write_json(out_dir / 'validation_checks.json', checks)
        _write_json(out_dir / 'code_version.json', provenance())
        run_summary = dict(
            status='PASS' if all_passed else 'FAIL',
            method_status='PROVISIONAL',
            method_approval=False,
            started_at=started_at,
            completed_at=completed_at,
            report_seal_sha256=report_seal,
            checks_total=len(checks),
            checks_passed=passed_count,
            checks_failed=len(checks) - passed_count,
        )
        _write_json(out_dir / 'run.json', run_summary)
        validation_seal = seal(out_dir)
        run_summary['validation_seal_sha256'] = validation_seal
        return run_summary
    except Exception:
        (out_dir / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        _write_json(
            out_dir / 'validation_checks.json',
            checks,
        )
        _write_json(
            out_dir / 'run.json',
            dict(
                status='FAIL',
                method_status='PROVISIONAL',
                method_approval=False,
                report_seal_sha256=report_seal,
                failure='See failure.txt; never append or reuse stage',
            ),
        )
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, help='Study data root directory')
    parser.add_argument('--report', required=True, help='Path to sealed GridShot JASA report archive')
    parser.add_argument('--report-seal', required=True, help='Expected SHA-256 of report FINAL_HASHES.json')
    parser.add_argument('--output', required=True, help='New non-existing validation output directory inside --data-root')
    args = parser.parse_args(argv)

    try:
        summary = validate_report_archive(
            data_root=args.data_root,
            report_path=args.report,
            report_seal=args.report_seal,
            output_path=args.output,
        )
        print(f"VALIDATION_STATUS {summary['status']}", flush=True)
        print(f"CHECKS_PASSED {summary['checks_passed']}/{summary['checks_total']}", flush=True)
        print('SEALED_GRIDSHOT_JASA_VALIDATION', flush=True)
        return 0 if summary['status'] == 'PASS' else 1
    except Exception:
        print('VALIDATION_STATUS FAIL', flush=True)
        print('INCOMPLETE_GRIDSHOT_JASA_VALIDATION_SEE_FAILURE', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
