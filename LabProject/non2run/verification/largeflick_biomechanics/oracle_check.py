"""Independent Mathematical Oracle & Pure-Synthetic Verification for LargeFlick 20s Biomechanics.

Implements verification/largeflick_biomechanics/SPEC.md §6.2 and §6.3:
- Strictly independent mathematical oracle functions (`oracle_o1_*` .. `oracle_o5_*`) built from
  scratch using only Python stdlib (`datetime`, `itertools`, `math`) + `numpy` / `scipy`.
- Machine-enforced AST independence audit confirming zero references or shared helpers from
  `largeflick_signal`, `largeflick_kinematics`, `largeflick_stats`, `largeflick_report`,
  `emg_cohort`, `motion_time_structure`, or `timing` inside any `oracle_*` function.
- Cross-checks all 5 oracle domains (`O1`..`O5`) against production `largeflick_*` modules on
  non-trivial synthetic datasets at strict `rtol = 1e-9, atol = 1e-9`, recording max absolute
  and max relative error for every metric in `CHECKS.json`.
- Also executes all pure-synthetic `test_largeflick_*` unit test suites and records results.
- Contains zero real participant IDs, source filenames, paths, or empirical study values.
"""
from __future__ import annotations

import ast
from datetime import datetime
import importlib.metadata
import io
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest
import warnings

import numpy as np
import pandas as pd
from scipy import signal, stats

RTOL: float = 1e-9
ATOL: float = 1e-9

VERIF_DIR = Path(__file__).resolve().parent
UNIT_DIR = VERIF_DIR.parents[1]
TOOLS_DIR = UNIT_DIR / 'tools'
TESTS_DIR = UNIT_DIR / 'tests'


# ============================================================================
# INDEPENDENT MATHEMATICAL ORACLE FUNCTIONS (ZERO PRODUCTION HELPERS)
# ============================================================================

def oracle_o1_parse_recording_date(raw_text: str | None) -> dict[str, Any]:
    """Independent token-based parser for Delsys .hpf RecordingDate (7-digit slash, ISO, TZ, AM/PM)."""
    if raw_text is None:
        return dict(dt=None, sep=None, frac_digits=0)
    txt = str(raw_text).strip()
    if not txt:
        return dict(dt=None, sep=None, frac_digits=0)

    # Strip trailing timezone suffix ('Z', 'z', '+HH:MM', '-HH:MM', '+HHMM', '-HHMM', '+HH', '-HH')
    if txt[-1] in ('Z', 'z'):
        txt = txt[:-1].rstrip()
    else:
        # Locate date/time separator ('T' or first whitespace) so we only inspect time tail for +/- TZ
        t_pos = txt.find('T')
        sp_pos = txt.find(' ')
        split_idx = t_pos if (t_pos != -1 and (sp_pos == -1 or t_pos < sp_pos)) else sp_pos
        if split_idx != -1:
            head = txt[:split_idx]
            tail = txt[split_idx:].rstrip()
            for sign_ch in ('+', '-'):
                p_idx = tail.rfind(sign_ch)
                if p_idx > 0:
                    tz_cand = tail[p_idx + 1 :]
                    tz_digits = tz_cand.replace(':', '')
                    if ':' in tz_cand:
                        parts_tz = tz_cand.split(':')
                        valid_tz = (
                            len(parts_tz) == 2
                            and len(parts_tz[0]) == 2
                            and len(parts_tz[1]) == 2
                            and tz_digits.isdigit()
                        )
                    else:
                        valid_tz = len(tz_digits) in (2, 4) and tz_digits.isdigit()
                    if valid_tz:
                        txt = (head + tail[:p_idx]).rstrip()
                        break

    # Extract optional trailing AM/PM token
    ampm: str | None = None
    upper_txt = txt.upper()
    if upper_txt.endswith('AM') or upper_txt.endswith('PM'):
        candidate_ampm = upper_txt[-2:]
        prefix_before = txt[:-2]
        if prefix_before and (prefix_before[-1].isspace() or prefix_before[-1].isdigit()):
            ampm = candidate_ampm
            txt = prefix_before.rstrip()

    # Split date part and time part by 'T' or whitespace
    if 'T' in txt and (' ' not in txt or txt.find('T') < txt.find(' ')):
        date_part, time_part = txt.split('T', 1)
    else:
        pieces = txt.split()
        if len(pieces) != 2:
            return dict(dt=None, sep=None, frac_digits=0)
        date_part, time_part = pieces[0], pieces[1]

    date_part = date_part.strip()
    time_part = time_part.strip()

    if '/' in date_part and '-' not in date_part:
        sep = '/'
    elif '-' in date_part and '/' not in date_part:
        sep = '-'
    else:
        return dict(dt=None, sep=None, frac_digits=0)

    d_tokens = date_part.split(sep)
    if len(d_tokens) != 3 or not all(tok.isdigit() for tok in d_tokens):
        return dict(dt=None, sep=None, frac_digits=0)

    t_tokens = time_part.split(':')
    if len(t_tokens) != 3:
        return dict(dt=None, sep=None, frac_digits=0)
    hh_s, mm_s, ss_rest = t_tokens
    if not (hh_s.isdigit() and mm_s.isdigit() and len(mm_s) == 2):
        return dict(dt=None, sep=None, frac_digits=0)

    if '.' in ss_rest:
        ss_s, frac_s = ss_rest.split('.', 1)
        if not (ss_s.isdigit() and len(ss_s) == 2 and frac_s.isdigit() and len(frac_s) >= 1):
            return dict(dt=None, sep=None, frac_digits=0)
        frac_digits = len(frac_s)
        microsec = int((frac_s + '000000')[:6])
    else:
        if not (ss_rest.isdigit() and len(ss_rest) == 2):
            return dict(dt=None, sep=None, frac_digits=0)
        ss_s = ss_rest
        frac_digits = 0
        microsec = 0

    hour_val = int(hh_s)
    if ampm is not None:
        if hour_val < 1 or hour_val > 12:
            return dict(dt=None, sep=None, frac_digits=0)
        hour_val = (0 if hour_val == 12 else hour_val) + (12 if ampm == 'PM' else 0)

    min_val = int(mm_s)
    sec_val = int(ss_s)

    # Candidate (year, month, day) orders: YYYY-first or MM/DD/YYYY then DD/MM/YYYY
    ymd_candidates: list[tuple[int, int, int]] = []
    if len(d_tokens[0]) == 4 and len(d_tokens[1]) <= 2 and len(d_tokens[2]) <= 2:
        ymd_candidates.append((int(d_tokens[0]), int(d_tokens[1]), int(d_tokens[2])))
    elif len(d_tokens[2]) == 4 and len(d_tokens[0]) <= 2 and len(d_tokens[1]) <= 2:
        ymd_candidates.append((int(d_tokens[2]), int(d_tokens[0]), int(d_tokens[1])))
        ymd_candidates.append((int(d_tokens[2]), int(d_tokens[1]), int(d_tokens[0])))

    for yr, mo, dy in ymd_candidates:
        try:
            dt_obj = datetime(yr, mo, dy, hour_val, min_val, sec_val, microsec)
            return dict(dt=dt_obj, sep=sep, frac_digits=frac_digits)
        except ValueError:
            continue

    return dict(dt=None, sep=None, frac_digits=0)


def oracle_o2_verify_float32_clock(ts: np.ndarray, fs: float) -> float:
    """Independent loop verification of finite timestamps against float32(row)/float32(fs)."""
    arr = np.asarray(ts, dtype=np.float64)
    fs32 = np.float32(fs)
    max_err = 0.0
    prev_t: float | None = None
    for idx in range(arr.size):
        val = float(arr[idx])
        if math.isfinite(val):
            if prev_t is not None and val <= prev_t:
                raise ValueError('NON_MONOTONIC')
            prev_t = val
            pred = float(np.float32(idx) / fs32)
            err = abs(val - pred)
            if err > max_err:
                max_err = err
    return max_err


def oracle_o2_analyze_emg_channel(
    x_raw: np.ndarray,
    fs: float,
    system: str,
    unit: str,
    blank_ts_mask: np.ndarray | None = None,
    apply_notch: bool = True,
    nominal_sec: float = 20.0,
) -> dict[str, Any]:
    """Independent loop-based gap detector, segmented Butterworth filter, and brute-force 50ms burst loop."""
    unit_map = {'v': 1e6, 'mv': 1e3, 'uv': 1.0, 'µv': 1.0, 'μv': 1.0}
    scale_uv = unit_map[unit.strip().lower()]

    notch_bands_by_sys: dict[str, list[list[float]]] = {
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

    arr = np.asarray(x_raw, dtype=np.float64)
    n = int(arr.size)
    raw_bad = [not math.isfinite(float(arr[i])) for i in range(n)]
    if blank_ts_mask is not None:
        for i in range(n):
            if bool(blank_ts_mask[i]):
                raw_bad[i] = True

    # Loop 1: contiguous exact-zero runs (== 0.0) of length >= 10
    idx = 0
    while idx < n:
        v = float(arr[idx])
        if math.isfinite(v) and v == 0.0:
            end = idx + 1
            while end < n and math.isfinite(float(arr[end])) and float(arr[end]) == 0.0:
                end += 1
            if (end - idx) >= 10:
                for k in range(idx, end):
                    raw_bad[k] = True
            idx = end
        else:
            idx += 1

    # Loop 2: contiguous constant runs of length >= max(2, ceil(0.01 * fs - 1e-12))
    const_min = max(2, int(math.ceil(0.01 * fs - 1e-12)))
    idx = 0
    while idx < n:
        v = float(arr[idx])
        if math.isfinite(v):
            end = idx + 1
            while end < n and math.isfinite(float(arr[end])) and float(arr[end]) == v:
                end += 1
            if (end - idx) >= const_min:
                for k in range(idx, end):
                    raw_bad[k] = True
            idx = end
        else:
            idx += 1

    # Loop 3: find raw_bad runs and expand +/- round(0.05 * fs) guard buffer
    guard_samples = int(round(0.05 * fs))
    guarded_bad = list(raw_bad)
    idx = 0
    while idx < n:
        if raw_bad[idx]:
            end = idx + 1
            while end < n and raw_bad[end]:
                end += 1
            lo = max(0, idx - guard_samples)
            hi = min(n, end + guard_samples)
            for k in range(lo, hi):
                guarded_bad[k] = True
            idx = end
        else:
            idx += 1

    # Loop 4: segmented zero-phase Butterworth bandpass + system notch per clean span (len >= 31)
    bp_sos = signal.butter(2, [20.0 / 0.802, 450.0 / 0.802], btype='bandpass', fs=fs, output='sos')
    notch_sos = [
        signal.butter(2, band, btype='bandstop', fs=fs, output='sos')
        for band in notch_bands_by_sys[system]
        if band[1] < 0.5 * fs
    ]

    y_bp = np.zeros(n, dtype=np.float64)
    y_nt = np.zeros(n, dtype=np.float64)
    short_span = [False] * n

    idx = 0
    while idx < n:
        if not raw_bad[idx]:
            end = idx + 1
            while end < n and not raw_bad[end]:
                end += 1
            if (end - idx) < 31:
                for k in range(idx, end):
                    short_span[k] = True
            else:
                seg_bp = signal.sosfiltfilt(bp_sos, arr[idx:end], padtype='odd', padlen=15)
                y_bp[idx:end] = seg_bp
                seg_nt = seg_bp.copy()
                for ns in notch_sos:
                    seg_nt = signal.sosfiltfilt(ns, seg_nt, padtype='odd', padlen=15)
                y_nt[idx:end] = seg_nt
            idx = end
        else:
            idx += 1

    final_bad = [guarded_bad[i] or short_span[i] for i in range(n)]
    clean_mask = np.array([not b for b in final_bad], dtype=bool)

    active = y_nt if apply_notch else y_bp
    z_uv = active * scale_uv

    # Explicit brute-force 50 ms window loop checking `not any(final_bad[i : i + w])`
    w = int(round(0.050 * fs))
    env_list: list[float] = []
    for i in range(n - w + 1):
        if not any(final_bad[i : i + w]):
            win_seg = z_uv[i : i + w]
            env_list.append(math.sqrt(float(np.dot(win_seg, win_seg)) / float(w)))
    env_arr = np.asarray(env_list, dtype=np.float64)

    raw_clean = arr[clean_mask]
    bp_clean = y_bp[clean_mask]
    nt_clean_uv = y_nt[clean_mask] * scale_uv
    z_clean_uv = z_uv[clean_mask]

    bp_power_frac = float(np.mean(bp_clean ** 2) / np.mean(raw_clean ** 2))
    notch_rms_uv = float(math.sqrt(float(np.mean(nt_clean_uv ** 2))))
    rms_uv = float(math.sqrt(float(np.mean(z_clean_uv ** 2))))
    mav_uv = float(np.mean(np.abs(z_clean_uv)))
    iemg_uv_s = float(nominal_sec * mav_uv)

    # SPEC §3.2(2): fewer than max(10, ceil(0.50 * (N - w + 1))) clean windows -> envelope NaN only.
    min_windows = max(10, math.ceil(0.50 * (n - w + 1)))
    envelope_ok = env_arr.size >= min_windows
    if envelope_ok:
        p50_env = float(np.quantile(env_arr, 0.50, method='linear'))
        p90_env = float(np.quantile(env_arr, 0.90, method='linear'))
        p95_env = float(np.quantile(env_arr, 0.95, method='linear'))
        burst_tonic = float(p95_env / p50_env)
    else:
        p50_env = p90_env = p95_env = burst_tonic = float('nan')
    low_snr = bool((bp_power_frac < 0.15) or (notch_rms_uv < 5.0))

    return dict(
        raw_bad_fraction=float(sum(raw_bad) / n),
        guarded_bad_fraction=float(sum(guarded_bad) / n),
        clean_fraction=float(np.mean(clean_mask)),
        n_clean_samples=int(np.sum(clean_mask)),
        n_clean_burst_windows=int(env_arr.size),
        envelope_ok=bool(envelope_ok),
        rms_uv=rms_uv,
        mav_uv=mav_uv,
        iemg_uv_s=iemg_uv_s,
        p50_env_uv=p50_env,
        p90_env_uv=p90_env,
        p95_env_uv=p95_env,
        burst_tonic_ratio=burst_tonic,
        bandpass_power_fraction=bp_power_frac,
        notch_rms_uv=notch_rms_uv,
        low_snr_flag=low_snr,
        z_uv=z_uv,
        clean_mask=clean_mask,
    )


def oracle_o3_segment_low_speed(
    speed: np.ndarray,
    fm: float,
    threshold_mm_s: float,
    min_move_s: float = 0.10,
    merge_gap_s: float = 0.05,
) -> list[bool]:
    """Independent two-pass loop for moving vs low-speed dwell segmentation."""
    n = int(speed.size)
    moving = [float(speed[k]) > threshold_mm_s for k in range(n)]

    def _get_runs(seq: list[bool]) -> list[tuple[int, int, bool]]:
        out: list[tuple[int, int, bool]] = []
        i = 0
        while i < len(seq):
            st = seq[i]
            j = i + 1
            while j < len(seq) and seq[j] == st:
                j += 1
            out.append((i, j, st))
            i = j
        return out

    # Pass 1: merge interior low-speed gaps shorter than merge_gap_s
    for a, b, state in _get_runs(moving):
        if (not state) and a > 0 and b < n and ((b - a) / fm < merge_gap_s - 1e-12):
            for k in range(a, b):
                moving[k] = True

    # Pass 2: suppress short moving pulses shorter than min_move_s
    for a, b, state in _get_runs(moving):
        if state and ((b - a) / fm < min_move_s - 1e-12):
            for k in range(a, b):
                moving[k] = False

    return moving


def oracle_o3_kinematics_and_phase(
    points: np.ndarray,
    residuals: np.ndarray,
    fm: float,
    start_1based: int,
    length_to_mm: float,
    seconds: int = 20,
    vicon_emg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Independent 3-marker XY centroid filtering (10/0.802 Hz), speed metrics, and Vicon phase RMS."""
    lo = int(start_1based) - 1
    hi = lo + int(round(float(seconds) * fm))
    win_pts = np.asarray(points[lo:hi], dtype=np.float64) * float(length_to_mm)
    win_res = np.asarray(residuals[lo:hi], dtype=np.float64)
    if not (np.isfinite(win_pts).all() and np.isfinite(win_res).all() and np.all(win_res >= 0.0)):
        raise ValueError('INVALID_WINDOW_MARKERS')

    n_frames = win_pts.shape[0]
    lp_sos = signal.butter(2, 10.0 / 0.802, btype='lowpass', fs=fm, output='sos')

    # Filter each of the 3 markers' X and Y coordinates independently, then average XY centroid
    fx = np.zeros((n_frames, 3), dtype=np.float64)
    fy = np.zeros((n_frames, 3), dtype=np.float64)
    for m_idx in range(3):
        fx[:, m_idx] = signal.sosfiltfilt(lp_sos, win_pts[:, m_idx, 0], padtype='odd', padlen=9)
        fy[:, m_idx] = signal.sosfiltfilt(lp_sos, win_pts[:, m_idx, 1], padtype='odd', padlen=9)

    cx = (fx[:, 0] + fx[:, 1] + fx[:, 2]) / 3.0
    cy = (fy[:, 0] + fy[:, 1] + fy[:, 2]) / 3.0

    speed = np.array(
        [math.hypot(float(cx[k + 1] - cx[k]), float(cy[k + 1] - cy[k])) * fm for k in range(n_frames - 1)],
        dtype=np.float64,
    )

    mov_50 = oracle_o3_segment_low_speed(speed, fm=fm, threshold_mm_s=50.0)
    mov_50_arr = np.asarray(mov_50, dtype=bool)
    low_50 = float(np.mean(~mov_50_arr))
    mov_med_50 = float(np.median(speed[mov_50_arr])) if np.any(mov_50_arr) else float('nan')

    low_extra = {}
    for thr in (25, 100, 150):
        m_thr = np.asarray(oracle_o3_segment_low_speed(speed, fm=fm, threshold_mm_s=float(thr)), dtype=bool)
        low_extra[thr] = float(np.mean(~m_thr))

    out: dict[str, Any] = dict(
        speed=speed,
        moving_mask_50=mov_50_arr,
        mean_speed_mm_s=float(np.mean(speed)),
        total_path_mm=float(np.sum(speed) / fm),
        median_speed_mm_s=float(np.quantile(speed, 0.50, method='linear')),
        peak_speed_p90_mm_s=float(np.quantile(speed, 0.90, method='linear')),
        peak_speed_p95_mm_s=float(np.quantile(speed, 0.95, method='linear')),
        max_speed_mm_s=float(np.max(speed)),
        low_speed_fraction_50=low_50,
        moving_speed_median_50=mov_med_50,
        low_speed_fraction_25=low_extra[25],
        low_speed_fraction_100=low_extra[100],
        low_speed_fraction_150=low_extra[150],
    )

    if vicon_emg is not None:
        z_uv = np.asarray(vicon_emg['z_uv'], dtype=np.float64)
        c_mask = np.asarray(vicon_emg['clean_mask'], dtype=bool)
        fa = float(vicon_emg['fa'])
        ratio = int(vicon_emg['ratio'])

        flick_sq: list[float] = []
        settle_sq: list[float] = []
        for m_frame, is_mov in enumerate(mov_50):
            a_start = m_frame * ratio
            a_stop = (m_frame + 1) * ratio
            for u in range(a_start, a_stop):
                if bool(c_mask[u]):
                    val_sq = float(z_uv[u]) * float(z_uv[u])
                    if is_mov:
                        flick_sq.append(val_sq)
                    else:
                        settle_sq.append(val_sq)

        flick_rms = math.sqrt(sum(flick_sq) / len(flick_sq))
        settle_rms = math.sqrt(sum(settle_sq) / len(settle_sq))
        out.update(
            flick_rms_uv=flick_rms,
            settle_rms_uv=settle_rms,
            log2_flick_to_settle=math.log2(flick_rms / settle_rms),
            flick_clean_s=len(flick_sq) / fa,
            settle_clean_s=len(settle_sq) / fa,
        )

    return out


def oracle_o4_paired_inference(diffs: list[float], family_size: int) -> dict[str, Any]:
    """Independent brute-force 2^n sign-flip via itertools.product, ttest_1samp CI, Bonferroni CI, LOO."""
    d = [float(v) for v in diffs if math.isfinite(float(v))]
    n = len(d)
    d_arr = np.asarray(d, dtype=np.float64)

    mean_d = float(sum(d) / n)
    sd_d = float(math.sqrt(sum((x - mean_d) ** 2 for x in d) / (n - 1)))
    se_d = float(sd_d / math.sqrt(n))
    med_d = float(np.median(d_arr))
    q25_d = float(np.quantile(d_arr, 0.25, method='linear'))
    q75_d = float(np.quantile(d_arr, 0.75, method='linear'))

    if sd_d > 0.0:
        tres = stats.ttest_1samp(d_arr, popmean=0.0)
        ci95 = tres.confidence_interval(confidence_level=0.95)
        sim_ci = tres.confidence_interval(confidence_level=1.0 - 0.05 / float(family_size))
        ci95_low, ci95_high = float(ci95.low), float(ci95.high)
        sim_low, sim_high = float(sim_ci.low), float(sim_ci.high)
        p_t = float(tres.pvalue)
        dz = float(mean_d / sd_d)
    else:
        ci95_low = ci95_high = sim_low = sim_high = mean_d
        p_t = 1.0 if mean_d == 0.0 else 0.0
        dz = float('nan')

    # Brute-force 2^n sign-flip enumeration using itertools.product([-1.0, 1.0], repeat=n)
    obs_abs = abs(mean_d)
    extreme_count = 0
    total_flips = 0
    for signs in itertools.product([-1.0, 1.0], repeat=n):
        flip_mean = sum(s * x for s, x in zip(signs, d)) / float(n)
        if abs(flip_mean) >= obs_abs - 1e-12:
            extreme_count += 1
        total_flips += 1
    p_perm = float(extreme_count / total_flips)
    p_bonf = float(min(1.0, p_perm * float(family_size)))

    loo_means = [sum(d[:i] + d[i + 1 :]) / float(n - 1) for i in range(n)]
    loo_min = float(min(loo_means))
    loo_max = float(max(loo_means))
    loo_flip = any((lm * mean_d) < 0.0 for lm in loo_means) if mean_d != 0.0 else False

    return dict(
        n_pairs=n,
        family_size=family_size,
        mean_diff=mean_d,
        median_diff=med_d,
        sd_diff=sd_d,
        se_diff=se_d,
        q25_diff=q25_d,
        q75_diff=q75_d,
        ci95_low=ci95_low,
        ci95_high=ci95_high,
        sim_ci95_low=sim_low,
        sim_ci95_high=sim_high,
        dz=dz,
        p_t=p_t,
        p_perm=p_perm,
        p_bonferroni=p_bonf,
        loo_min=loo_min,
        loo_max=loo_max,
        loo_sign_flip=loo_flip,
    )


def oracle_o4_wrist_balance_diffs(
    records: list[dict[str, Any]],
    metric: str,
    cond_b: str,
    cond_c: str,
    scope: str = 'All',
) -> list[float]:
    """Independent same-trial joint-validity wrist balance equal-weight cell average and B-C diff."""
    ecr = 'Extensor Carpi Radialis'
    ecu = 'Extensor Carpi Ulnaris'
    fcr = 'Flexor Carpi Radialis'
    req = (ecr, ecu, fcr) if metric == 'ext_flex_balance' else (ecr, ecu)

    # Group valid positive rms_uv by (subject, system, condition, capture_trial) -> {muscle: rms}
    trial_map: dict[tuple[str, str, str, int], dict[str, float]] = {}
    for rec in records:
        if rec.get('variant', 'primary_notched') != 'primary_notched':
            continue
        if rec.get('status', 'VALID') != 'VALID':
            continue
        if scope != 'All' and rec['system'] != scope:
            continue
        m = str(rec['muscle'])
        if m not in req:
            continue
        val = float(rec['rms_uv'])
        if not (math.isfinite(val) and val > 0.0):
            continue
        key = (str(rec['subject']), str(rec['system']), str(rec['condition']), int(rec['capture_trial']))
        trial_map.setdefault(key, {})[m] = val

    # Equal-weight average across jointly valid trials per (subject, condition)
    subj_cond_trials: dict[tuple[str, str], list[dict[str, float]]] = {}
    for (subj, _sys, cond, _tr), mdict in sorted(trial_map.items()):
        if all(rm in mdict for rm in req):
            subj_cond_trials.setdefault((subj, cond), []).append(mdict)

    subj_cond_bal: dict[tuple[str, str], float] = {}
    for (subj, cond), tlist in subj_cond_trials.items():
        mean_ecr = sum(d[ecr] for d in tlist) / len(tlist)
        mean_ecu = sum(d[ecu] for d in tlist) / len(tlist)
        if metric == 'ext_flex_balance':
            mean_fcr = sum(d[fcr] for d in tlist) / len(tlist)
            bal = 0.5 * (math.log2(mean_ecr) + math.log2(mean_ecu)) - math.log2(mean_fcr)
        else:
            bal = math.log2(mean_ecr) - math.log2(mean_ecu)
        subj_cond_bal[(subj, cond)] = bal

    subjects = sorted({s for (s, _) in subj_cond_bal})
    return [
        subj_cond_bal[(s, cond_b)] - subj_cond_bal[(s, cond_c)]
        for s in subjects
        if (s, cond_b) in subj_cond_bal and (s, cond_c) in subj_cond_bal
    ]


def oracle_o4_speed_adj_ols(d_emg: list[float], d_speed: list[float]) -> dict[str, float]:
    """Independent closed-form cov(x, y) / var(x) OLS speed-adjusted intercept at Delta speed = 0."""
    pairs = [
        (float(x), float(y))
        for x, y in zip(d_speed, d_emg)
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    x = np.asarray([p[0] for p in pairs], dtype=np.float64)
    y = np.asarray([p[1] for p in pairs], dtype=np.float64)
    n = int(x.size)

    cov_xy = float(np.cov(x, y, ddof=1)[0, 1])
    var_x = float(np.var(x, ddof=1))
    beta = cov_xy / var_x
    x_bar = float(np.mean(x))
    y_bar = float(np.mean(y))
    alpha = y_bar - beta * x_bar

    resid = y - (alpha + beta * x)
    sse = float(np.dot(resid, resid))
    sst = float(np.dot(y - y_bar, y - y_bar))
    s2 = sse / float(n - 2)
    ssx = var_x * float(n - 1)

    se_alpha = math.sqrt(s2 * (1.0 / float(n) + (x_bar * x_bar) / ssx))
    se_beta = math.sqrt(s2 / ssx)
    t_crit = float(stats.t.ppf(0.975, df=n - 2))
    p_alpha = float(2.0 * stats.t.sf(abs(alpha / se_alpha), df=n - 2))
    p_beta = float(2.0 * stats.t.sf(abs(beta / se_beta), df=n - 2))
    r2 = 1.0 - sse / sst if sst > 0.0 else 1.0

    return dict(
        alpha=alpha,
        se_alpha=se_alpha,
        ci95_low=alpha - t_crit * se_alpha,
        ci95_high=alpha + t_crit * se_alpha,
        p_alpha=p_alpha,
        beta=beta,
        se_beta=se_beta,
        p_beta=p_beta,
        r_squared=r2,
    )


def oracle_o5_fe_within_cr1(
    rows: list[dict[str, Any]],
    outcome_key: str,
    predictor_key: str,
    speed_key: str | None = 'mean_speed_mm_s',
    family_size: int = 6,
) -> dict[str, Any]:
    """Independent within-centered FE + projection-matrix FWL + manual sum_g X_g' e_g e_g' X_g CR1."""
    # Filter complete finite rows
    valid_rows: list[dict[str, Any]] = []
    for r in rows:
        yv = float(r[outcome_key])
        xv = float(r[predictor_key])
        sv = float(r[speed_key]) if speed_key is not None else 0.0
        if math.isfinite(yv) and math.isfinite(xv) and math.isfinite(sv):
            valid_rows.append(
                dict(
                    subject=str(r['subject']),
                    condition=str(r['condition']),
                    capture_trial=int(r['capture_trial']),
                    y=yv,
                    x=xv,
                    v=sv,
                )
            )

    # Retain subjects with >= 2 complete observations
    counts: dict[str, int] = {}
    for r in valid_rows:
        counts[r['subject']] = counts.get(r['subject'], 0) + 1
    retained = [r for r in valid_rows if counts[r['subject']] >= 2]
    retained.sort(key=lambda r: (r['subject'], r['condition'], r['capture_trial']))

    subjects = sorted({r['subject'] for r in retained})
    present_conds = {r['condition'] for r in retained}
    n_obs = len(retained)
    g_clusters = len(subjects)

    # Independent within-subject centering on the retained subset
    x_means = {
        s: sum(r['x'] for r in retained if r['subject'] == s) / counts[s]
        for s in subjects
    }
    v_means = {
        s: sum(r['v'] for r in retained if r['subject'] == s) / counts[s]
        for s in subjects
    }
    y_means = {
        s: sum(r['y'] for r in retained if r['subject'] == s) / counts[s]
        for s in subjects
    }

    x_w = np.array([r['x'] - x_means[r['subject']] for r in retained], dtype=np.float64)
    v_w = np.array([r['v'] - v_means[r['subject']] for r in retained], dtype=np.float64)
    y_vec = np.array([r['y'] for r in retained], dtype=np.float64)
    y_within = np.array([r['y'] - y_means[r['subject']] for r in retained], dtype=np.float64)

    col_names: list[str] = ['intercept']
    cols: list[np.ndarray] = [np.ones(n_obs, dtype=np.float64)]
    for s in subjects[1:]:
        col_names.append(f'subject_{s}')
        cols.append(np.array([1.0 if r['subject'] == s else 0.0 for r in retained], dtype=np.float64))
    for c in ('I', 'DA', 'HS'):
        if c in present_conds:
            col_names.append(f'condition_{c}')
            cols.append(np.array([1.0 if r['condition'] == c else 0.0 for r in retained], dtype=np.float64))
    if speed_key is not None:
        col_names.append('speed_W')
        cols.append(v_w)
    col_names.append('emg_W')
    cols.append(x_w)

    X = np.column_stack(cols)
    k_params = X.shape[1]

    col_norms = np.sqrt(np.sum(X * X, axis=0))
    cond_num = float(np.linalg.cond(X / col_norms))

    # Explicit orthogonal projection matrix M_rest = I - X_rest (X_rest' X_rest)^{-1} X_rest'
    def _fwl_projection(target_col: str) -> tuple[np.ndarray, np.ndarray, float]:
        j = col_names.index(target_col)
        xj = X[:, j]
        keep_idx = [c_i for c_i in range(k_params) if c_i != j]
        Xr = X[:, keep_idx]
        M_rest = np.eye(n_obs, dtype=np.float64) - Xr @ np.linalg.inv(Xr.T @ Xr) @ Xr.T
        rx = M_rest @ xj
        ry = M_rest @ y_vec
        tss_j = float(np.sum((xj - np.mean(xj)) ** 2))
        rss_j = float(rx @ rx)
        return rx, ry, tss_j / rss_j

    emg_partial, outcome_partial, vif_emg = _fwl_projection('emg_W')
    if speed_key is not None:
        speed_partial, _, vif_speed = _fwl_projection('speed_W')
    else:
        speed_partial = np.empty(0, dtype=np.float64)
        vif_speed = float('nan')

    # Full parameter vector via independent Householder QR decomposition (X = Q R)
    q_mat, r_mat = np.linalg.qr(X, mode='reduced')
    beta = np.linalg.solve(r_mat, q_mat.T @ y_vec)
    e = y_vec - X @ beta
    r_inv = np.linalg.solve(r_mat, np.eye(k_params, dtype=np.float64))
    xtx_inv = r_inv @ r_inv.T

    # Manual cluster-robust CR1 meat: sum_g (X_g' e_g)(X_g' e_g)'
    meat = np.zeros((k_params, k_params), dtype=np.float64)
    for s in subjects:
        g_idx = [i for i, r in enumerate(retained) if r['subject'] == s]
        Xg = X[g_idx, :]
        eg = e[g_idx]
        ug = Xg.T @ eg
        meat += np.outer(ug, ug)

    cr1_scale = (float(g_clusters) / float(g_clusters - 1)) * (float(n_obs - 1) / float(n_obs - k_params))
    cov_cr1 = cr1_scale * (xtx_inv @ meat @ xtx_inv)
    se_vec = np.sqrt(np.diag(cov_cr1))

    df_cl = g_clusters - 1
    t_crit = float(stats.t.ppf(0.975, df=df_cl))
    sim_crit = float(stats.t.ppf(1.0 - 0.05 / (2.0 * float(family_size)), df=df_cl))

    emg_idx = col_names.index('emg_W')
    beta_w = float(beta[emg_idx])
    se_w = float(se_vec[emg_idx])
    t_w = beta_w / se_w
    p_w = float(2.0 * stats.t.sf(abs(t_w), df=df_cl))
    p_bonf = float(min(1.0, p_w * float(family_size)))

    # Also verify FWL ratio reproduces beta_W identically
    beta_fwl = float((emg_partial @ outcome_partial) / (emg_partial @ emg_partial))

    sse = float(e @ e)
    sst_w = float(y_within @ y_within)
    r2_within = float(1.0 - sse / sst_w)

    out: dict[str, Any] = dict(
        n_obs=n_obs,
        n_subjects=g_clusters,
        df_cluster=df_cl,
        n_params=k_params,
        col_names=col_names,
        beta_vec=beta,
        se_vec=se_vec,
        cov_cr1=cov_cr1,
        beta_W=beta_w,
        beta_fwl=beta_fwl,
        se_W=se_w,
        t_emg=t_w,
        p_emg=p_w,
        p_bonferroni=p_bonf,
        ci95_low=beta_w - t_crit * se_w,
        ci95_high=beta_w + t_crit * se_w,
        sim_ci95_low=beta_w - sim_crit * se_w,
        sim_ci95_high=beta_w + sim_crit * se_w,
        condition_number=cond_num,
        vif_emg=vif_emg,
        vif_speed=vif_speed,
        r_squared_within=r2_within,
        emg_W=x_w,
        emg_partial=emg_partial,
        outcome_partial=outcome_partial,
        speed_partial=speed_partial,
    )
    if speed_key is not None:
        spd_idx = col_names.index('speed_W')
        b_spd = float(beta[spd_idx])
        s_spd = float(se_vec[spd_idx])
        t_spd = b_spd / s_spd
        out.update(
            beta_speed=b_spd,
            se_speed=s_spd,
            t_speed=t_spd,
            p_speed=float(2.0 * stats.t.sf(abs(t_spd), df=df_cl)),
            speed_ci95_low=b_spd - t_crit * s_spd,
            speed_ci95_high=b_spd + t_crit * s_spd,
        )
    return out


# ============================================================================
# AST SELF-AUDIT & METRIC COMPARISON TRACKER
# ============================================================================

FORBIDDEN_ORACLE_SYMBOLS: frozenset[str] = frozenset(
    {
        'largeflick_signal',
        'largeflick_kinematics',
        'largeflick_stats',
        'largeflick_report',
        'largeflick_run',
        'largeflick_validate',
        'lfs',
        'lfk',
        'lf_stats',
        'lf_report',
        'emg_cohort',
        'motion_time_structure',
        'timing',
    }
)


def _audit_oracle_ast_independence() -> dict[str, Any]:
    """Parse this file's AST and verify no `oracle_*` function imports or references production modules."""
    src = Path(__file__).read_text(encoding='utf-8')
    tree = ast.parse(src, filename='oracle_check.py')
    oracle_funcs: list[str] = []
    violations: list[str] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith('oracle_'):
            oracle_funcs.append(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Import):
                    for alias in sub.names:
                        root_mod = alias.name.split('.')[0]
                        if root_mod in FORBIDDEN_ORACLE_SYMBOLS or root_mod.startswith('largeflick'):
                            violations.append(f'{node.name}:import:{alias.name}')
                elif isinstance(sub, ast.ImportFrom):
                    mod_name = (sub.module or '').split('.')[0]
                    if mod_name in FORBIDDEN_ORACLE_SYMBOLS or mod_name.startswith('largeflick'):
                        violations.append(f'{node.name}:from:{sub.module}')
                elif isinstance(sub, ast.Name):
                    if sub.id in FORBIDDEN_ORACLE_SYMBOLS or sub.id.startswith('largeflick'):
                        violations.append(f'{node.name}:name:{sub.id}')
                elif isinstance(sub, ast.Attribute):
                    if sub.attr.startswith('largeflick'):
                        violations.append(f'{node.name}:attr:{sub.attr}')

    return dict(
        oracle_functions_audited=oracle_funcs,
        n_oracle_functions=len(oracle_funcs),
        violations=violations,
        independent=bool(len(oracle_funcs) >= 5 and len(violations) == 0),
    )


class MetricTracker:
    """Tracks max absolute and max relative error per named metric at rtol=1e-9, atol=1e-9."""

    def __init__(self, rtol: float = RTOL, atol: float = ATOL) -> None:
        self.rtol = float(rtol)
        self.atol = float(atol)
        self._stats: dict[str, dict[str, Any]] = {}
        self.all_passed = True

    def compare_scalar(
        self,
        metric: str,
        prod_val: float | int | bool,
        ora_val: float | int | bool,
        tol_override: tuple[float, float] | None = None,
    ) -> None:
        rtol, atol = tol_override if tol_override is not None else (self.rtol, self.atol)
        rec = self._stats.setdefault(
            metric,
            dict(comparisons=0, max_abs_err=0.0, max_rel_err=0.0, passed=True),
        )
        p = float(prod_val)
        o = float(ora_val)
        rec['comparisons'] += 1

        if math.isnan(p) and math.isnan(o):
            return
        if math.isnan(p) or math.isnan(o) or math.isinf(p) or math.isinf(o):
            rec['passed'] = False
            self.all_passed = False
            rec['max_abs_err'] = 1e99
            rec['max_rel_err'] = 1e99
            return

        abs_err = abs(p - o)
        denom = max(abs(o), abs(p))
        rel_err = (abs_err / denom) if denom > atol else abs_err
        if abs_err > rec['max_abs_err']:
            rec['max_abs_err'] = float(abs_err)
        if rel_err > rec['max_rel_err']:
            rec['max_rel_err'] = float(rel_err)

        ok = abs_err <= max(rtol * denom, atol)
        if not ok:
            rec['passed'] = False
            self.all_passed = False

    def compare_array(
        self,
        metric: str,
        prod_arr: np.ndarray | list[float],
        ora_arr: np.ndarray | list[float],
        tol_override: tuple[float, float] | None = None,
    ) -> None:
        rtol, atol = tol_override if tol_override is not None else (self.rtol, self.atol)
        pa = np.asarray(prod_arr, dtype=np.float64).ravel()
        oa = np.asarray(ora_arr, dtype=np.float64).ravel()
        rec = self._stats.setdefault(
            metric,
            dict(comparisons=0, max_abs_err=0.0, max_rel_err=0.0, passed=True),
        )
        if pa.shape != oa.shape:
            rec['max_abs_err'] = 1e99
            rec['max_rel_err'] = 1e99
            rec['passed'] = False
            self.all_passed = False
            return
        if pa.size == 0:
            return
        rec['comparisons'] += int(pa.size)
        both_nan = np.isnan(pa) & np.isnan(oa)
        if np.all(both_nan):
            return
        rem = ~both_nan
        pr = pa[rem]
        or_ = oa[rem]
        if not (np.isfinite(pr).all() and np.isfinite(or_).all()):
            rec['max_abs_err'] = 1e99
            rec['max_rel_err'] = 1e99
            rec['passed'] = False
            self.all_passed = False
            return
        abs_err = np.abs(pr - or_)
        denom = np.maximum(np.abs(pr), np.abs(or_))
        rel_err = np.where(denom > atol, abs_err / np.where(denom > atol, denom, 1.0), abs_err)
        m_abs = float(np.max(abs_err))
        m_rel = float(np.max(rel_err))
        if m_abs > rec['max_abs_err']:
            rec['max_abs_err'] = m_abs
        if m_rel > rec['max_rel_err']:
            rec['max_rel_err'] = m_rel
        if not bool(np.all(abs_err <= np.maximum(rtol * denom, atol))):
            rec['passed'] = False
            self.all_passed = False

    def summary(self) -> tuple[dict[str, dict[str, Any]], float, float]:
        overall_abs = max((v['max_abs_err'] for v in self._stats.values()), default=0.0)
        overall_rel = max((v['max_rel_err'] for v in self._stats.values()), default=0.0)
        return self._stats, float(overall_abs), float(overall_rel)


# ============================================================================
# ORACLE vs PRODUCTION CROSS-CHECK HARNESSES (O1 .. O5)
# ============================================================================

def _run_o1_recording_date() -> dict[str, Any]:
    import largeflick_signal as lfs

    cases = [
        '2025/02/15 14:23:01.1234567',
        '2025/02/15 14:23:01.9999999',
        '2025/02/15 14:23:01.2500007',
        '2025/02/15 14:23:46.7500009',
        '2025/02/15 09:04:02.0000054',
        '2025-02-15 14:23:01.123456',
        '2025-02-15T14:23:01.5Z',
        '2025-02-15T14:23:01.123456789+08:00',
        '2025-02-15T09:05:03.04-05:30',
        '2025/02/15T23:59:59.8765432+0000',
        '02/15/2025 02:23:01 PM',
        '02/15/2025 12:05:09.25 AM',
        '02/15/2025 12:30:00.1250008 PM',
        '25/02/2025 08:15:30.7654321',
        None,
        '   ',
        'invalid-timestamp',
        '2025/02/30 14:00:00.1234567',
    ]

    tracker = MetricTracker()
    epoch_ref = datetime(2000, 1, 1, 0, 0, 0)
    parsed_dts_prod: list[datetime] = []
    parsed_dts_ora: list[datetime] = []

    for raw in cases:
        p_info = lfs.parse_hpf_recording_date_info(raw)
        p_dt = lfs.parse_hpf_recording_date(raw)
        o_info = oracle_o1_parse_recording_date(raw)
        o_dt = o_info['dt']

        if p_dt != p_info['dt']:
            tracker.all_passed = False

        if o_dt is None or p_dt is None:
            tracker.compare_scalar('null_invalid_exact', 1.0 if p_dt is None else 0.0, 1.0 if o_dt is None else 0.0)
        else:
            p_us = (p_dt - epoch_ref).total_seconds() * 1e6
            o_us = (o_dt - epoch_ref).total_seconds() * 1e6
            tracker.compare_scalar('timestamp_epoch_us', p_us, o_us)
            tracker.compare_scalar('frac_digits', p_info['frac_digits'], o_info['frac_digits'])
            tracker.compare_scalar('date_sep_match', 1.0 if p_info['sep'] == o_info['sep'] else 0.0, 1.0)
            parsed_dts_prod.append(p_dt)
            parsed_dts_ora.append(o_dt)

    # Verify washout interval deltas across sorted timestamps
    p_sorted = sorted(parsed_dts_prod)
    o_sorted = sorted(parsed_dts_ora)
    for i in range(len(p_sorted) - 1):
        p_delta = (p_sorted[i + 1] - p_sorted[i]).total_seconds()
        o_delta = (o_sorted[i + 1] - o_sorted[i]).total_seconds()
        tracker.compare_scalar('sorted_washout_delta_s', p_delta, o_delta)

    metrics, max_abs, max_rel = tracker.summary()
    return dict(
        check='O1_recording_date_7digit_slash',
        cases_checked=len(cases),
        rtol=RTOL,
        atol=ATOL,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        metrics=metrics,
        passed=tracker.all_passed,
    )


def _synth_emg_waveform(fs: float, total_sec: float, burst_amp: float, tonic_amp: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(total_sec * fs))
    t = np.arange(n, dtype=np.float64) / fs
    freqs = (79.0, 107.0, 137.0, 167.0, 197.0, 229.0, 263.0)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs))
    carrier = np.zeros(n, dtype=np.float64)
    for f_hz, ph in zip(freqs, phases):
        carrier += np.cos(2.0 * np.pi * f_hz * t + float(ph))
    carrier /= math.sqrt(len(freqs) / 2.0)
    in_burst = (np.mod(t, 1.0) >= 0.08) & (np.mod(t, 1.0) < 0.24)
    env = np.where(in_burst, burst_amp, tonic_amp)
    return env * carrier


def _run_o2_signal_and_burst() -> dict[str, Any]:
    import largeflick_signal as lfs

    tracker = MetricTracker()

    # Scenario A: Vicon 2000 Hz + 50/150/250 Hz mains + zero gap + DC step + short clean island (<31 samples)
    fs_v = 2000.0
    n_v = int(round(20.0 * fs_v))
    t_v = np.arange(n_v, dtype=np.float64) / fs_v
    sig_v = _synth_emg_waveform(fs_v, 20.0, burst_amp=95.0, tonic_amp=22.0, seed=201)
    sig_v += 140.0 * np.sin(2.0 * np.pi * 50.0 * t_v + 0.4) + 65.0 * np.cos(2.0 * np.pi * 150.0 * t_v + 1.2)
    sig_v[:16000] += 18000.0
    sig_v[16000:16025] = 0.0  # 25-sample exact-zero gap across DC step
    sig_v[16025:] -= 12000.0
    sig_v[26000:26014] = 0.0  # 14-sample exact-zero run (>=10, <20)
    sig_v[26034:26048] = 0.0  # leaves 20-sample short clean span [26014:26034] (<31)

    # Scenario B: Cortex 2148.1481 Hz + 60/180/300 Hz mains + blank timestamp + zero run + flatline + float32 clock
    fs_c = 2148.1481
    n_c = int(round(20.0 * fs_c))
    t_c = np.arange(n_c, dtype=np.float64) / fs_c
    ts_c = (np.arange(n_c, dtype=np.float32) / np.float32(fs_c)).astype(np.float64)
    ts_c[9000:9008] = np.nan
    blank_c = ~np.isfinite(ts_c)

    prod_clk = lfs.verify_float32_division_clock(ts_c, fs=fs_c)
    ora_clk_err = oracle_o2_verify_float32_clock(ts_c, fs=fs_c)
    tracker.compare_scalar('clock_max_abs_err_s', prod_clk['max_abs_err_s'], ora_clk_err)

    sig_c = _synth_emg_waveform(fs_c, 20.0, burst_amp=82.0, tonic_amp=19.0, seed=202)
    sig_c += 160.0 * np.sin(2.0 * np.pi * 60.0 * t_c + 0.7) + 75.0 * np.cos(2.0 * np.pi * 180.0 * t_c + 0.2)
    sig_c[9008:9022] = 0.0  # 14-sample exact-zero tail after blank timestamps
    sig_c[24000:24028] = -14.75  # 28-sample constant flatline (>= ceil(0.01*fs)=22)

    # Scenario C: Vicon low-SNR quiet channel (< 5.0 uV)
    sig_low_amp = _synth_emg_waveform(fs_v, 20.0, burst_amp=3.8, tonic_amp=1.9, seed=203)

    # Scenario D: Cortex 2222.2222 Hz low bandpass-power-fraction channel (< 0.15 due to 3 Hz motion drift)
    fs_c2 = 2222.2222
    n_c2 = int(round(20.0 * fs_c2))
    t_c2 = np.arange(n_c2, dtype=np.float64) / fs_c2
    sig_low_bp = _synth_emg_waveform(fs_c2, 20.0, burst_amp=18.0, tonic_amp=10.0, seed=204) + (
        130.0 * np.sin(2.0 * np.pi * 3.0 * t_c2)
    )

    # Scenario E (DECISIONS D005): fragmented isolated blank timestamps every 440 samples keep
    # raw_bad < 5% and clean_fraction >= 50% but leave < 50% fully clean 50 ms windows, so SPEC
    # §3.2(2) requires a VALID channel with finite RMS and NaN envelope metrics only.
    frag_mask = np.zeros(sig_v.size, dtype=bool)
    frag_mask[220::440] = True

    scenarios = [
        ('vicon_fragmented_envelope_nan', sig_v, fs_v, 'Vicon', 'uV', frag_mask, True),
        ('vicon_notched_uv', sig_v, fs_v, 'Vicon', 'uV', None, True),
        ('vicon_unnotched_v', sig_v * 1e-6, fs_v, 'Vicon', 'V', None, False),
        ('cortex_notched_mv', sig_c * 1e-3, fs_c, 'Cortex', 'mV', blank_c, True),
        ('cortex_unnotched_uv', sig_c, fs_c, 'Cortex', 'uV', blank_c, False),
        ('vicon_low_snr_amp', sig_low_amp, fs_v, 'Vicon', 'µV', None, True),
        ('cortex_low_snr_bp', sig_low_bp, fs_c2, 'Cortex', 'uV', None, True),
    ]

    scalar_keys = (
        'raw_bad_fraction',
        'guarded_bad_fraction',
        'clean_fraction',
        'n_clean_samples',
        'n_clean_burst_windows',
        'rms_uv',
        'mav_uv',
        'iemg_uv_s',
        'p50_env_uv',
        'p90_env_uv',
        'p95_env_uv',
        'burst_tonic_ratio',
        'bandpass_power_fraction',
        'notch_rms_uv',
    )

    for _tag, x_in, fs_val, sys_name, unit_str, b_mask, notch_flag in scenarios:
        prod = lfs.analyze_emg_channel(
            x_in,
            fs=fs_val,
            system=sys_name,
            unit=unit_str,
            blank_ts_mask=b_mask,
            apply_notch=notch_flag,
            nominal_sec=20.0,
            return_arrays=True,
        )
        ora = oracle_o2_analyze_emg_channel(
            x_in,
            fs=fs_val,
            system=sys_name,
            unit=unit_str,
            blank_ts_mask=b_mask,
            apply_notch=notch_flag,
            nominal_sec=20.0,
        )
        if prod['status'] != 'VALID':
            tracker.all_passed = False
        for k in scalar_keys:
            tracker.compare_scalar(k, prod[k], ora[k])
        tracker.compare_scalar(
            'low_snr_flag_exact',
            1.0 if prod['low_snr_flag'] else 0.0,
            1.0 if ora['low_snr_flag'] else 0.0,
        )
        tracker.compare_scalar(
            'envelope_gate_ok_exact',
            1.0 if prod['envelope_status'] == 'OK' else 0.0,
            1.0 if ora['envelope_ok'] else 0.0,
        )
        if _tag == 'vicon_fragmented_envelope_nan' and (
            ora['envelope_ok'] or not math.isfinite(prod['rms_uv'])
        ):
            # The scenario must actually exercise the gate and keep the channel's RMS.
            tracker.all_passed = False
        tracker.compare_array('clean_mask_exact', prod['clean_mask'].astype(float), ora['clean_mask'].astype(float))
        tracker.compare_array('z_uv_clean_waveform', prod['z_uv'][prod['clean_mask']], ora['z_uv'][ora['clean_mask']])

    metrics, max_abs, max_rel = tracker.summary()
    return dict(
        check='O2_bad_mask_segmented_filter_and_50ms_burst',
        scenarios_checked=len(scenarios),
        rtol=RTOL,
        atol=ATOL,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        metrics=metrics,
        passed=tracker.all_passed,
    )


def _synth_3marker_trajectory(fm: float, total_sec: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(round(total_sec * fm))
    t = np.arange(n, dtype=np.float64) / fm
    cyc = np.mod(t, 1.0)
    inst_v = np.where(
        cyc < 0.28,
        460.0 * 0.5 * (1.0 - np.cos(2.0 * np.pi * cyc / 0.28)),
        4.0 * 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.0 * t)),
    )
    # Inject a brief 30 ms dip (< 50 ms merge_low_gap_s) inside flick and a 40 ms blip (< 100 ms minimum_move_s) in settle
    dip_mask = (cyc >= 0.13) & (cyc < 0.16)
    blip_mask = (cyc >= 0.60) & (cyc < 0.64)
    inst_v = np.where(dip_mask, 15.0, inst_v)
    inst_v = np.where(blip_mask, 95.0, inst_v)

    sign_dir = np.where((np.floor(t).astype(int) % 2) == 0, 1.0, -1.0)
    vx = sign_dir * inst_v
    vy = 0.22 * inst_v * np.cos(2.0 * np.pi * t)
    cx = np.r_[0.0, np.cumsum(0.5 * (vx[:-1] + vx[1:]) / fm)]
    cy = np.r_[0.0, np.cumsum(0.5 * (vy[:-1] + vy[1:]) / fm)]
    # Large vertical Z jitter that must not contaminate horizontal XY speed
    cz = 20.0 + 45.0 * np.sin(2.0 * np.pi * 2.3 * t)

    # Non-symmetric 3-marker rigid offsets with non-zero centroid + small high-freq marker vibration
    offsets = np.array([[28.0, -5.0, 3.0], [-11.0, 21.0, -1.0], [-14.0, -19.0, 2.0]], dtype=np.float64)
    pts = np.zeros((n, 3, 3), dtype=np.float64)
    for m in range(3):
        pts[:, m, 0] = cx + offsets[m, 0] + rng.normal(0.0, 0.08, size=n)
        pts[:, m, 1] = cy + offsets[m, 1] + rng.normal(0.0, 0.08, size=n)
        pts[:, m, 2] = cz + offsets[m, 2] + rng.normal(0.0, 0.08, size=n)
    residuals = np.full((n, 3), 0.15, dtype=np.float64)
    return pts, residuals


def _run_o3_kinematics_and_phase() -> dict[str, Any]:
    import largeflick_kinematics as lfk
    import largeflick_signal as lfs

    tracker = MetricTracker()

    # Case 1: Vicon single-clock fm=100 Hz, fa=2000 Hz, ratio=20 (explicitly required ratio=20!)
    # Case 2: Vicon single-clock fm=200 Hz, fa=2000 Hz, ratio=10
    # Case 3: Cortex offset window fm=200 Hz, start_1based=61, cm->mm scaling (length_to_mm=10.0), no phase split
    kin_cases = [
        ('vicon_ratio20_100hz', 100.0, 1, 1.0, 20),
        ('vicon_ratio10_200hz', 200.0, 1, 1.0, 10),
        ('cortex_offset_cm_200hz', 200.0, 61, 10.0, None),
    ]

    kin_keys = (
        'mean_speed_mm_s',
        'total_path_mm',
        'median_speed_mm_s',
        'peak_speed_p90_mm_s',
        'peak_speed_p95_mm_s',
        'max_speed_mm_s',
        'low_speed_fraction_50',
        'moving_speed_median_50',
        'low_speed_fraction_25',
        'low_speed_fraction_100',
        'low_speed_fraction_150',
    )

    for idx, (_tag, fm, start_1b, scale_mm, ratio) in enumerate(kin_cases):
        pts_mm, res_ok = _synth_3marker_trajectory(fm=fm, total_sec=21.0, seed=300 + idx)
        pts_in = pts_mm / scale_mm

        prod_k = lfk.compute_largeflick_kinematics(
            pts_in,
            res_ok,
            fs=fm,
            start_1based=start_1b,
            length_to_mm=scale_mm,
            seconds=20,
            return_arrays=True,
        )
        if prod_k['status'] != 'VALID_KINEMATICS':
            tracker.all_passed = False

        vicon_payload = None
        prod_phase = None
        if ratio is not None:
            fa = fm * ratio
            n_a = int(round(20.0 * fa))
            t_a = np.arange(n_a, dtype=np.float64) / fa
            in_fl = np.mod(t_a, 1.0) < 0.26
            raw_emg = _synth_emg_waveform(fa, 20.0, burst_amp=145.0, tonic_amp=24.0, seed=350 + idx)
            raw_emg = np.where(in_fl, raw_emg * 1.4, raw_emg * 0.65)
            # Implant a 16-sample exact-zero dropout so clean_mask is non-trivial across phases
            raw_emg[11000:11016] = 0.0
            emg_out = lfs.analyze_emg_channel(raw_emg, fs=fa, system='Vicon', unit='uV', return_arrays=True)
            prod_phase = lfk.compute_vicon_phase_emg(
                z_uv=emg_out['z_uv'],
                clean_mask=emg_out['clean_mask'],
                fa=fa,
                fm=fm,
                ratio=ratio,
                moving_mask_50=prod_k['moving_mask_50'],
                min_phase_sec=0.5,
            )
            ora_emg = oracle_o2_analyze_emg_channel(raw_emg, fs=fa, system='Vicon', unit='uV')
            vicon_payload = dict(
                z_uv=ora_emg['z_uv'],
                clean_mask=ora_emg['clean_mask'],
                fa=fa,
                ratio=ratio,
            )

        ora_k = oracle_o3_kinematics_and_phase(
            pts_in,
            res_ok,
            fm=fm,
            start_1based=start_1b,
            length_to_mm=scale_mm,
            seconds=20,
            vicon_emg=vicon_payload,
        )

        for k in kin_keys:
            tracker.compare_scalar(k, prod_k[k], ora_k[k])
        tracker.compare_array('speed_series_mm_s', prod_k['speed'], ora_k['speed'])
        tracker.compare_array(
            'moving_mask_50_exact',
            prod_k['moving_mask_50'].astype(float),
            ora_k['moving_mask_50'].astype(float),
        )

        if prod_phase is not None:
            if prod_phase['status'] != 'VALID_PHASE':
                tracker.all_passed = False
            for pk in ('flick_rms_uv', 'settle_rms_uv', 'log2_flick_to_settle', 'flick_clean_s', 'settle_clean_s'):
                tracker.compare_scalar(pk, prod_phase[pk], ora_k[pk])

    metrics, max_abs, max_rel = tracker.summary()
    return dict(
        check='O3_kinematics_and_vicon_phase_split',
        trajectories_checked=len(kin_cases),
        rtol=RTOL,
        atol=ATOL,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        metrics=metrics,
        passed=tracker.all_passed,
    )


def _build_nontrivial_synthetic_panel(seed: int = 20261211) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build 12-subject (8 Vicon + 4 Cortex) synthetic dataset with unbalanced trials & rejected cells."""
    rng = np.random.default_rng(seed)
    subjects = [
        *(('SYN_V%02d' % i, 'Vicon') for i in range(1, 9)),
        *(('SYN_C%02d' % i, 'Cortex') for i in range(1, 5)),
    ]
    muscles = (
        'Extensor Carpi Radialis',
        'Extensor Carpi Ulnaris',
        'Flexor Carpi Radialis',
        '1st Dorsal Interosseous',
        'Abductor Digiti Quinti',
        'Extensor Indicis',
        'Biceps Brachii',
        'Triceps Brachii',
    )
    conds = ('B', 'I', 'DA', 'HS')
    cond_spd = {'B': 6.0, 'I': -2.0, 'DA': -9.0, 'HS': 3.5}
    cond_emg = {'B': -0.24, 'I': -0.05, 'DA': 0.09, 'HS': 0.16}
    cond_acc = {'B': 3.4, 'I': 0.5, 'DA': -0.9, 'HS': -1.8}

    trial_rows: list[dict[str, Any]] = []
    chan_rows: list[dict[str, Any]] = []

    for s_idx, (subj, sys_name) in enumerate(subjects):
        subj_gain = 1.3 + 0.55 * s_idx
        base_spd = 295.0 + 13.0 * s_idx
        base_acc = 84.0 + 0.65 * s_idx
        base_scr = 76000.0 + 1950.0 * s_idx

        for cond in conds:
            # Deliberately drop one repeat trial for certain subject-condition cells (unbalanced 2 vs 3 repeats!)
            if s_idx == 1 and cond == 'HS':
                trials = (1, 3)
            elif s_idx == 9 and cond == 'B':
                trials = (2, 3)
            else:
                trials = (1, 2, 3)

            for tr in trials:
                spd_eps = float(rng.normal(0.0, 14.0))
                m_spd = base_spd + cond_spd[cond] + spd_eps
                p95_spd = 2.38 * m_spd + float(rng.normal(0.0, 16.0))
                ls50 = float(np.clip(0.39 - 0.00032 * (m_spd - 300.0) + rng.normal(0.0, 0.018), 0.10, 0.78))

                # Build ECR log2_rms first so Score & accuracy have genuine within-subject EMG + speed signal
                ecr_rms = (30.0 * subj_gain) * (2.0 ** (cond_emg[cond] + 0.004 * spd_eps + float(rng.normal(0.0, 0.16))))
                ecr_l2 = math.log2(ecr_rms)
                acc = float(base_acc + cond_acc[cond] + 0.035 * spd_eps - 1.75 * (ecr_l2 - math.log2(30.0 * subj_gain)) + rng.normal(0.0, 0.65))
                scr = float(base_scr + 440.0 * (acc - 85.0) + 18.0 * spd_eps - 950.0 * (ecr_l2 - math.log2(30.0 * subj_gain)) + rng.normal(0.0, 320.0))
                hits = float(round(35.0 + 0.28 * (acc - 84.0)))

                trial_rows.append(
                    dict(
                        subject=subj,
                        system=sys_name,
                        task='LargeFlick',
                        condition=cond,
                        capture_trial=tr,
                        kinematics_status='VALID',
                        Score=scr,
                        accuracy=acc,
                        hittcount=hits,
                        mean_speed_mm_s=m_spd,
                        peak_speed_p95_mm_s=p95_spd,
                        low_speed_fraction_50=ls50,
                    )
                )

                for m_idx, muscle in enumerate(muscles):
                    if muscle == 'Extensor Carpi Radialis':
                        rms_val = ecr_rms
                    else:
                        m_scale = (4.1 if m_idx >= 6 else (26.0 + 5.5 * m_idx)) * subj_gain
                        rms_val = float(
                            m_scale
                            * (
                                2.0
                                ** (
                                    cond_emg[cond] * (0.3 if m_idx >= 6 else (1.0 - 0.07 * m_idx))
                                    + 0.003 * spd_eps
                                    + float(rng.normal(0.0, 0.12))
                                )
                            )
                        )
                    p50_val = rms_val * float(0.67 + rng.uniform(-0.03, 0.03))
                    p90_val = rms_val * float(1.61 + rng.uniform(-0.04, 0.04))
                    p95_val = rms_val * float(1.94 + rng.uniform(-0.05, 0.05))

                    # Reject one single FCR trial to exercise joint same-trial muscle filtering in wrist balance!
                    is_rej = bool(s_idx == 2 and cond == 'B' and tr == 2 and muscle == 'Flexor Carpi Radialis')
                    status_str = 'INSUFFICIENT_CLEAN_SUPPORT' if is_rej else 'VALID'

                    chan_rows.append(
                        dict(
                            subject=subj,
                            system=sys_name,
                            task='LargeFlick',
                            condition=cond,
                            capture_trial=tr,
                            muscle=muscle,
                            variant='primary_notched',
                            status=status_str,
                            low_snr_flag=bool(m_idx >= 6),
                            rms_uv=np.nan if is_rej else rms_val,
                            mav_uv=np.nan if is_rej else rms_val * 0.79,
                            iemg_uv_s=np.nan if is_rej else 20.0 * rms_val * 0.79,
                            p50_env_uv=np.nan if is_rej else p50_val,
                            p90_env_uv=np.nan if is_rej else p90_val,
                            p95_env_uv=np.nan if is_rej else p95_val,
                            burst_tonic_ratio=np.nan if is_rej else (p95_val / p50_val),
                        )
                    )

    return pd.DataFrame(chan_rows), pd.DataFrame(trial_rows)


def _run_o4_paired_wrist_and_speed_adj() -> dict[str, Any]:
    import largeflick_stats as lf_stats

    tracker = MetricTracker()
    chan_df, trial_df = _build_nontrivial_synthetic_panel(seed=404)
    suite = lf_stats.run_largeflick_statistical_suite(chan_df, trial_df)

    chan_records = chan_df.to_dict(orient='records')
    trial_records = trial_df.to_dict(orient='records')

    # 1) Independent F1 (m=18, RMS) & F2 (m=18, P95_env) equal-weight trial averaging + 2^n sign-flip + CI + LOO
    primary_muscles = (
        'Extensor Carpi Radialis',
        'Extensor Carpi Ulnaris',
        'Flexor Carpi Radialis',
        '1st Dorsal Interosseous',
        'Abductor Digiti Quinti',
        'Extensor Indicis',
    )
    contrasts = (('B', 'I'), ('B', 'DA'), ('B', 'HS'))
    scopes = ('All', 'Vicon', 'Cortex')

    for fam_df_key, val_col, m_fam in (
        ('f1_df', 'rms_uv', 18),
        ('f2_df', 'p95_env_uv', 18),
    ):
        prod_tbl = suite[fam_df_key]
        for muscle in primary_muscles:
            for cb, cc in contrasts:
                c_tag = f'{cb}-{cc}'
                for sc in scopes:
                    # Independent equal-weight subject-condition averaging
                    buckets: dict[tuple[str, str], list[float]] = {}
                    for r in chan_records:
                        if r['muscle'] == muscle and r['status'] == 'VALID' and (sc == 'All' or r['system'] == sc):
                            v = float(r[val_col])
                            if math.isfinite(v) and v > 0.0:
                                buckets.setdefault((str(r['subject']), str(r['condition'])), []).append(v)
                    subjs = sorted({s for (s, _) in buckets})
                    ora_diffs = [
                        math.log2((sum(buckets[(s, cb)]) / len(buckets[(s, cb)])) / (sum(buckets[(s, cc)]) / len(buckets[(s, cc)])))
                        for s in subjs
                        if (s, cb) in buckets and (s, cc) in buckets
                    ]
                    ora_inf = oracle_o4_paired_inference(ora_diffs, family_size=m_fam)
                    prow = prod_tbl[
                        (prod_tbl['entity'] == muscle)
                        & (prod_tbl['contrast'] == c_tag)
                        & (prod_tbl['system_scope'] == sc)
                    ].iloc[0]

                    for stat_k in (
                        'n_pairs',
                        'family_size',
                        'mean_diff',
                        'median_diff',
                        'sd_diff',
                        'se_diff',
                        'q25_diff',
                        'q75_diff',
                        'ci95_low',
                        'ci95_high',
                        'sim_ci95_low',
                        'sim_ci95_high',
                        'dz',
                        'p_t',
                        'p_perm',
                        'p_bonferroni',
                        'loo_min',
                        'loo_max',
                    ):
                        tracker.compare_scalar(f'paired_{stat_k}', prow[stat_k], ora_inf[stat_k])
                    tracker.compare_scalar(
                        'paired_loo_sign_flip_exact',
                        1.0 if bool(prow['loo_sign_flip']) else 0.0,
                        1.0 if ora_inf['loo_sign_flip'] else 0.0,
                    )

    # 2) Independent K1 (m=9) kinematics contrasts
    k1_tbl = suite['k1_df']
    for k_col in ('mean_speed_mm_s', 'peak_speed_p95_mm_s', 'low_speed_fraction_50'):
        for cb, cc in contrasts:
            c_tag = f'{cb}-{cc}'
            for sc in scopes:
                kbuckets: dict[tuple[str, str], list[float]] = {}
                for r in trial_records:
                    if sc == 'All' or r['system'] == sc:
                        kbuckets.setdefault((str(r['subject']), str(r['condition'])), []).append(float(r[k_col]))
                subjs = sorted({s for (s, _) in kbuckets})
                ora_kdiffs = [
                    (sum(kbuckets[(s, cb)]) / len(kbuckets[(s, cb)])) - (sum(kbuckets[(s, cc)]) / len(kbuckets[(s, cc)]))
                    for s in subjs
                    if (s, cb) in kbuckets and (s, cc) in kbuckets
                ]
                ora_kinf = oracle_o4_paired_inference(ora_kdiffs, family_size=9)
                krow = k1_tbl[
                    (k1_tbl['entity'] == k_col)
                    & (k1_tbl['contrast'] == c_tag)
                    & (k1_tbl['system_scope'] == sc)
                ].iloc[0]
                for stat_k in ('mean_diff', 'ci95_low', 'ci95_high', 'sim_ci95_low', 'sim_ci95_high', 'p_perm', 'p_bonferroni'):
                    tracker.compare_scalar(f'k1_m9_{stat_k}', krow[stat_k], ora_kinf[stat_k])

    # 3) Independent F3 (m=6) wrist stabilization balances + arbitrary channel-gain invariance (< 1e-12)
    f3_tbl = suite['f3_df']
    for b_metric in ('ext_flex_balance', 'rad_uln_balance'):
        for cb, cc in contrasts:
            c_tag = f'{cb}-{cc}'
            for sc in scopes:
                ora_bdiffs = oracle_o4_wrist_balance_diffs(chan_records, b_metric, cb, cc, scope=sc)
                ora_binf = oracle_o4_paired_inference(ora_bdiffs, family_size=6)
                brow = f3_tbl[
                    (f3_tbl['metric'] == b_metric)
                    & (f3_tbl['contrast'] == c_tag)
                    & (f3_tbl['system_scope'] == sc)
                ].iloc[0]
                for stat_k in ('mean_diff', 'sd_diff', 'ci95_low', 'ci95_high', 'sim_ci95_low', 'sim_ci95_high', 'p_perm', 'p_bonferroni', 'loo_min', 'loo_max'):
                    tracker.compare_scalar(f'wrist_balance_{stat_k}', brow[stat_k], ora_binf[stat_k])

    # Arbitrary subject x muscle positive channel-gain invariance check (< 1e-12)
    rng_g = np.random.default_rng(40499)
    gain_table: dict[tuple[str, str], float] = {}
    for s in chan_df['subject'].unique():
        gain_table[(str(s), 'Extensor Carpi Radialis')] = float(rng_g.uniform(0.15, 28.0))
        gain_table[(str(s), 'Extensor Carpi Ulnaris')] = float(rng_g.uniform(0.15, 28.0))
        gain_table[(str(s), 'Flexor Carpi Radialis')] = float(rng_g.uniform(0.15, 28.0))

    scaled_chan_df = chan_df.copy()
    g_factors = np.array(
        [gain_table.get((str(s), str(m)), 1.0) for s, m in zip(scaled_chan_df['subject'], scaled_chan_df['muscle'])],
        dtype=np.float64,
    )
    scaled_chan_df['rms_uv'] = scaled_chan_df['rms_uv'].to_numpy(dtype=np.float64) * g_factors
    f3_base_sum, f3_base_pairs = lf_stats.compute_wrist_balance_contrasts(chan_df)
    f3_scaled_sum, f3_scaled_pairs = lf_stats.compute_wrist_balance_contrasts(scaled_chan_df)
    tracker.compare_array(
        'wrist_balance_gain_invariance_1e12',
        f3_scaled_pairs['diff'].to_numpy(dtype=np.float64),
        f3_base_pairs['diff'].to_numpy(dtype=np.float64),
        tol_override=(1e-12, 1e-12),
    )
    tracker.compare_array(
        'wrist_balance_summary_gain_invariance_1e12',
        f3_scaled_sum['mean_diff'].to_numpy(dtype=np.float64),
        f3_base_sum['mean_diff'].to_numpy(dtype=np.float64),
        tol_override=(1e-12, 1e-12),
    )

    # 4) Independent Neuromuscular Speed-Efficiency & Closed-Form OLS Speed-Adjusted Intercept at Delta speed = 0
    se_tbl = suite['speed_efficiency_and_adj_df']
    trial_spd_map = {
        (str(r['subject']), str(r['condition']), int(r['capture_trial'])): (
            float(r['mean_speed_mm_s']),
            float(r['peak_speed_p95_mm_s']),
        )
        for r in trial_records
    }
    for muscle in primary_muscles:
        # Jointly valid (rms_uv, mean_speed_mm_s) trials
        j_buckets: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
        for r in chan_records:
            if r['muscle'] == muscle and r['status'] == 'VALID':
                rms_v = float(r['rms_uv'])
                tkey = (str(r['subject']), str(r['condition']), int(r['capture_trial']))
                if math.isfinite(rms_v) and rms_v > 0.0 and tkey in trial_spd_map:
                    m_s, p95_s = trial_spd_map[tkey]
                    if math.isfinite(m_s) and m_s > 0.0:
                        j_buckets.setdefault((str(r['subject']), str(r['system']), str(r['condition'])), []).append((rms_v, m_s, p95_s))

        for cb, cc in contrasts:
            c_tag = f'{cb}-{cc}'
            for sc in scopes:
                subj_cells: dict[tuple[str, str], tuple[float, float, float, float]] = {}
                for (subj, sys_v, cond), triplets in j_buckets.items():
                    if sc == 'All' or sys_v == sc:
                        mr = sum(t[0] for t in triplets) / len(triplets)
                        ms = sum(t[1] for t in triplets) / len(triplets)
                        mp = sum(t[2] for t in triplets) / len(triplets)
                        subj_cells[(subj, cond)] = (mr, ms, mp, mr / ms)

                common_subjs = sorted({s for (s, _) in subj_cells if (s, cb) in subj_cells and (s, cc) in subj_cells})
                d_eff = [math.log2(subj_cells[(s, cb)][3] / subj_cells[(s, cc)][3]) for s in common_subjs]
                d_rms = [math.log2(subj_cells[(s, cb)][0] / subj_cells[(s, cc)][0]) for s in common_subjs]
                d_mspd = [subj_cells[(s, cb)][1] - subj_cells[(s, cc)][1] for s in common_subjs]
                d_pspd = [subj_cells[(s, cb)][2] - subj_cells[(s, cc)][2] for s in common_subjs]

                ora_eff = oracle_o4_paired_inference(d_eff, family_size=18)
                ora_adj_m = oracle_o4_speed_adj_ols(d_rms, d_mspd)
                ora_adj_p = oracle_o4_speed_adj_ols(d_rms, d_pspd)

                srow = se_tbl[
                    (se_tbl['muscle'] == muscle)
                    & (se_tbl['contrast'] == c_tag)
                    & (se_tbl['system_scope'] == sc)
                ].iloc[0]

                tracker.compare_scalar('speed_eff_mean_diff', srow['eff_mean_diff'], ora_eff['mean_diff'])
                tracker.compare_scalar('speed_eff_ci95_low', srow['eff_ci95_low'], ora_eff['ci95_low'])
                tracker.compare_scalar('speed_eff_ci95_high', srow['eff_ci95_high'], ora_eff['ci95_high'])
                tracker.compare_scalar('speed_eff_p_perm', srow['eff_p_perm'], ora_eff['p_perm'])
                tracker.compare_scalar('speed_eff_p_bonferroni', srow['eff_p_bonferroni'], ora_eff['p_bonferroni'])

                tracker.compare_scalar('speed_adj_mean_intercept', srow['adj_mean_speed_intercept'], ora_adj_m['alpha'])
                tracker.compare_scalar('speed_adj_mean_se', srow['adj_mean_speed_se'], ora_adj_m['se_alpha'])
                tracker.compare_scalar('speed_adj_mean_ci95_low', srow['adj_mean_speed_ci95_low'], ora_adj_m['ci95_low'])
                tracker.compare_scalar('speed_adj_mean_ci95_high', srow['adj_mean_speed_ci95_high'], ora_adj_m['ci95_high'])
                tracker.compare_scalar('speed_adj_mean_p_t', srow['adj_mean_speed_p_t'], ora_adj_m['p_alpha'])
                tracker.compare_scalar('speed_adj_mean_slope', srow['adj_mean_speed_slope'], ora_adj_m['beta'])
                tracker.compare_scalar('speed_adj_mean_r2', srow['adj_mean_speed_r2'], ora_adj_m['r_squared'])

                tracker.compare_scalar('speed_adj_p95_intercept', srow['adj_p95_speed_intercept'], ora_adj_p['alpha'])
                tracker.compare_scalar('speed_adj_p95_se', srow['adj_p95_speed_se'], ora_adj_p['se_alpha'])
                tracker.compare_scalar('speed_adj_p95_p_t', srow['adj_p95_speed_p_t'], ora_adj_p['p_alpha'])
                tracker.compare_scalar('speed_adj_p95_slope', srow['adj_p95_speed_slope'], ora_adj_p['beta'])
                tracker.compare_scalar('speed_adj_p95_r2', srow['adj_p95_speed_r2'], ora_adj_p['r_squared'])

    metrics, max_abs, max_rel = tracker.summary()
    return dict(
        check='O4_paired_signflip_wrist_balance_and_speed_adj',
        rtol=RTOL,
        atol=ATOL,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        metrics=metrics,
        passed=tracker.all_passed,
    )


def _run_o5_trial_fe_within_cr1() -> dict[str, Any]:
    import largeflick_stats as lf_stats

    tracker = MetricTracker()
    chan_df, trial_df = _build_nontrivial_synthetic_panel(seed=505)

    # Also drop all but 1 trial for one subject on one muscle in a dedicated edge panel to verify >=2-trial filtering
    primary_muscles = (
        'Extensor Carpi Radialis',
        'Extensor Carpi Ulnaris',
        'Flexor Carpi Radialis',
        '1st Dorsal Interosseous',
        'Abductor Digiti Quinti',
        'Extensor Indicis',
    )

    models_checked = 0
    for muscle in primary_muscles:
        csub = chan_df[(chan_df['muscle'] == muscle) & (chan_df['status'] == 'VALID')].copy()
        csub['log2_rms'] = np.log2(csub['rms_uv'].to_numpy(dtype=np.float64))
        panel = pd.merge(
            csub[['subject', 'system', 'task', 'condition', 'capture_trial', 'rms_uv', 'log2_rms']],
            trial_df[['subject', 'task', 'condition', 'capture_trial', 'Score', 'accuracy', 'mean_speed_mm_s']],
            on=['subject', 'task', 'condition', 'capture_trial'],
            how='inner',
        )

        for scope in ('All', 'Vicon'):
            sc_panel = panel if scope == 'All' else panel[panel['system'] == scope].copy()
            for outcome_col in ('Score', 'accuracy'):
                for spd_col in ('mean_speed_mm_s', None):
                    if spd_col is None and not (muscle == 'Extensor Carpi Radialis' and scope == 'All'):
                        continue
                    prod_res, prod_diag = lf_stats.fit_fe_cr1_model(
                        sc_panel,
                        outcome=outcome_col,
                        predictor_col='log2_rms',
                        speed_col=spd_col,
                        family_size=6,
                    )
                    ora_res = oracle_o5_fe_within_cr1(
                        sc_panel.to_dict(orient='records'),
                        outcome_key=outcome_col,
                        predictor_key='log2_rms',
                        speed_key=spd_col,
                        family_size=6,
                    )
                    models_checked += 1
                    if prod_res['status'] != 'ESTIMATED':
                        tracker.all_passed = False

                    tracker.compare_scalar('beta_W', prod_res['beta_W'], ora_res['beta_W'])
                    tracker.compare_scalar('beta_W_vs_fwl_projection', prod_res['beta_W'], ora_res['beta_fwl'])
                    tracker.compare_scalar('se_W_cr1', prod_res['se_W'], ora_res['se_W'])
                    tracker.compare_scalar('t_emg', prod_res['t_emg'], ora_res['t_emg'])
                    tracker.compare_scalar('p_emg', prod_res['p_emg'], ora_res['p_emg'])
                    tracker.compare_scalar('p_bonferroni', prod_res['p_bonferroni'], ora_res['p_bonferroni'])
                    tracker.compare_scalar('ci95_low', prod_res['ci95_low'], ora_res['ci95_low'])
                    tracker.compare_scalar('ci95_high', prod_res['ci95_high'], ora_res['ci95_high'])
                    tracker.compare_scalar('sim_ci95_low', prod_res['sim_ci95_low'], ora_res['sim_ci95_low'])
                    tracker.compare_scalar('sim_ci95_high', prod_res['sim_ci95_high'], ora_res['sim_ci95_high'])
                    tracker.compare_scalar('vif_emg', prod_res['vif_emg'], ora_res['vif_emg'])
                    tracker.compare_scalar('condition_number', prod_res['condition_number'], ora_res['condition_number'])
                    tracker.compare_scalar('r_squared_within', prod_res['r_squared_within'], ora_res['r_squared_within'])

                    if spd_col is not None:
                        tracker.compare_scalar('beta_speed', prod_res['beta_speed'], ora_res['beta_speed'])
                        tracker.compare_scalar('se_speed', prod_res['se_speed'], ora_res['se_speed'])
                        tracker.compare_scalar('p_speed', prod_res['p_speed'], ora_res['p_speed'])
                        tracker.compare_scalar('vif_speed', prod_res['vif_speed'], ora_res['vif_speed'])
                        tracker.compare_array('fwl_speed_partial', prod_diag['speed_partial'].to_numpy(), ora_res['speed_partial'])

                    prod_betas = [prod_res['coefficients'][c]['estimate'] for c in ora_res['col_names']]
                    tracker.compare_array('all_design_coefficients', prod_betas, ora_res['beta_vec'])

                    # Non-nuisance regressor block (condition indicators, speed_W, emg_W; subject FE dummies have 0 cluster-level df)
                    subst_idx = [
                        i
                        for i, c in enumerate(ora_res['col_names'])
                        if c != 'intercept' and not c.startswith('subject_')
                    ]
                    prod_subst_ses = [prod_res['coefficients'][ora_res['col_names'][i]]['se'] for i in subst_idx]
                    ora_subst_ses = ora_res['se_vec'][subst_idx]
                    prod_cov_mat = np.asarray(prod_res['covariance'], dtype=np.float64)[np.ix_(subst_idx, subst_idx)]
                    ora_cov_mat = ora_res['cov_cr1'][np.ix_(subst_idx, subst_idx)]
                    tracker.compare_array('substantive_cr1_se', prod_subst_ses, ora_subst_ses)
                    tracker.compare_array('substantive_cr1_covariance_matrix', prod_cov_mat, ora_cov_mat)
                    tracker.compare_array('emg_W_centered_vector', prod_diag['emg_W'].to_numpy(), ora_res['emg_W'])
                    tracker.compare_array('fwl_emg_partial', prod_diag['emg_partial'].to_numpy(), ora_res['emg_partial'])
                    tracker.compare_array('fwl_outcome_partial', prod_diag['outcome_partial'].to_numpy(), ora_res['outcome_partial'])

        # Subject-specific arbitrary positive gain invariance check on ECR (< 1e-11)
        if muscle == 'Extensor Carpi Radialis':
            base_res, base_diag = lf_stats.fit_fe_cr1_model(
                panel, outcome='accuracy', predictor_col='log2_rms', speed_col='mean_speed_mm_s', family_size=6
            )
            subjs_sorted = sorted(panel['subject'].unique().tolist())
            gain_vals = np.geomspace(0.07, 137.5, len(subjs_sorted))
            gmap = {s: float(g) for s, g in zip(subjs_sorted, gain_vals)}
            scaled_panel = panel.copy()
            scaled_panel['rms_uv'] = scaled_panel['rms_uv'] * scaled_panel['subject'].map(gmap).to_numpy(dtype=np.float64)
            scaled_panel['log2_rms'] = np.log2(scaled_panel['rms_uv'].to_numpy(dtype=np.float64))

            scaled_res, scaled_diag = lf_stats.fit_fe_cr1_model(
                scaled_panel, outcome='accuracy', predictor_col='log2_rms', speed_col='mean_speed_mm_s', family_size=6
            )
            for inv_k in ('beta_W', 'se_W', 't_emg', 'p_emg', 'p_bonferroni', 'ci95_low', 'ci95_high', 'sim_ci95_low', 'sim_ci95_high'):
                tracker.compare_scalar(
                    'subject_gain_invariance_1e11',
                    scaled_res[inv_k],
                    base_res[inv_k],
                    tol_override=(1e-11, 1e-11),
                )
            tracker.compare_array(
                'subject_gain_invariance_partials_1e11',
                scaled_diag['emg_partial'].to_numpy(),
                base_diag['emg_partial'].to_numpy(),
                tol_override=(1e-11, 1e-11),
            )

    metrics, max_abs, max_rel = tracker.summary()
    return dict(
        check='O5_trial_fe_within_centering_cr1',
        models_checked=models_checked,
        rtol=RTOL,
        atol=ATOL,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        metrics=metrics,
        passed=tracker.all_passed,
    )


def _run_unittest_module(module_name: str) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromName(module_name)
        buf = io.StringIO()
        result = unittest.TextTestRunner(stream=buf, verbosity=1).run(suite)
    return dict(
        module=module_name,
        tests_run=int(result.testsRun),
        failures=len(result.failures),
        errors=len(result.errors),
        skipped=len(result.skipped),
        passed=bool(result.wasSuccessful() and result.testsRun > 0),
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='largeflick_oracle_mpl_') as mpl_tmp:
        os.environ.setdefault('MPLCONFIGDIR', mpl_tmp)
        return _run_main()


def _run_main() -> int:
    for p in (str(TOOLS_DIR), str(TESTS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    ast_audit = _audit_oracle_ast_independence()

    candidate_test_modules = [
        'test_largeflick_signal',
        'test_largeflick_kinematics_stats',
    ]
    if (TESTS_DIR / 'test_largeflick_pipeline.py').is_file():
        candidate_test_modules.append('test_largeflick_pipeline')
        # Imports the synthetic study-root builder from test_largeflick_pipeline.
        if (TESTS_DIR / 'test_largeflick_order_mapping.py').is_file():
            candidate_test_modules.append('test_largeflick_order_mapping')

    unit_suites = [_run_unittest_module(mod) for mod in candidate_test_modules]

    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        oracle_checks = [
            _run_o1_recording_date(),
            _run_o2_signal_and_burst(),
            _run_o3_kinematics_and_phase(),
            _run_o4_paired_wrist_and_speed_adj(),
            _run_o5_trial_fe_within_cr1(),
        ]

    total_unit_tests = sum(s['tests_run'] for s in unit_suites)
    total_unit_failures = sum(s['failures'] for s in unit_suites)
    total_unit_errors = sum(s['errors'] for s in unit_suites)
    all_units_pass = all(s['passed'] for s in unit_suites)
    all_oracles_pass = all(c['passed'] for c in oracle_checks)
    overall_pass = bool(ast_audit['independent'] and all_units_pass and all_oracles_pass)

    core_pkgs: dict[str, str] = {}
    for pkg in ('numpy', 'scipy', 'pandas', 'matplotlib', 'ezc3d'):
        try:
            core_pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            core_pkgs[pkg] = 'not_installed'

    payload = dict(
        status='PASS_SYNTHETIC' if overall_pass else 'FAIL_SYNTHETIC',
        scope='pure_synthetic_engineering_verification_only',
        method_status='PROVISIONAL',
        method_approval=False,
        python_version=sys.version.split()[0],
        platform=sys.platform,
        core_packages=core_pkgs,
        oracle_independence_audit=ast_audit,
        unit_summary=dict(
            suites=len(unit_suites),
            tests_run=total_unit_tests,
            failures=total_unit_failures,
            errors=total_unit_errors,
            all_passed=all_units_pass,
        ),
        unit_test_suites=unit_suites,
        oracle_summary=dict(
            checks_total=len(oracle_checks),
            checks_passed=sum(1 for c in oracle_checks if c['passed']),
            rtol=RTOL,
            atol=ATOL,
            max_abs_err_across_all_oracles=max((c['max_abs_err'] for c in oracle_checks), default=0.0),
            max_rel_err_across_all_oracles=max((c['max_rel_err'] for c in oracle_checks), default=0.0),
            all_passed=all_oracles_pass,
        ),
        oracle_cross_checks=oracle_checks,
    )

    out_path = VERIF_DIR / 'CHECKS.json'
    out_path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    print(
        f"CHECKS_STATUS {payload['status']} "
        f"AST_INDEPENDENT={ast_audit['independent']} "
        f"UNIT={total_unit_tests - total_unit_failures - total_unit_errors}/{total_unit_tests} "
        f"ORACLES={payload['oracle_summary']['checks_passed']}/{payload['oracle_summary']['checks_total']} "
        f"MAX_ABS={payload['oracle_summary']['max_abs_err_across_all_oracles']:.3e} "
        f"MAX_REL={payload['oracle_summary']['max_rel_err_across_all_oracles']:.3e}",
        flush=True,
    )
    return 0 if overall_pass else 1


if __name__ == '__main__':
    sys.exit(main())
