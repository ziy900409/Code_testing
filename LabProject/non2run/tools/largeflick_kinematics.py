"""LargeFlick 20s horizontal mouse kinematics covariates and Vicon phase-split EMG.

Implements SPEC.md §4 (provisional exploratory LargeFlick biomechanics branch):
- Reuses `motion_time_structure.locate_mouse`, `marker_speed`, `segment_speed`, and `summarize`
  (equal-weight horizontal XY centroid of M1/M2/M3 or Vicon MOS1/MOS2/MOS3; single 2nd-order
  Butterworth low-pass at 10.0 / 0.802 Hz with SOS zero-phase filtering, padtype='odd', padlen=9).
- Extracts 20s horizontal speed metrics (mean_speed_mm_s, peak_speed_p95_mm_s,
  low_speed_fraction_50, and multi-threshold descriptions at 25/100/150 mm/s).
- Computes single-clock Vicon C3D ballistic-flick vs terminal-settle phase-split EMG RMS.

No study paths, no participant identifiers, and no interpolation across invalid markers.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import ezc3d
import numpy as np

try:
    import motion_time_structure
except ImportError:  # pragma: no cover - fallback when imported as tools.largeflick_kinematics
    _TOOLS_DIR = str(Path(__file__).resolve().parent)
    if _TOOLS_DIR not in sys.path:
        sys.path.insert(0, _TOOLS_DIR)
    import motion_time_structure


KINEMATICS_CONFIG: dict[str, Any] = dict(
    filter=dict(order=2, cutoff_hz=10.0 / 0.802, padtype='odd', padlen=9),
    minimum_move_s=0.10,
    merge_low_gap_s=0.05,
)
PRIMARY_SPEED_THRESHOLD_MM_S: float = 50.0
EXTRA_SPEED_THRESHOLDS_MM_S: tuple[float, ...] = (25.0, 100.0, 150.0)

UNIT_TO_MM: dict[str, float] = {'mm': 1.0, 'cm': 10.0, 'm': 1000.0}


def read_c3d_mouse_points(c3d_path: str | Path, system: str) -> dict[str, Any]:
    """Read the 3 mouse marker trajectories and residuals from a C3D file (read-only)."""
    c = ezc3d.c3d(str(c3d_path))
    point_params = c['parameters']['POINT']

    labels = [str(lbl).strip() for lbl in point_params['LABELS']['value']]
    for suffix in ('2', '3'):
        key = f'LABELS{suffix}'
        if key in point_params and 'value' in point_params[key]:
            labels.extend(str(lbl).strip() for lbl in point_params[key]['value'])

    fs = float(point_params['RATE']['value'][0])
    unit = str(point_params['UNITS']['value'][0]).strip().lower()
    if unit not in UNIT_TO_MM:
        raise ValueError('UNSUPPORTED_POINT_UNIT')

    mouse_indices = motion_time_structure.locate_mouse(labels, system)
    raw_points = c['data']['points'][:3, mouse_indices, :].transpose(2, 1, 0)
    raw_residuals = c['data']['meta_points']['residuals'][0, mouse_indices, :].T

    points = np.asarray(raw_points, dtype=float).copy()
    residuals = np.asarray(raw_residuals, dtype=float).copy()

    return dict(
        points=points,
        residuals=residuals,
        fs=fs,
        length_to_mm=UNIT_TO_MM[unit],
        unit=unit,
        labels=[labels[i] for i in mouse_indices],
        mouse_indices=list(mouse_indices),
    )


def _unavailable_kinematics(
    reason: str,
    fs: float,
    return_arrays: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = dict(
        status='KINEMATICS_UNAVAILABLE',
        reason=str(reason),
        fs_hz=float(fs) if np.isfinite(fs) else np.nan,
        exposure_s=np.nan,
        mean_speed_mm_s=np.nan,
        total_path_mm=np.nan,
        median_speed_mm_s=np.nan,
        peak_speed_p90_mm_s=np.nan,
        peak_speed_p95_mm_s=np.nan,
        max_speed_mm_s=np.nan,
        low_speed_fraction_50=np.nan,
        moving_speed_median_50=np.nan,
        low_speed_fraction_25=np.nan,
        low_speed_fraction_100=np.nan,
        low_speed_fraction_150=np.nan,
        moving_intervals_50=None,
        low_speed_intervals_50=None,
    )
    if return_arrays:
        out['speed'] = np.empty(0, dtype=np.float64)
        out['moving_mask_50'] = np.empty(0, dtype=bool)
    return out


def compute_largeflick_kinematics(
    points: np.ndarray,
    residuals: np.ndarray,
    fs: float,
    start_1based: int,
    length_to_mm: float,
    seconds: int = 20,
    return_arrays: bool = False,
) -> dict[str, Any]:
    """Compute 20s horizontal mouse speed quantiles and low-speed dwell fractions."""
    try:
        ms = motion_time_structure.marker_speed(
            points,
            residuals,
            fs,
            start_1based,
            seconds,
            length_to_mm,
            KINEMATICS_CONFIG,
        )
        speed = np.asarray(ms['speed'], dtype=np.float64)
        fs_val = float(ms['fs'])
        if speed.size == 0 or not np.isfinite(speed).all():
            raise ValueError('NONFINITE_SPEED_SERIES')

        moving_50 = motion_time_structure.segment_speed(
            speed,
            fs_val,
            PRIMARY_SPEED_THRESHOLD_MM_S,
            KINEMATICS_CONFIG['minimum_move_s'],
            KINEMATICS_CONFIG['merge_low_gap_s'],
        )
        sum_50 = motion_time_structure.summarize(
            speed,
            fs_val,
            PRIMARY_SPEED_THRESHOLD_MM_S,
            KINEMATICS_CONFIG,
        )
        extra_fracs = {
            int(round(thr)): float(
                motion_time_structure.summarize(speed, fs_val, thr, KINEMATICS_CONFIG)['low_speed_fraction']
            )
            for thr in EXTRA_SPEED_THRESHOLDS_MM_S
        }
    except ValueError as exc:
        return _unavailable_kinematics(str(exc), fs, return_arrays=return_arrays)

    q50, q90, q95 = [
        float(q) for q in np.quantile(speed, [0.50, 0.90, 0.95], method='linear')
    ]
    mov_med = sum_50['moving_speed_median']

    out: dict[str, Any] = dict(
        status='VALID_KINEMATICS',
        reason='OK',
        fs_hz=fs_val,
        exposure_s=float(ms['exposure_s']),
        mean_speed_mm_s=float(np.mean(speed)),
        total_path_mm=float(np.sum(speed) / fs_val),
        median_speed_mm_s=q50,
        peak_speed_p90_mm_s=q90,
        peak_speed_p95_mm_s=q95,
        max_speed_mm_s=float(np.max(speed)),
        low_speed_fraction_50=float(sum_50['low_speed_fraction']),
        moving_speed_median_50=float(mov_med) if mov_med is not None else np.nan,
        low_speed_fraction_25=extra_fracs[25],
        low_speed_fraction_100=extra_fracs[100],
        low_speed_fraction_150=extra_fracs[150],
        moving_intervals_50=int(sum_50['moving_intervals']),
        low_speed_intervals_50=int(sum_50['low_speed_intervals']),
    )
    if return_arrays:
        out['speed'] = speed
        out['moving_mask_50'] = np.asarray(moving_50, dtype=bool)
    return out


def compute_vicon_phase_emg(
    z_uv: np.ndarray | list[float],
    clean_mask: np.ndarray | list[bool],
    fa: float,
    fm: float,
    ratio: int | float,
    moving_mask_50: np.ndarray | list[bool],
    min_phase_sec: float = 0.5,
) -> dict[str, Any]:
    """Split single-clock Vicon clean sEMG into ballistic flick vs low-speed settle phases."""
    if (
        not np.isfinite([fa, fm, ratio, min_phase_sec]).all()
        or fa <= 0.0
        or fm <= 0.0
        or min_phase_sec <= 0.0
    ):
        raise ValueError('INVALID_PHASE_CLOCK_PARAMETERS')

    ratio_int = int(round(float(ratio)))
    if (
        ratio_int < 1
        or not np.isclose(float(ratio), float(ratio_int), rtol=0.0, atol=1e-6)
        or not np.isclose(float(fa), float(fm) * ratio_int, rtol=1e-6, atol=0.0)
    ):
        raise ValueError('VICON_CLOCK_RATIO_MISMATCH')

    z_arr = np.asarray(z_uv, dtype=np.float64)
    c_arr = np.asarray(clean_mask, dtype=bool)
    m_arr = np.asarray(moving_mask_50, dtype=bool)
    if z_arr.ndim != 1 or c_arr.ndim != 1 or m_arr.ndim != 1:
        raise ValueError('PHASE_ARRAY_NDIM_MISMATCH')
    if len(c_arr) != len(z_arr) or len(m_arr) == 0 or len(m_arr) * ratio_int > len(z_arr):
        raise ValueError('PHASE_ARRAY_LENGTH_MISMATCH')

    moving_analog = np.repeat(m_arr, ratio_int)
    n_cov = len(moving_analog)
    flick_mask = c_arr[:n_cov] & moving_analog
    settle_mask = c_arr[:n_cov] & (~moving_analog)

    n_flick = int(np.sum(flick_mask))
    n_settle = int(np.sum(settle_mask))
    flick_clean_s = float(n_flick / float(fa))
    settle_clean_s = float(n_settle / float(fa))
    min_samples = int(round(min_phase_sec * float(fa)))

    if n_flick < min_samples or n_settle < min_samples:
        return dict(
            status='INSUFFICIENT_PHASE_SUPPORT',
            reason='PHASE_CLEAN_DURATION_BELOW_MIN',
            flick_rms_uv=np.nan,
            settle_rms_uv=np.nan,
            log2_flick_to_settle=np.nan,
            flick_clean_s=flick_clean_s,
            settle_clean_s=settle_clean_s,
        )

    z_flick = z_arr[:n_cov][flick_mask]
    z_settle = z_arr[:n_cov][settle_mask]
    flick_rms_uv = float(np.sqrt(np.mean(z_flick * z_flick)))
    settle_rms_uv = float(np.sqrt(np.mean(z_settle * z_settle)))
    if (
        not np.isfinite(flick_rms_uv)
        or not np.isfinite(settle_rms_uv)
        or flick_rms_uv <= 0.0
        or settle_rms_uv <= 0.0
    ):
        return dict(
            status='INSUFFICIENT_PHASE_SUPPORT',
            reason='NONPOSITIVE_PHASE_RMS',
            flick_rms_uv=np.nan,
            settle_rms_uv=np.nan,
            log2_flick_to_settle=np.nan,
            flick_clean_s=flick_clean_s,
            settle_clean_s=settle_clean_s,
        )

    log2_flick_to_settle = float(np.log2(flick_rms_uv / settle_rms_uv))
    return dict(
        status='VALID_PHASE',
        reason='OK',
        flick_rms_uv=flick_rms_uv,
        settle_rms_uv=settle_rms_uv,
        log2_flick_to_settle=log2_flick_to_settle,
        flick_clean_s=flick_clean_s,
        settle_clean_s=settle_clean_s,
    )
