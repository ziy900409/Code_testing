"""GridShot 150 s horizontal mouse kinematics covariate (provisional, read-only).

Implements SPEC.md §5:
- Reuses `motion_time_structure.locate_mouse` and `motion_time_structure.marker_speed`
  (equal-weight horizontal XY centroid of M1/M2/M3 or Vicon MOS1/MOS2/MOS3; 2nd-order
  Butterworth low-pass at 10 / 0.802 Hz with SOS zero-phase filtering).
- Computes per-epoch mean horizontal speed, path length, first-30 s median baseline
  normalization (`speed_pct`), OLS slopes (`%/min` and `mm/s/min`), and Theil-Sen slope.
- No study paths, no participant identifiers, and no interpolation across invalid markers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import ezc3d
import numpy as np
from scipy import stats

import motion_time_structure

KINEMATICS_CONFIG: dict[str, Any] = dict(
    filter=dict(order=2, cutoff_hz=10.0 / 0.802, padtype='odd', padlen=9),
    minimum_move_s=0.10,
    merge_low_gap_s=0.05,
)

UNIT_TO_MM: dict[str, float] = {'mm': 1.0, 'cm': 10.0, 'm': 1000.0}


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Exact analytic ordinary least-squares slope for 1D arrays."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if len(x_arr) < 2:
        raise ValueError('INSUFFICIENT_EPOCHS_FOR_SLOPE')
    xc = x_arr - x_arr.mean()
    denom = float(np.dot(xc, xc))
    if denom <= 0.0:
        raise ValueError('ZERO_TIME_VARIANCE')
    return float(np.dot(xc, y_arr - y_arr.mean()) / denom)


def _unavailable_result(
    reason: str,
    fs: float,
    epoch_sec: float,
    total_epochs: int,
) -> dict[str, Any]:
    return dict(
        status='KINEMATICS_UNAVAILABLE',
        reason=str(reason),
        fs_hz=float(fs),
        epoch_sec=float(epoch_sec),
        valid_epochs=0,
        total_epochs=int(total_epochs),
        speed_0_mm_s=None,
        mean_speed_mm_s=None,
        total_path_mm=None,
        slope_speed_pct_min=None,
        theilsen_speed_pct_min=None,
        slope_speed_mm_s_min=None,
        epochs=[],
    )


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


def compute_speed_slope(
    points: np.ndarray,
    residuals: np.ndarray,
    fs: float,
    start_1based: int,
    length_to_mm: float,
    seconds: int = 150,
    epoch_sec: float = 10.0,
) -> dict[str, Any]:
    """Compute epoch-wise horizontal mouse speed and normalized slope (%/min)."""
    if not np.isfinite(epoch_sec) or epoch_sec <= 0.0:
        raise ValueError('INVALID_EPOCH_SECONDS')
    if isinstance(seconds, bool) or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('INVALID_WINDOW_SECONDS')

    n_epochs = int(round(float(seconds) / float(epoch_sec)))
    if n_epochs < 2 or abs(n_epochs * float(epoch_sec) - float(seconds)) > 1e-6:
        raise ValueError('EPOCH_SEC_DOES_NOT_DIVIDE_SECONDS')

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
    except ValueError as exc:
        return _unavailable_result(str(exc), fs, epoch_sec, n_epochs)

    speed = np.asarray(ms['speed'], dtype=float)
    fs_val = float(ms['fs'])
    if len(speed) == 0 or not np.isfinite(speed).all():
        return _unavailable_result('NONFINITE_SPEED_SERIES', fs_val, epoch_sec, n_epochs)

    epochs: list[dict[str, Any]] = []
    for k in range(n_epochs):
        e_lo = int(round(k * epoch_sec * fs_val))
        e_hi = min(len(speed), int(round((k + 1) * epoch_sec * fs_val)))
        if e_hi <= e_lo:
            return _unavailable_result('EMPTY_SPEED_EPOCH', fs_val, epoch_sec, n_epochs)
        seg = speed[e_lo:e_hi]
        t_start_s = float(k * epoch_sec)
        t_stop_s = float((k + 1) * epoch_sec)
        t_mid_min = float(((k + 0.5) * epoch_sec) / 60.0)
        mean_speed_mm_s = float(np.mean(seg))
        path_mm = float(np.sum(seg) / fs_val)
        epochs.append(
            dict(
                epoch_index=int(k),
                t_start_s=t_start_s,
                t_stop_s=t_stop_s,
                t_mid_min=t_mid_min,
                n_samples=int(len(seg)),
                mean_speed_mm_s=mean_speed_mm_s,
                path_mm=path_mm,
            )
        )

    baseline_vals = [
        ep['mean_speed_mm_s']
        for ep in epochs
        if ep['t_stop_s'] <= 30.0 + 1e-6
    ]
    if not baseline_vals:
        return _unavailable_result('NO_BASELINE_EPOCHS', fs_val, epoch_sec, n_epochs)

    speed_0_mm_s = float(np.median(baseline_vals))
    if not np.isfinite(speed_0_mm_s) or speed_0_mm_s <= 0.0:
        return _unavailable_result('NONPOSITIVE_SPEED_BASELINE', fs_val, epoch_sec, n_epochs)

    for ep in epochs:
        ep['speed_pct'] = float(100.0 * (ep['mean_speed_mm_s'] - speed_0_mm_s) / speed_0_mm_s)

    t_mid_min_arr = np.array([ep['t_mid_min'] for ep in epochs], dtype=float)
    speed_pct_arr = np.array([ep['speed_pct'] for ep in epochs], dtype=float)
    speed_raw_arr = np.array([ep['mean_speed_mm_s'] for ep in epochs], dtype=float)

    slope_speed_pct_min = _ols_slope(t_mid_min_arr, speed_pct_arr)
    slope_speed_mm_s_min = _ols_slope(t_mid_min_arr, speed_raw_arr)
    theilsen_speed_pct_min = float(stats.theilslopes(speed_pct_arr, t_mid_min_arr).slope)

    return dict(
        status='VALID',
        reason=None,
        fs_hz=fs_val,
        epoch_sec=float(epoch_sec),
        valid_epochs=int(n_epochs),
        total_epochs=int(n_epochs),
        speed_0_mm_s=speed_0_mm_s,
        mean_speed_mm_s=float(np.mean(speed)),
        total_path_mm=float(np.sum(speed) / fs_val),
        slope_speed_pct_min=float(slope_speed_pct_min),
        theilsen_speed_pct_min=float(theilsen_speed_pct_min),
        slope_speed_mm_s_min=float(slope_speed_mm_s_min),
        epochs=epochs,
    )
