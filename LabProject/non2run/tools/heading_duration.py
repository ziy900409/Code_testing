"""Strict 20/150-second heading assembly, without plane/noise-marker requirements."""
import numpy as np

from ellipse_metrics import ellipse_metrics
from filtering import butter_sos, zero_phase
from finger_mr_angle import FILTER
from mouse_frame_dispersion import heading_angles, to_heading_frame
from reproduction_io import ReproductionError
from timing import SampleAxis, integer, interval

ROLES = ('M1', 'M2', 'M3', 'R.M.Finger1')
NATIVE = ('MOS1', 'MOS2', 'MOS3', 'RMD1')


def locate_heading(labels, system):
    if system not in ('Vicon', 'Cortex'):
        raise ReproductionError('UNKNOWN_INSTRUMENT')
    indices = []
    for role, native in zip(ROLES, NATIVE):
        allowed = {role, native} if system == 'Vicon' else {role}
        hits = [i for i, label in enumerate(labels) if label.split(':')[-1] in allowed]
        if len(hits) != 1:
            raise ReproductionError('HEADING_MARKER_MISSING_OR_AMBIGUOUS')
        indices.append(hits[0])
    return indices


def heading_window(points, residuals, fs, start_1based, seconds):
    p, r = np.asarray(points, float), np.asarray(residuals, float)
    if p.ndim != 3 or p.shape[1:] != (4, 3) or r.shape != p.shape[:2]:
        raise ReproductionError('INVALID_HEADING_SHAPE')
    if isinstance(seconds, (bool, np.bool_)) or seconds not in (20, 150):
        raise ReproductionError('UNCONFIRMED_DURATION')
    try:
        start = integer(start_1based) - 1
        lo, hi = interval(SampleAxis(fs, len(p)), start/fs, start/fs + seconds)
    except ValueError as exc:
        raise ReproductionError('INSUFFICIENT_TASK_WINDOW') from exc
    raw, residual = p[lo:hi].copy(), r[lo:hi].copy()
    if not np.isfinite(raw).all() or not np.isfinite(residual).all() or np.any(residual < 0):
        raise ReproductionError('INVALID_OR_OCCLUDED_HEADING_MARKER')
    return dict(raw=raw, residuals=residual, raw_indices=[lo, hi],
                times=np.arange(lo, hi)/fs, fs=float(fs), seconds=seconds)


def analyse_heading_window(window, length_to_mm=1.):
    if (isinstance(length_to_mm, (bool, np.bool_)) or not np.isfinite(length_to_mm)
            or length_to_mm <= 0):
        raise ReproductionError('INVALID_LENGTH_SCALE')
    if window['seconds'] not in (20, 150):
        raise ReproductionError('UNCONFIRMED_DURATION')
    raw = np.asarray(window['raw'], float)
    if (raw.ndim != 3 or raw.shape[1:] != (4, 3) or not np.isfinite(raw).all()
            or len(raw) != window['raw_indices'][1] - window['raw_indices'][0]):
        raise ReproductionError('INVALID_HEADING_WINDOW')
    sos = butter_sos(window['fs'], FILTER['order'], FILTER['cutoff_hz'], 'lowpass')
    filtered = np.empty_like(raw)
    for marker in range(4):
        for coordinate in range(3):
            filtered[:, marker, coordinate] = zero_phase(
                raw[:, marker, coordinate], sos, FILTER['padtype'], FILTER['padlen'])
    # Estimate yaw in native units to preserve the established degeneracy threshold.
    theta = heading_angles(filtered[:, :3, :2])
    relative = (filtered[:, 1] - filtered[:, 3]) * length_to_mm
    xy = to_heading_frame(relative[:, :2], theta)
    area = ellipse_metrics(xy, 5.99, 2.45, 'axes')['area']
    return dict(raw=raw.copy(), filtered=filtered, filter_sos=sos, heading_theta=theta,
                heading_xy=xy, relative_xyz=relative, heading_area=area,
                raw_indices=list(window['raw_indices']), length_to_mm=float(length_to_mm),
                area_factor=5.99, radius_factor=2.45, unit='mm^2')
