"""Mouse-following coordinate diagnostics for the 20-second dispersion window.

Diagnostic only: the formal metric stays the global XY ellipse of (M2 - Finger).
Point order everywhere: M1, M2, M3, Finger.
"""
import numpy as np

from ellipse_metrics import ellipse_metrics
from filtering import butter_sos, zero_phase
from reproduction_io import ReproductionError
from task_dispersion import ellipse_geometry
from timing import SampleAxis, integer, interval

MARKERS = ('M1', 'M2', 'M3', 'R.M.Finger1')


def cluster_window(points, residuals, fs, start_1based, seconds):
    points, residuals = np.asarray(points, dtype=float), np.asarray(residuals, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (4, 3) or residuals.shape != points.shape[:2]:
        raise ReproductionError('INVALID_CLUSTER_SHAPE')
    if isinstance(seconds, bool) or seconds != 20:
        raise ReproductionError('EXPLICIT_TWENTY_SECOND_WINDOW_REQUIRED')
    start = integer(start_1based) - 1
    lo, hi = interval(SampleAxis(fs, len(points)), start / fs, start / fs + seconds)
    raw, residual = points[lo:hi].copy(), residuals[lo:hi].copy()
    if not np.isfinite(raw).all() or not np.isfinite(residual).all() or np.any(residual < 0):
        raise ReproductionError('INVALID_OR_OCCLUDED_MARKER_IN_WINDOW')
    return dict(raw=raw, residuals=residual, raw_indices=[lo, hi],
                times=np.arange(lo, hi) / fs, fs=float(fs), seconds=seconds)


def heading_angles(mouse_xy):
    """Unwrapped yaw (rad) of each frame relative to frame 0 by 2-D least-squares rotation."""
    mouse_xy = np.asarray(mouse_xy, dtype=float)
    if mouse_xy.ndim != 3 or mouse_xy.shape[1] < 2 or mouse_xy.shape[2] != 2 or not np.isfinite(mouse_xy).all():
        raise ReproductionError('INVALID_HEADING_INPUT')
    centered = mouse_xy - mouse_xy.mean(axis=1, keepdims=True)
    ref = centered[0]
    cross = np.sum(ref[:, 0] * centered[:, :, 1] - ref[:, 1] * centered[:, :, 0], axis=1)
    dot = np.sum(ref[:, 0] * centered[:, :, 0] + ref[:, 1] * centered[:, :, 1], axis=1)
    scale = np.sum(ref ** 2)
    if scale <= 1e-12 or np.any(np.hypot(cross, dot) <= 1e-9 * scale):
        raise ReproductionError('DEGENERATE_HEADING')
    return np.unwrap(np.arctan2(cross, dot))


def to_heading_frame(xy, theta):
    xy, theta = np.asarray(xy, dtype=float), np.asarray(theta, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or theta.shape != (len(xy),):
        raise ReproductionError('INVALID_HEADING_ROTATION_INPUT')
    c, s = np.cos(theta), np.sin(theta)
    return np.column_stack([c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1]])


def plane_frame(m1, m2, m3, vector):
    """Per-frame cluster_basis (origin M1, first axis M2-M1, normal (M2-M1)x(M3-M1)) applied to vector."""
    arrays = [np.asarray(p, dtype=float) for p in (m1, m2, m3, vector)]
    if any(p.ndim != 2 or p.shape[1] != 3 or p.shape != arrays[0].shape or not np.isfinite(p).all() for p in arrays):
        raise ReproductionError('INVALID_PLANE_FRAME_INPUT')
    m1, m2, m3, vector = arrays
    v1, other = m2 - m1, m3 - m1
    n1, n2 = np.linalg.norm(v1, axis=1), np.linalg.norm(other, axis=1)
    if np.any(n1 <= 0) or np.any(n2 <= 0):
        raise ReproductionError('COINCIDENT_MOUSE_MARKERS')
    v1, other = v1 / n1[:, None], other / n2[:, None]
    v2 = np.cross(v1, other)
    n = np.linalg.norm(v2, axis=1)
    if np.any(n <= 1e-12):
        raise ReproductionError('DEGENERATE_MOUSE_PLANE')
    v2 = v2 / n[:, None]
    v3 = np.cross(v1, v2)
    basis = np.stack([v1, v2, v3], axis=1)
    return np.einsum('nij,nj->ni', basis, vector), v2


def analyse_mouse_frames(window, fs, filter_config, ellipse_config):
    if fs != window['fs'] or window['seconds'] != 20:
        raise ReproductionError('WINDOW_CLOCK_MISMATCH')
    raw = np.array(window['raw'], dtype=float, copy=True)
    f = filter_config
    sos = butter_sos(fs, f['order'], f['cutoff_hz'], 'lowpass')
    filtered = np.empty_like(raw)
    for marker in range(4):
        for coordinate in range(3):
            filtered[:, marker, coordinate] = zero_phase(raw[:, marker, coordinate], sos, f['padtype'], f['padlen'])
    relative = filtered[:, 1, :] - filtered[:, 3, :]
    global_xy = relative[:, :2]
    theta = heading_angles(filtered[:, :3, :2])
    heading_xy = to_heading_frame(global_xy, theta)
    local, normal = plane_frame(filtered[:, 0], filtered[:, 1], filtered[:, 2], relative)
    plane_xy = local[:, [0, 2]]
    a, r = ellipse_config['area_factor'], ellipse_config['radius_factor']
    areas = {name: ellipse_metrics(xy, a, r, 'axes')['area']
             for name, xy in (('global', global_xy), ('heading', heading_xy), ('plane', plane_xy))}
    return dict(raw=raw, filtered=filtered, relative_xyz=relative, filter_sos=sos,
                global_xy=global_xy, heading_xy=heading_xy, plane_xyz=local, plane_xy=plane_xy,
                heading_theta=theta, plane_normal=normal, plane_normal_abs_z=np.abs(normal[:, 2]),
                global_area=areas['global'], heading_area=areas['heading'], plane_area=areas['plane'],
                global_geometry=ellipse_geometry(global_xy, r), heading_geometry=ellipse_geometry(heading_xy, r),
                plane_geometry=ellipse_geometry(plane_xy, r))
