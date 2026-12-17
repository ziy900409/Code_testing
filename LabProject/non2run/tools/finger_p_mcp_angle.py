"""Strict right little-finger MCP angle (SmallFlick); mirrors the verified M–R four-marker unit.

Researcher-confirmed definition (frozen):
  P1 = R.P.Finger1 (little-finger MCP), P2 = R.P.Finger2 (next little-finger joint),
  W  = midpoint(R.Wrist.Uln, R.Wrist.Rad) as the metacarpal-direction proxy.
  a = P1 - W (metacarpal proxy), b = P2 - P1 (proximal phalanx).
  theta_MCP = angle_between(a, b) in degrees [0, 180]; 0 = phalanx continues straight
  along the wrist-mid -> MCP line.  Unsigned 3D: mixes flexion and ab/adduction.
  included = 180 - theta_MCP equals historical LittleFinger = included_angle(P2, P1, wrist_mid);
  stored only for comparison.
No historical driver, no study defaults, no filling/interpolation/trimming.
"""
import numpy as np

from filtering import butter_sos, zero_phase
from kinematic_angles import angle_between
from reproduction_io import ReproductionError
from timing import SampleAxis, integer, interval

ROLES = ('R.P.Finger1', 'R.P.Finger2', 'R.Wrist.Uln', 'R.Wrist.Rad')
NATIVE = ('RLT1', 'RLT2', 'RUS', 'RRS')
FILTER = dict(order=2, cutoff_hz=10/.802, padtype='odd', padlen=9)
SECONDS = 20
DEFINITION = ('theta_MCP = angle_between(a, b), a = P1 - W, b = P2 - P1; P1 = R.P.Finger1, '
              'P2 = R.P.Finger2, W = (R.Wrist.Uln + R.Wrist.Rad)/2; unsigned 3D angle in [0,180] deg; '
              '0 deg = proximal phalanx continues along wrist-mid->MCP line. included = 180 - theta_MCP '
              '(= historical LittleFinger included_angle(P2, P1, wrist_mid)), comparison only.')


def locate_four(labels, system):
    if system not in ('Vicon', 'Cortex'):
        raise ReproductionError('UNKNOWN_INSTRUMENT')
    found = []
    for role, native in zip(ROLES, NATIVE):
        allowed = {role, native} if system == 'Vicon' else {role}
        hits = [i for i, label in enumerate(labels) if label.split(':')[-1] in allowed]
        if len(hits) != 1:
            raise ReproductionError('PMCP_MARKER_MISSING_OR_AMBIGUOUS')
        found.append(hits[0])
    if len(set(found)) != 4:
        raise ReproductionError('PMCP_ROLE_COLLISION')
    return found


def vectors(points):
    """points: (n, 4, 3) in ROLES order -> (W, a, b)."""
    points = np.asarray(points, dtype=float)
    w = (points[:, 2] + points[:, 3]) / 2
    return w, points[:, 0] - w, points[:, 1] - points[:, 0]


def invalid_mask(points, residuals):
    """Per-sample, per-role invalidity: any nonfinite coordinate, nonfinite or negative residual."""
    points, residuals = np.asarray(points, dtype=float), np.asarray(residuals, dtype=float)
    return ~np.isfinite(points).all(axis=2) | ~np.isfinite(residuals) | (residuals < 0)


def window_four(points, residuals, fs, start_1based, roles, source_ids, expected_source, sample_indices):
    points, residuals = np.asarray(points, dtype=float), np.asarray(residuals, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (4, 3) or residuals.shape != points.shape[:2]:
        raise ReproductionError('INVALID_FOUR_MARKER_SHAPE')
    if tuple(roles) != ROLES:
        raise ReproductionError('PMCP_ROLE_ORDER_MISMATCH')
    if not expected_source or list(source_ids) != [expected_source]*4:
        raise ReproductionError('CROSS_SOURCE_MARKERS_REJECTED')
    samples = np.asarray(sample_indices)
    if samples.shape != points.shape[:2] or not np.array_equal(samples, np.repeat(np.arange(len(points))[:, None], 4, axis=1)):
        raise ReproductionError('RAW_SAMPLE_ALIGNMENT_MISMATCH')
    start = integer(start_1based)-1
    lo, hi = interval(SampleAxis(fs, len(points)), start/fs, start/fs+SECONDS)
    raw, residual = points[lo:hi].copy(), residuals[lo:hi].copy()
    if invalid_mask(raw, residual).any():
        raise ReproductionError('INVALID_PMCP_MARKER_IN_WINDOW')
    _, a, b = vectors(raw)
    if np.any(np.linalg.norm(a, axis=1) <= 0) or np.any(np.linalg.norm(b, axis=1) <= 0):
        raise ReproductionError('ZERO_RAW_PMCP_VECTOR')
    return dict(raw=raw, residuals=residual, raw_indices=[lo, hi], fs=float(fs), seconds=SECONDS,
                times=np.arange(lo, hi)/fs, source_sha256=expected_source, roles=list(ROLES))


def analyse_four(window, filter_config):
    if filter_config != FILTER or window['seconds'] != SECONDS or tuple(window['roles']) != ROLES:
        raise ReproductionError('FROZEN_ANGLE_PROTOCOL_MISMATCH')
    raw = np.array(window['raw'], dtype=float, copy=True)
    sos = butter_sos(window['fs'], filter_config['order'], filter_config['cutoff_hz'], 'lowpass')
    filtered = np.empty_like(raw)
    for marker in range(4):
        for coordinate in range(3):
            filtered[:, marker, coordinate] = zero_phase(raw[:, marker, coordinate], sos,
                                                         filter_config['padtype'], filter_config['padlen'])
    w, a, b = vectors(filtered)
    angles = angle_between(a, b)
    if not np.isfinite(angles).all() or np.any((angles < 0) | (angles > 180)):
        raise ReproductionError('ANGLE_OUTSIDE_MATHEMATICAL_DOMAIN')
    included = 180 - angles
    la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    return dict(raw=raw, filtered=filtered, w=w, a=a, b=b, angles=angles, included=included, sos=sos,
                mean_angle=float(np.mean(angles)), sd_angle=float(np.std(angles, ddof=0)),
                mean_included=float(np.mean(included)),
                min_angle=float(np.min(angles)), max_angle=float(np.max(angles)),
                median_len_a=float(np.median(la)), median_len_b=float(np.median(lb)))
