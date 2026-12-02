"""Strict four-point M–R integration; no historical driver or study defaults for identity."""
import numpy as np

from filtering import butter_sos, zero_phase
from kinematic_angles import angle_between
from reproduction_io import ReproductionError
from timing import SampleAxis, integer, interval

ROLES = ('R.M.Finger1', 'R.M.Finger2', 'R.R.Finger1', 'R.R.Finger2')
NATIVE = ('RMD1', 'RMD2', 'RRG1', 'RRG2')
FILTER = dict(order=2, cutoff_hz=10/.802, padtype='odd', padlen=9)


def locate_four(labels, system):
    if system not in ('Vicon', 'Cortex'):
        raise ReproductionError('UNKNOWN_INSTRUMENT')
    found = []
    for role, native in zip(ROLES, NATIVE):
        allowed = {role, native} if system == 'Vicon' else {role}
        hits = [i for i,label in enumerate(labels) if label.split(':')[-1] in allowed]
        if len(hits) != 1:
            raise ReproductionError('FINGER_MARKER_MISSING_OR_AMBIGUOUS')
        found.append(hits[0])
    if len(set(found)) != 4:
        raise ReproductionError('FINGER_ROLE_COLLISION')
    return found


def window_four(points, residuals, fs, start_1based, roles, source_ids, expected_source, sample_indices):
    points, residuals = np.asarray(points, dtype=float), np.asarray(residuals, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (4,3) or residuals.shape != points.shape[:2]:
        raise ReproductionError('INVALID_FOUR_MARKER_SHAPE')
    if tuple(roles) != ROLES:
        raise ReproductionError('FINGER_ROLE_ORDER_MISMATCH')
    if not expected_source or list(source_ids) != [expected_source]*4:
        raise ReproductionError('CROSS_SOURCE_MARKERS_REJECTED')
    samples = np.asarray(sample_indices)
    if samples.shape != points.shape[:2] or not np.array_equal(samples, np.repeat(np.arange(len(points))[:,None],4,axis=1)):
        raise ReproductionError('RAW_SAMPLE_ALIGNMENT_MISMATCH')
    start = integer(start_1based)-1
    lo, hi = interval(SampleAxis(fs, len(points)), start/fs, start/fs+20)
    raw, residual = points[lo:hi].copy(), residuals[lo:hi].copy()
    if not np.isfinite(raw).all() or not np.isfinite(residual).all() or np.any(residual < 0):
        raise ReproductionError('INVALID_FINGER_IN_WINDOW')
    for a,b in ((0,1),(2,3)):
        if np.any(np.linalg.norm(raw[:,b]-raw[:,a],axis=1) <= 0):
            raise ReproductionError('ZERO_RAW_FINGER_VECTOR')
    return dict(raw=raw, residuals=residual, raw_indices=[lo,hi], fs=float(fs), seconds=20,
                times=np.arange(lo,hi)/fs, source_sha256=expected_source, roles=list(ROLES))


def analyse_four(window, filter_config):
    if filter_config != FILTER or window['seconds'] != 20 or tuple(window['roles']) != ROLES:
        raise ReproductionError('FROZEN_ANGLE_PROTOCOL_MISMATCH')
    raw = np.array(window['raw'], dtype=float, copy=True)
    sos = butter_sos(window['fs'], filter_config['order'], filter_config['cutoff_hz'], 'lowpass')
    filtered = np.empty_like(raw)
    for marker in range(4):
        for coordinate in range(3):
            filtered[:,marker,coordinate] = zero_phase(raw[:,marker,coordinate], sos, filter_config['padtype'], filter_config['padlen'])
    u = filtered[:,1]-filtered[:,0]
    v = filtered[:,3]-filtered[:,2]
    angles = angle_between(u, v)
    if not np.isfinite(angles).all() or np.any((angles < 0) | (angles > 180)):
        raise ReproductionError('ANGLE_OUTSIDE_MATHEMATICAL_DOMAIN')
    return dict(raw=raw, filtered=filtered, u=u, v=v, angles=angles, sos=sos,
                mean_angle=float(np.mean(angles)), sd_angle=float(np.std(angles,ddof=0)))

