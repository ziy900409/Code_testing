"""Provisional marker-cluster centroid speed; no cursor/sensor/event claims."""
import math
import numpy as np
import pandas as pd
from scipy import signal

from timing import SampleAxis, integer, interval
from performance_motion import fit_association


def locate_mouse(labels, system):
    if system not in ('Vicon', 'Cortex'):
        raise ValueError('UNKNOWN_SYSTEM')
    indices = []
    for k in range(1, 4):
        allowed = {f'M{k}', f'MOS{k}'} if system == 'Vicon' else {f'M{k}'}
        hits = [i for i, label in enumerate(labels) if label.split(':')[-1] in allowed]
        if len(hits) != 1:
            raise ValueError('MOUSE_MARKER_MISSING_OR_AMBIGUOUS')
        indices.append(hits[0])
    return indices


def marker_speed(points, residuals, fs, start_1based, seconds, length_to_mm, config):
    p, r = np.asarray(points, float), np.asarray(residuals, float)
    if p.ndim != 3 or p.shape[1:] != (3, 3) or r.shape != p.shape[:2]:
        raise ValueError('INVALID_MOUSE_SHAPE')
    if isinstance(seconds, bool) or seconds not in (20, 150):
        raise ValueError('UNCONFIRMED_DURATION')
    if not np.isfinite(length_to_mm) or length_to_mm <= 0:
        raise ValueError('INVALID_LENGTH_SCALE')
    start = integer(start_1based)-1
    lo, hi = interval(SampleAxis(fs, len(p)), start/fs, start/fs+seconds)
    raw, residual = p[lo:hi].copy(), r[lo:hi].copy()
    if not np.isfinite(raw).all() or not np.isfinite(residual).all() or np.any(residual < 0):
        raise ValueError('INVALID_MOUSE_MARKER_IN_WINDOW')
    f = config['filter']
    if f['cutoff_hz'] >= fs/2 or len(raw) <= f['padlen']:
        raise ValueError('FILTER_NOT_SUPPORTED_BY_FS_OR_LENGTH')
    sos = signal.butter(f['order'], f['cutoff_hz'], fs=fs, output='sos')
    # One filter application to raw positions. No previously filtered input is used.
    filtered = signal.sosfiltfilt(sos, raw*length_to_mm, axis=0,
                                 padtype=f['padtype'], padlen=f['padlen'])
    centroid = filtered[:, :, :2].mean(axis=1)
    speed = np.linalg.norm(np.diff(centroid, axis=0), axis=1)*fs
    return dict(speed=speed, centroid_xy_mm=centroid, filtered_mm=filtered,
        raw_indices=[lo, hi], interval_indices=[lo, hi-1], exposure_s=len(speed)/fs,
        analysis_seconds=seconds, unsampled_tail_s=1/fs,
        coverage_fraction=len(speed)/(hi-lo), fs=fs,
        minimum_move_samples=math.ceil(config['minimum_move_s']*fs-1e-10), filter_sos=sos)


def runs(mask):
    mask = np.asarray(mask, bool)
    edges = np.r_[0, np.flatnonzero(mask[1:] != mask[:-1])+1, len(mask)]
    return [(int(a), int(b), bool(mask[a])) for a, b in zip(edges[:-1], edges[1:])]


def segment_speed(speed, fs, threshold, minimum, gap):
    s = np.asarray(speed, float)
    if (s.ndim != 1 or len(s) == 0 or not np.isfinite(s).all() or np.any(s < 0)
            or not np.isfinite([fs, threshold, minimum, gap]).all()
            or fs <= 0 or threshold < 0 or minimum < 0 or gap < 0):
        raise ValueError('INVALID_SEGMENT_PARAMETERS')
    moving = s > threshold
    for a, b, state in runs(moving):
        if not state and a > 0 and b < len(s) and (b-a)/fs < gap-1e-12:
            moving[a:b] = True
    for a, b, state in runs(moving):
        if state and (b-a)/fs < minimum-1e-12:
            moving[a:b] = False
    return moving


def summarize(speed, fs, threshold, config, offset=0):
    s = np.asarray(speed, float)
    moving = segment_speed(s, fs, threshold, config['minimum_move_s'], config['merge_low_gap_s'])
    segments = [dict(state='moving' if state else 'low_speed',
        raw_interval=[offset+a, offset+b], time_interval_s=[(offset+a)/fs, (offset+b)/fs],
        duration_s=(b-a)/fs, censored=a == 0 or b == len(s)) for a, b, state in runs(moving)]
    return dict(low_speed_fraction=float((~moving).mean()),
        moving_speed_median=float(np.median(s[moving])) if moving.any() else None,
        low_speed_fraction_status='COMPUTED_PROVISIONAL',
        moving_speed_median_status='COMPUTED_PROVISIONAL' if moving.any() else 'NOT_ESTIMABLE_NO_MOVING_INTERVALS',
        threshold_mm_s=float(threshold), exposure_s=len(s)/fs,
        moving_intervals=int(moving.sum()), low_speed_intervals=int((~moving).sum()),
        segments=segments)


def score_model(frame, metric, config):
    # Guard before any access to outcome values or model fitting.
    if (config['score_gate'] != 'OPEN_VALIDATED_AND_FIXED'
            or not config.get('independent_threshold_validation')):
        return (dict(status='NOT_ASSESSED_THRESHOLD_UNVALIDATED', family=8, metric=metric,
                     reason='NO_INDEPENDENT_THRESHOLD_VALIDATION'), pd.DataFrame(), pd.DataFrame())
    if config['score_family_size'] != 8:
        raise ValueError('FIXED_SCORE_FAMILY_MUST_BE_EIGHT')
    return fit_association(frame, 'Score', metric)
