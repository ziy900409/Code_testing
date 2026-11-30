"""Explicit sample clocks. No study paths, signal filtering, MVC or statistics."""
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np
from scipy import signal


def integer(value):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or int(value) != value:
        raise ValueError('Expected a finite integer.')
    return int(value)


@dataclass(frozen=True)
class SampleAxis:
    rate: float
    count: int
    first: int = 0
    t0: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.rate) or self.rate <= 0 or integer(self.count) <= 0:
            raise ValueError('Invalid sample axis.')
        integer(self.first)
        if not math.isfinite(self.t0):
            raise ValueError('Invalid clock origin.')

    @classmethod
    def from_header(cls, header, count):
        first, last = integer(header['first_frame']), integer(header['last_frame'])
        if last - first + 1 != count:
            raise ValueError('Header and sample count disagree.')
        return cls(float(header['frame_rate']), count, first)

    @property
    def support_stop(self):
        return self.t0 + self.count / self.rate

    def times(self):
        return self.t0 + np.arange(self.count) / self.rate

    def frame_index(self, value, basis):
        offsets = {'relative_index': 0, 'ezc3d_frame': self.first, 'c3d_label': self.first + 1}
        if basis not in offsets:
            raise ValueError('Frame basis must be explicit.')
        idx = integer(value) - offsets[basis]
        if not 0 <= idx < self.count:
            raise ValueError('Frame outside recording.')
        return idx


def _ceil_sample(value):
    # Snap numerical roundoff only: tolerance is in samples, not seconds.
    nearest = round(value)
    return int(nearest) if abs(value-nearest) < 1e-8 else math.ceil(value)


def interval(axis, start, stop):
    if not all(math.isfinite(v) for v in (start, stop)) or start >= stop:
        raise ValueError('Invalid half-open interval.')
    left = (start-axis.t0)*axis.rate
    right = (stop-axis.t0)*axis.rate
    if left < -1e-8 or right > axis.count + 1e-8:
        raise ValueError('Interval is not fully covered; clipping is forbidden.')
    lo, hi = _ceil_sample(left), _ceil_sample(right)
    if lo >= hi:
        raise ValueError('Interval contains no samples.')
    return lo, hi


def clock_axis(timestamps, jitter_samples=.02):
    ts = np.asarray(timestamps, dtype=float)
    if ts.ndim != 1 or len(ts) < 3 or not np.isfinite(ts).all():
        raise ValueError('Invalid timestamp vector.')
    dt = np.diff(ts)
    if np.any(dt <= 0):
        raise ValueError('Non-increasing timestamps.')
    # Use endpoints, inspect every timestamp; do not infer rate from ten rows.
    step = (ts[-1]-ts[0])/(len(ts)-1)
    rate = 1/step
    axis = SampleAxis(rate, len(ts), t0=float(ts[0]))
    jitter = float(np.max(np.abs(dt/step-1)))
    residual = float(np.max(np.abs(ts-axis.times()))*rate)
    if jitter > jitter_samples or residual > jitter_samples:
        raise ValueError('Timestamps do not support a uniform clock.')
    return axis, {'max_step_jitter_samples': jitter, 'max_grid_residual_samples': residual,
                  'tolerance_samples': jitter_samples}


def synchronize(motion, emg, motion_event_s, emg_event_s, start, stop):
    if not all(math.isfinite(v) for v in (motion_event_s, emg_event_s)):
        raise ValueError('Invalid synchronization anchors.')
    if not motion.t0 <= motion_event_s < motion.support_stop or not emg.t0 <= emg_event_s < emg.support_stop:
        raise ValueError('Anchor outside recording.')
    mlo, mhi = interval(motion, start, stop)
    offset = emg_event_s - motion_event_s
    elo, ehi = interval(emg, start+offset, stop+offset)
    mapped = motion.t0 + np.arange(mlo, mhi)/motion.rate + offset
    fractional = (mapped-emg.t0)*emg.rate
    nearest = np.floor(fractional+.5).astype(int)
    if np.any(nearest < 0) or np.any(nearest >= emg.count):
        raise ValueError('Nearest sample outside EMG; extrapolation is forbidden.')
    if np.any(nearest < elo) or np.any(nearest >= ehi):
        raise ValueError('Nearest sample crosses the requested half-open interval boundary.')
    residual = (nearest-fractional)/emg.rate
    return {'motion_slice': [mlo, mhi], 'emg_slice': [elo, ehi], 'offset_s': offset,
            'motion_indices': list(range(mlo, mhi)),
            'emg_fractional_indices': fractional.tolist(), 'emg_nearest_indices': nearest.tolist(),
            'nearest_error_s': residual.tolist(), 'max_nearest_error_s': float(np.max(np.abs(residual))),
            'interval_convention': '[start, stop)', 'physical_sync_verified': False}


def resample_stream(values, axis, target_rate):
    values = np.asarray(values, dtype=float)
    if len(values) != axis.count or not np.isfinite(values).all() or not math.isfinite(target_rate) or target_rate <= 0:
        raise ValueError('Invalid resampling input.')
    ratio = Fraction(float(target_rate)/axis.rate).limit_denominator(100000)
    actual = axis.rate * ratio.numerator / ratio.denominator
    if not math.isclose(actual, target_rate, rel_tol=1e-9):
        raise ValueError('Target rate cannot be represented with the allowed rational ratio.')
    output = signal.resample_poly(values, ratio.numerator, ratio.denominator, axis=0)
    result_axis = SampleAxis(actual, len(output), t0=axis.t0)
    return output, result_axis, {'method': 'scipy.signal.resample_poly', 'up': ratio.numerator,
        'down': ratio.denominator, 'input_rate_hz': axis.rate, 'actual_rate_hz': actual,
        'requested_rate_hz': target_rate, 'origin_s': axis.t0, 'padding': 'constant zero (scipy default)',
        'input_count': axis.count, 'output_count': len(output), 'method_status': 'provisional'}
