"""Pure marker/filter diagnostics on stored coordinates; no accuracy or Score claims."""
from collections.abc import Mapping
from numbers import Real

import numpy as np
from scipy import signal


class UnsupportedFilterError(ValueError):
    """A valid filter request cannot run at this native fs or window length."""


def _source_window(points, residuals, fs, lo, hi, length_to_mm):
    """Validate the common three-marker set before any subset/filter branch."""
    try:
        p, r = np.asarray(points, dtype=float), np.asarray(residuals, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError('INVALID_SOURCE_ARRAYS') from exc
    values = (fs, lo, hi, length_to_mm)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in values):
        raise ValueError('INVALID_SOURCE_PARAMETERS')
    if not np.isfinite(values).all() or fs <= 0 or length_to_mm <= 0:
        raise ValueError('INVALID_SOURCE_PARAMETERS')
    if (p.ndim != 3 or p.shape[1:] != (3, 3) or r.shape != p.shape[:2]
            or int(lo) != lo or int(hi) != hi or lo < 0 or hi > len(p) or hi-lo < 2):
        raise ValueError('INVALID_RAW_WINDOW_OR_THREE_MARKER_SHAPE')
    lo, hi = int(lo), int(hi)
    raw, residual = p[lo:hi].copy(), r[lo:hi]
    # All three are required even when a diagnostic uses only two.
    if not np.isfinite(raw).all() or not np.isfinite(residual).all() or (residual < 0).any():
        raise ValueError('INVALID_PRIMARY_THREE_MARKERS_IN_WINDOW')
    return raw, float(fs), lo, hi, float(length_to_mm)


def _filter_settings(settings, fs, frames):
    required = {'order', 'cutoff_hz', 'padtype', 'padlen'}
    if not isinstance(settings, Mapping) or set(settings) != required:
        raise ValueError('INVALID_FILTER_CONFIG_FIELDS')
    for key in ('order', 'padlen'):
        value = settings[key]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or int(value) != value):
            raise ValueError('INVALID_FILTER_CONFIG_INTEGER')
    cutoff = settings['cutoff_hz']
    if (isinstance(cutoff, (bool, np.bool_)) or not isinstance(cutoff, Real)
            or not np.isfinite(cutoff) or cutoff <= 0 or settings['order'] < 1
            or settings['padlen'] < 0 or settings['padtype'] not in ('odd', 'even', 'constant')):
        raise ValueError('INVALID_FILTER_CONFIG_VALUES')
    f = dict(order=int(settings['order']), cutoff_hz=float(cutoff),
             padtype=settings['padtype'], padlen=int(settings['padlen']))
    if f['cutoff_hz'] >= fs/2:
        raise UnsupportedFilterError('FILTER_NOT_SUPPORTED_BY_NATIVE_FS')
    if frames <= f['padlen']:
        raise UnsupportedFilterError('FILTER_NOT_SUPPORTED_BY_WINDOW_LENGTH')
    return f


def subset_speed(points, residuals, fs, lo, hi, length_to_mm, config, subset=(0, 1, 2)):
    """Filter raw coordinates once, then calculate a two/three-marker XY speed.

    Input points always contain the original three main markers. The returned
    filtered_mm contains those three markers, while centroid/speed use subset.
    A source-invalid request raises ValueError. Valid-but-unsupported filtering
    raises UnsupportedFilterError (a ValueError subclass).
    """
    raw, fs, lo, hi, length_to_mm = _source_window(points, residuals, fs, lo, hi, length_to_mm)
    try:
        indices = tuple(subset)
    except TypeError as exc:
        raise ValueError('INVALID_MARKER_SUBSET') from exc
    if (len(indices) not in (2, 3) or any(isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer)) or i not in (0, 1, 2) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('INVALID_MARKER_SUBSET')
    indices = tuple(sorted(int(i) for i in indices))
    if not isinstance(config, Mapping) or 'filter' not in config:
        raise ValueError('FILTER_CONFIG_REQUIRED')
    f = _filter_settings(config['filter'], fs, len(raw))
    sos = signal.butter(f['order'], f['cutoff_hz'], fs=fs, output='sos')
    filtered = signal.sosfiltfilt(sos, raw*length_to_mm, axis=0,
                                 padtype=f['padtype'], padlen=f['padlen'])
    # This full-set expression preserves the original kernel's operation order.
    if indices == (0, 1, 2):
        xy = filtered[:, :, :2].mean(axis=1)
    else:
        xy = filtered[:, indices, :2].mean(axis=1)
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1)*fs
    if not np.isfinite(filtered).all() or not np.isfinite(speed).all():
        raise ValueError('NONFINITE_FILTER_OUTPUT')
    return dict(status='COMPUTED_PROVISIONAL', speed=speed, centroid_xy_mm=xy,
        filtered_mm=filtered, raw_indices=[lo, hi], interval_indices=[lo, hi-1],
        fs=fs, exposure_s=len(speed)/fs, source_unit_scale_to_mm=length_to_mm,
        unsampled_tail_s=1/fs, coverage_fraction=len(speed)/(hi-lo),
        marker_subset_indices=list(indices), filter_sos=sos, filter_config=f,
        processing='ONE_COORDINATE_FILTER_APPLICATION')


def filter_branches(points, residuals, fs, lo, hi, length_to_mm, branches):
    """Return every requested filter row without adapting unsupported requests.

    Rows are id/status/reason/result. Successful result is subset_speed's dict;
    unsupported rows contain result=None. Invalid common source or branch schema
    is rejected before execution and never disguised as NOT_SUPPORTED.
    """
    _source_window(points, residuals, fs, lo, hi, length_to_mm)
    if not isinstance(branches, (list, tuple)) or not branches:
        raise ValueError('FILTER_BRANCHES_REQUIRED')
    required = {'id', 'order', 'cutoff_hz', 'padtype', 'padlen'}
    ids = []
    for branch in branches:
        if not isinstance(branch, Mapping) or set(branch) != required:
            raise ValueError('INVALID_FILTER_BRANCH_FIELDS')
        name = branch['id']
        if not isinstance(name, str) or not name or not all(c.isalnum() or c in '_-' for c in name):
            raise ValueError('INVALID_FILTER_BRANCH_ID')
        ids.append(name)
        # Validate definition separately from fs/length support before producing rows.
        settings = {k:branch[k] for k in required if k != 'id'}
        try:
            _filter_settings(settings, float(fs), int(hi)-int(lo))
        except UnsupportedFilterError:
            pass
    if len(set(ids)) != len(ids):
        raise ValueError('DUPLICATE_FILTER_BRANCH_ID')
    rows = []
    for branch in branches:
        config = dict(filter={k:branch[k] for k in required if k != 'id'})
        try:
            result = subset_speed(points, residuals, fs, lo, hi, length_to_mm, config)
        except UnsupportedFilterError as exc:
            rows.append(dict(id=branch['id'], status='NOT_SUPPORTED', reason=str(exc), result=None))
        else:
            rows.append(dict(id=branch['id'], status='COMPUTED_PROVISIONAL', reason=None, result=result))
    return rows
