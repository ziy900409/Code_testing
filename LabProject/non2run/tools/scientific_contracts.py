"""Numerical input gates only; no data repair or research-method defaults."""
import numpy as np


def finite_array(value, ndim, *, last=None):
    raw = np.asarray(value)
    if raw.dtype.kind not in 'iuf' or raw.dtype.kind == 'b':
        raise ValueError('Expected real numeric data.')
    result = np.array(raw, dtype=float, copy=True)
    if result.ndim != ndim or not all(result.shape) or not np.isfinite(result).all():
        raise ValueError('Invalid shape or nonfinite data.')
    if last is not None and result.shape[-1] != last:
        raise ValueError('Invalid last axis.')
    return result


def positive(value):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError('Expected positive finite scalar.')
    if not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value <= 0:
        raise ValueError('Expected positive finite scalar.')
    return float(value)


def integer(value, *, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError('Expected explicit integer in range.')
    return int(value)


def rotations(value, *, batch):
    array = finite_array(value, 3 if batch else 2)
    if array.shape[-2:] != (3, 3):
        raise ValueError('Expected 3x3 rotation matrices.')
    if not np.allclose(array @ np.swapaxes(array, -1, -2), np.eye(3), rtol=0, atol=1e-9):
        raise ValueError('Nonorthogonal rotation.')
    if not np.allclose(np.linalg.det(array), 1, rtol=0, atol=1e-9):
        raise ValueError('Expected proper right-handed rotation.')
    return array
