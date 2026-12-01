"""Cluster point transforms; never select a calibration recording or reference row."""
import numpy as np
from scientific_contracts import finite_array, rotations


def cluster_basis(origin, first, plane):
    origin, first, plane = [finite_array(p, 1, last=3) for p in (origin, first, plane)]
    v1, other = first - origin, plane - origin
    lengths = np.linalg.norm(v1), np.linalg.norm(other)
    if min(lengths) <= 0:
        raise ValueError('Coincident calibration landmarks.')
    v1, other = v1 / lengths[0], other / lengths[1]
    v2 = np.cross(v1, other)
    if np.linalg.norm(v2) <= 1e-12:
        raise ValueError('Degenerate calibration plane.')
    v2 = v2 / np.linalg.norm(v2)
    v3 = np.cross(v1, v2)
    basis = np.stack([v1, v2, v3])
    return rotations(basis, batch=False)


def transform_point(point, origin, basis, direction):
    point, origin = [finite_array(p, 1, last=3) for p in (point, origin)]
    basis = rotations(basis, batch=False)
    if direction == 'global_to_local':
        result = basis @ (point - origin)
    elif direction == 'local_to_global':
        result = basis.T @ point + origin
    else:
        raise ValueError('Explicit transform direction required.')
    return result


def virtual_marker(local, origins, firsts, planes):
    local = finite_array(local, 1, last=3)
    origins, firsts, planes = [finite_array(v, 2, last=3) for v in (origins, firsts, planes)]
    if not origins.shape == firsts.shape == planes.shape:
        raise ValueError('Calibration landmarks must retain identical frame rows.')
    result = np.stack([transform_point(local, o, cluster_basis(o, f, p), 'local_to_global')
                       for o, f, p in zip(origins, firsts, planes)])
    return result


def zup_to_yup(points):
    points = finite_array(points, 2, last=3)
    return points[:, [0, 2, 1]] * np.array([1, 1, -1])
