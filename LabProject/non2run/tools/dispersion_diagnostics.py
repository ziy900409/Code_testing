"""Explicit mathematical diagnostics, never replacement research metrics or exclusions."""
import numpy as np
from calibration import cluster_basis
from reproduction_io import ReproductionError


def covariance_partition(data, groups):
    data = np.asarray(data, dtype=float)
    groups = list(groups)
    if data.ndim != 2 or len(data) < 2 or len(groups) != len(data) or not np.isfinite(data).all():
        raise ReproductionError('INVALID_PARTITION_INPUT')
    keys = list(dict.fromkeys(groups))
    center = np.mean(data, axis=0)
    centered = data - center
    total = centered.T @ centered / (len(data) - 1)
    within = np.zeros_like(total)
    between = np.zeros_like(total)
    for key in keys:
        members = data[[g == key for g in groups]]
        local_center = np.mean(members, axis=0)
        residual = members - local_center
        within += residual.T @ residual
        delta = local_center - center
        between += len(members) * np.outer(delta, delta)
    within /= len(data) - 1
    between /= len(data) - 1
    trace = float(np.trace(total))
    return dict(total=total, within=within, between=between,
                between_trace_share=float(np.trace(between) / trace) if trace > 0 else None,
                groups=keys, counts=[groups.count(k) for k in keys])


def step_lengths(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ReproductionError('INVALID_STEP_POINTS')
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


def pair_distances(points, pairs):
    points = np.asarray(points, dtype=float)
    pairs = list(pairs)
    if points.ndim != 3 or points.shape[2] != 3 or not len(points) or not pairs or not np.isfinite(points).all():
        raise ReproductionError('INVALID_DISTANCE_POINTS')
    if any(len(p) != 2 or any(type(i) is not int or i < 0 or i >= points.shape[1] for i in p) or p[0] == p[1] for p in pairs):
        raise ReproductionError('INVALID_DISTANCE_PAIR')
    return np.column_stack([np.linalg.norm(points[:, a] - points[:, b], axis=1) for a, b in pairs])


def body_relative(mouse1, mouse2, mouse3, finger):
    arrays = [np.asarray(p, dtype=float) for p in (mouse1, mouse2, mouse3, finger)]
    if any(p.ndim != 2 or p.shape[1] != 3 or p.shape != arrays[0].shape or not np.isfinite(p).all() for p in arrays):
        raise ReproductionError('INVALID_BODY_FRAME_INPUT')
    output = np.empty_like(arrays[0])
    for i, (origin, first, plane, tip) in enumerate(zip(*arrays)):
        basis = cluster_basis(origin, first, plane)
        output[i] = basis @ (first - tip)
    return output
