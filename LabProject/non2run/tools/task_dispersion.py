"""Explicit 20-second motion-only dispersion. No source identity or method guessing."""
import numpy as np

from ellipse_metrics import ellipse_metrics
from filtering import butter_sos, zero_phase
from reproduction_io import ReproductionError
from timing import SampleAxis, integer, interval


def marker_window(points, residuals, fs, start_1based, seconds):
    points, residuals = np.asarray(points, dtype=float), np.asarray(residuals, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (2, 3) or residuals.shape != points.shape[:2]:
        raise ReproductionError('INVALID_MARKER_SHAPE')
    if isinstance(seconds, bool) or seconds != 20:
        raise ReproductionError('EXPLICIT_TWENTY_SECOND_WINDOW_REQUIRED')
    start = integer(start_1based) - 1
    axis = SampleAxis(fs, len(points))
    lo, hi = interval(axis, start / fs, start / fs + seconds)
    raw, residual = points[lo:hi].copy(), residuals[lo:hi].copy()
    if not np.isfinite(raw).all() or not np.isfinite(residual).all() or np.any(residual < 0):
        raise ReproductionError('INVALID_OR_OCCLUDED_MARKER_IN_WINDOW')
    return dict(raw=raw, residuals=residual, raw_indices=[lo, hi],
                times=np.arange(lo, hi) / fs, fs=float(fs), seconds=seconds)


def ellipse_geometry(xy, radius_factor):
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
        raise ReproductionError('INVALID_ELLIPSE_INPUT')
    if isinstance(radius_factor, bool) or not np.isfinite(radius_factor) or radius_factor <= 0:
        raise ReproductionError('INVALID_RADIUS_FACTOR')
    center = np.mean(xy, axis=0)
    covariance = np.cov(xy, rowvar=False, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    if np.any(eigenvalues <= 0):
        raise ReproductionError('DEGENERATE_ELLIPSE')
    semiaxes = radius_factor * np.sqrt(eigenvalues)
    theta = np.linspace(0, 2 * np.pi, 361)
    vertices = center + np.column_stack((semiaxes[0] * np.cos(theta), semiaxes[1] * np.sin(theta))) @ eigenvectors.T
    return dict(center=center, covariance=covariance, eigenvalues=eigenvalues, eigenvectors=eigenvectors,
                semiaxes=semiaxes, vertices=vertices, axis_ratio=float(semiaxes[0] / semiaxes[1]),
                geometric_area=float(np.pi * np.prod(semiaxes)))


def analyse_window(window, fs, filter_config, ellipse_config):
    if fs != window['fs'] or window['seconds'] != 20:
        raise ReproductionError('WINDOW_CLOCK_MISMATCH')
    raw = np.array(window['raw'], dtype=float, copy=True)
    f = filter_config
    sos = butter_sos(fs, f['order'], f['cutoff_hz'], 'lowpass')
    filtered = np.empty_like(raw)
    for marker in range(2):
        for coordinate in range(3):
            filtered[:, marker, coordinate] = zero_phase(raw[:, marker, coordinate], sos, f['padtype'], f['padlen'])
    relative = filtered[:, 0, :] - filtered[:, 1, :]
    xy = relative[:, :2]
    ellipse = ellipse_metrics(xy, ellipse_config['area_factor'], ellipse_config['radius_factor'], 'axes')
    geometry = ellipse_geometry(xy, ellipse_config['radius_factor'])
    return dict(raw=raw, filtered=filtered, relative_xyz=relative, xy=xy, filter_sos=sos,
                window=window, ellipse=ellipse, geometry=geometry,
                reported_area=ellipse['area'], geometric_area=geometry['geometric_area'],
                axis_ratio_diagnostic=geometry['axis_ratio'])
