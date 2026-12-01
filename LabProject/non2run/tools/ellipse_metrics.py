"""Covariance ellipse arithmetic; coefficients and ratio definition are explicit."""
import numpy as np
from scientific_contracts import finite_array, positive


def ellipse_metrics(points, area_factor, radius_factor, ratio_mode):
    points = finite_array(points, 2, last=2)
    area_factor, radius_factor = positive(area_factor), positive(radius_factor)
    if len(points) < 3 or ratio_mode not in {'axes', 'candidate'}:
        raise ValueError('Insufficient ellipse points or undefined ratio.')
    center = np.mean(points, axis=0)
    covariance = np.cov(points, rowvar=False, ddof=1)
    if ratio_mode == 'candidate':
        eigenvalues, eigenvectors = np.linalg.eig(covariance)
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if np.any(eigenvalues <= 0) or not np.isfinite(eigenvalues).all():
        raise ValueError('Rank-deficient covariance ellipse.')
    area = area_factor * np.pi * np.sqrt(np.prod(eigenvalues))
    if ratio_mode == 'candidate':
        ends = [np.stack([center, center + radius_factor * np.sqrt(eigenvalues[i]) * eigenvectors[:, i]])
                for i in range(2)]
        lengths = [np.linalg.norm(end[:, 0] - end[:, 1]) for end in ends]
        if min(lengths) <= 0:
            raise ValueError('Undefined historical component-distance ratio.')
        ratio = max(lengths) / min(lengths)
    else:
        ratio = np.sqrt(max(eigenvalues) / min(eigenvalues))
    return dict(area=float(area), ratio=float(ratio), center=center, eigenvalues=eigenvalues)
