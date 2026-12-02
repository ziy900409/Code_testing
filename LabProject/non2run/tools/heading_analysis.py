"""Pure helpers for the researcher-selected heading-frame metric: rigid M2 gap fill and within-subject CIs."""
import numpy as np
from scipy import stats

from reproduction_io import ReproductionError


def kabsch_poses(anchors, template):
    """Rotation R_t and centroid c_t with anchors_t ~= R_t @ (template - mean) + c_t."""
    anchors, template = np.asarray(anchors, dtype=float), np.asarray(template, dtype=float)
    if anchors.ndim != 3 or anchors.shape[1] < 3 or anchors.shape[2] != 3 or template.shape != anchors.shape[1:]:
        raise ReproductionError('INVALID_RIGID_ANCHORS')
    if not np.isfinite(anchors).all() or not np.isfinite(template).all():
        raise ReproductionError('NONFINITE_RIGID_ANCHORS')
    t = template - template.mean(axis=0)
    s = np.linalg.svd(t, compute_uv=False)
    if s[1] <= 1e-6 * max(s[0], 1e-12):
        raise ReproductionError('COLLINEAR_RIGID_ANCHORS')
    centroids = anchors.mean(axis=1)
    a = anchors - centroids[:, None]
    h = np.einsum('ki,nkj->nij', t, a)          # sum_k t_k a_k^T
    u, _, vt = np.linalg.svd(h)
    v = np.transpose(vt, (0, 2, 1))
    d = np.sign(np.linalg.det(v @ np.transpose(u, (0, 2, 1))))
    correction = np.tile(np.eye(3), (len(a), 1, 1))
    correction[:, 2, 2] = d
    rotations = v @ correction @ np.transpose(u, (0, 2, 1))
    return rotations, centroids


def rigid_fill(target, anchors, invalid, minimum_valid=100):
    """Rebuild invalid target frames from >=3 rigidly attached anchors. Returns filled copy and audit record."""
    target, invalid = np.asarray(target, dtype=float), np.asarray(invalid, dtype=bool)
    anchors = np.asarray(anchors, dtype=float)
    if target.ndim != 2 or target.shape[1] != 3 or invalid.shape != (len(target),) or anchors.shape[0] != len(target):
        raise ReproductionError('INVALID_RIGID_FILL_INPUT')
    valid = ~invalid
    if valid.sum() < minimum_valid or not np.isfinite(target[valid]).all():
        raise ReproductionError('TOO_FEW_VALID_TARGET_FRAMES')
    first = int(np.flatnonzero(valid)[0])
    rotations, centroids = kabsch_poses(anchors, anchors[first])
    local_each = np.einsum('nji,nj->ni', rotations[valid], target[valid] - centroids[valid])
    local = local_each.mean(axis=0)
    rebuilt = np.einsum('nij,j->ni', rotations, local) + centroids
    residual = np.linalg.norm(rebuilt[valid] - target[valid], axis=1)
    filled = target.copy()
    filled[invalid] = rebuilt[invalid]
    runs, current = [], 0
    for flag in invalid:
        current = current + 1 if flag else 0
        if flag:
            runs.append(current)
    return filled, dict(filled_frames=int(invalid.sum()), longest_gap=int(max(runs, default=0)),
                        rigidity_rms=float(np.sqrt(np.mean(residual ** 2))), rigidity_max=float(residual.max()),
                        local=local.tolist(), template_frame=first)


def cousineau_morey(matrix, confidence=.95):
    """Condition means and within-subject CI half-widths for an n x J complete table."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2 or not np.isfinite(matrix).all():
        raise ReproductionError('INVALID_WITHIN_SUBJECT_TABLE')
    n, j = matrix.shape
    normalized = matrix - matrix.mean(axis=1, keepdims=True) + matrix.mean()
    sd = normalized.std(axis=0, ddof=1) * np.sqrt(j / (j - 1))
    half = stats.t.ppf(1 - (1 - confidence) / 2, n - 1) * sd / np.sqrt(n)
    return matrix.mean(axis=0), half
