"""Vector and Euler angles; convention and direction are explicit arguments."""
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from scientific_contracts import finite_array, rotations as validate_rotations


def angle_between(a, b):
    a, b = [finite_array(v, 2, last=3) for v in (a, b)]
    if a.shape != b.shape:
        raise ValueError('Vector shapes must agree.')
    lengths_a, lengths_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    if np.any(lengths_a <= 0) or np.any(lengths_b <= 0):
        raise ValueError('Angle undefined for a zero vector.')
    a, b = a / lengths_a[:, None], b / lengths_b[:, None]
    cosine = np.clip(np.sum(a * b, axis=1), -1, 1)
    return np.degrees(np.arccos(cosine))


def euler_angles(rotations, sequence, convention):
    matrix = validate_rotations(rotations, batch=True)
    if not isinstance(sequence, str) or len(sequence) != 3 or set(sequence) != {'x', 'y', 'z'}:
        raise ValueError('Expected explicit three distinct lowercase axes.')
    if convention not in {'intrinsic', 'extrinsic'}:
        raise ValueError('Explicit Euler convention required.')
    seq = sequence.upper() if convention == 'intrinsic' else sequence
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        try:
            angles = Rotation.from_matrix(matrix).as_euler(seq, degrees=True)
        except UserWarning as exc:
            raise ValueError('Euler singularity; no automatic convention substitution.') from exc
    return angles
