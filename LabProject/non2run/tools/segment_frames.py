"""Row-axis frames. The arm correction is explicitly a provisional proposal."""
import numpy as np
from scientific_contracts import finite_array, rotations


def _triad(y, cross_seed):
    y = finite_array(y, 1, last=3)
    cross_seed = finite_array(cross_seed, 1, last=3)
    lengths = np.linalg.norm(y), np.linalg.norm(cross_seed)
    if min(lengths) <= 0:
        raise ValueError('Coincident segment landmarks.')
    y = y / lengths[0]
    x = np.cross(y, cross_seed / lengths[1])
    if np.linalg.norm(x) <= 1e-12:
        raise ValueError('Degenerate segment frame.')
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    return rotations(np.stack([x, y, z]), batch=False)


def arm_frame(shoulder, lateral, medial, arm_rule):
    shoulder, lateral, medial = [finite_array(v, 1, last=3) for v in (shoulder, lateral, medial)]
    if arm_rule != 'cross_product_proposal':
        raise ValueError('Arm method unresolved; explicit proposal required.')
    return _triad(shoulder - (lateral + medial) / 2, lateral - medial)


def forearm_frame(lateral, medial, ulnar, radial, side):
    lateral, medial, ulnar, radial = [finite_array(v, 1, last=3) for v in (lateral, medial, ulnar, radial)]
    if side == 'right':
        return _triad((lateral + medial) / 2 - ulnar, radial - ulnar)
    if side == 'left':
        return _triad(ulnar - (lateral + medial) / 2, ulnar - radial)
    raise ValueError('Explicit side required.')


def hand_frame(ulnar, radial, finger):
    ulnar, radial, finger = [finite_array(v, 1, last=3) for v in (ulnar, radial, finger)]
    return _triad((ulnar + radial) / 2 - finger, radial - finger)
