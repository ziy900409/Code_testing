"""Candidate row-frame relative rotations with explicit static offset choices."""
import numpy as np
from scientific_contracts import rotations


def relative_rotation(proximal, distal, offset_proximal, offset_distal):
    proximal, distal = [rotations(v, batch=True) for v in (proximal, distal)]
    if proximal.shape != distal.shape:
        raise ValueError('Frame counts must agree.')
    if offset_proximal is not None and offset_distal is None:
        raise ValueError('Proximal-only offset is undefined in candidate.')
    relative = proximal @ np.swapaxes(distal, -1, -2)
    if offset_distal is not None:
        od = rotations(offset_distal, batch=False)
        offset = od if offset_proximal is None else rotations(offset_proximal, batch=False) @ od.T
        relative = offset.T @ relative
    return rotations(relative, batch=True)
