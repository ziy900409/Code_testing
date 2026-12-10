"""Eleven synthetic intervals and an original offset of thirteen."""
from pathlib import Path
import tempfile
import numpy as np
TMP=tempfile.TemporaryDirectory(prefix='robustness_pack_trace_')


def build():
    return [dict(name='eleven_intervals_offset13',args=[Path(TMP.name)/'mask.npz',
        dict(one=np.array([1,0,1,1,0,0,1,0,1,0,1],bool)),180.,13])]
