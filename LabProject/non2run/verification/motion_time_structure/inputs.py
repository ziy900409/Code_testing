"""Small synthetic trace inputs; answers are in checks.py."""
import numpy as np
from motion_time_structure import summarize


def build():
    config = dict(minimum_move_s=.10, merge_low_gap_s=.05)
    return [dict(name='switch_nonzero_origin', call=lambda: summarize(
        np.r_[np.zeros(20), np.ones(20)*10], 100, 5, config, 13)),
        dict(name='short_gap', call=lambda: summarize(
            np.r_[np.ones(20)*10, np.zeros(4), np.ones(20)*10], 100, 5, config, 7))]
