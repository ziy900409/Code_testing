"""Tiny synthetic calls only; no study recordings or measurement facts."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tools'))
from motion_time_robustness_masks import stage_masks, compare_masks


def build():
    return [dict(name='merge_before_remove',call=lambda:stage_masks(np.r_[[10]*9,[0]*4,[10]*9],100,5,offset=13)),
        dict(name='same_low_fraction_different_intervals',call=lambda:compare_masks([1,1,0,0],[1,0,1,0],100,17))]
