"""Tiny synthetic trace inputs; expected values belong in checks.py."""
import pandas as pd
import numpy as np
from performance_motion import condition_cells, paired_contrast
from performance_repeatability import repeatability
from heading_duration import heading_window


def build():
    f = pd.DataFrame([dict(subject='synthetic', task='LargeFlick', condition=c,
        capture_trial=i+1, Score=v) for c, values in [('B',[10.,20.,30.]),('I',[20.])]
        for i,v in enumerate(values)])
    return [dict(name='trial_summary',call=lambda:repeatability(f,'Score',{'LargeFlick':3})),
        dict(name='paired_difference',call=lambda:paired_contrast(condition_cells(f,'Score'),'I',9)),
        dict(name='full_20_second_indices',call=lambda:heading_window(np.ones((1000,4,3)),np.zeros((1000,4)),50,1,20))]
