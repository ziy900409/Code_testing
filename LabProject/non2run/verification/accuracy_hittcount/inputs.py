"""Synthetic trace inputs only; expected answers remain in test checks."""
import pandas as pd
from accuracy_hittcount import endpoint_subset, scale_effect


def build():
    frame=pd.DataFrame([
        dict(subject='synthetic_A',trial='a',task='Synthetic',angle=10.,accuracy=80.,hittcount=None,emg=.1),
        dict(subject='synthetic_A',trial='b',task='Synthetic',angle=14.,accuracy=90.,hittcount=5.,emg=.2),
        dict(subject='synthetic_B',trial='c',task='Synthetic',angle=20.,accuracy=None,hittcount=7.,emg=.3)])
    coefficients=dict(estimate=2.,ci_low=1.,ci_high=3.,simultaneous_ci_low=.5,simultaneous_ci_high=3.5)
    return [dict(name='endpoint_missingness_separate',call=lambda:endpoint_subset(frame,'accuracy')),
            dict(name='percent_point_five_degree_effect',call=lambda:scale_effect(coefficients,'A','percent_confirmed'))]
