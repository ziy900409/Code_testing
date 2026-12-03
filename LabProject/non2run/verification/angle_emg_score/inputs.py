"""Synthetic trace cases; no participant data or expected answers."""
import pandas as pd
from angle_emg_score import center, unit_ratio


def build():
    return [dict(name='two_people_two_observations', call=lambda:center(pd.DataFrame(
        [dict(subject='synthetic_A',angle=10.),dict(subject='synthetic_B',angle=100.),
         dict(subject='synthetic_A',angle=14.),dict(subject='synthetic_B',angle=106.)]),['angle'])),
        dict(name='amplitude_and_common_gain',call=lambda:unit_ratio([2.,4.,8.],2.))]
