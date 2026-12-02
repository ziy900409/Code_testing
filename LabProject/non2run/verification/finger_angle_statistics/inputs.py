"""Invented small paired trial table for aggregation trace."""
from finger_angle_statistics import aggregate_pairs,decompose


def build():
    rows=[dict(subject='invented',condition='I',trial='a',mean_angle=10,sd_angle=1,Score=20,accuracy=.5,hitcount=3),
          dict(subject='invented',condition='I',trial='b',mean_angle=30,sd_angle=3,Score=40,accuracy=.7,hitcount=5)]
    return [dict(name='invented_equal_trial_means',call=lambda:aggregate_pairs(rows,['a','b']))]
