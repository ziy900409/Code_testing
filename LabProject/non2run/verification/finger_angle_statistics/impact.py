"""Within versus pooled slopes and condition adjustment on invented data."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path[:0]=[str(UNIT/'tools'),str(UNIT/'tests')]
from test_finger_angle_statistics import synthetic_table
from finger_angle_statistics import fit_association,decompose
from reproduction_io import dump


def main():
    rows=synthetic_table();frame=decompose(rows)
    x=frame.mean_angle.to_numpy();y=frame.Score.to_numpy()
    pooled=float((x-x.mean())@(y-y.mean())/((x-x.mean())@(x-x.mean())))
    a=fit_association(rows,'Score');b=fit_association(rows,'Score',True)
    c=a['coefficients']['theta_W']
    from scipy.stats import t,norm
    dump(HERE/'IMPACT.json',dict(assumption='All subjects, scores and geometry are invented.',
        pooled_slope=pooled,within_slope=c['estimate'],between_slope=a['coefficients']['theta_B']['estimate'],
        condition_adjusted_within=b['coefficients']['theta_W']['estimate'],
        normal95_halfwidth=norm.ppf(.975)*c['se'],illustrative_t_groups_minus_one_halfwidth=t.ppf(.975,15)*c['se'],
        illustrative_t_is_not_a_validated_small_sample_MixedLM_correction=True,
        equal_trial_mean_example=20,unequal_example_weights=[1,3],unequal_weight_mean_example=25))
    print('SYNTHETIC_STATISTICS_IMPACT_SAVED')


if __name__=='__main__':main()
