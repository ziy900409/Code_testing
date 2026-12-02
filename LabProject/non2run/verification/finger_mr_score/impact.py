"""Synthetic definition and cohort differences; no study-derived values."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path[:0]=[str(UNIT/'tools'),str(UNIT/'tests')]
from kinematic_angles import angle_between
from test_finger_mr_cohort import fixture
from finger_mr_cohort import cohort_sets
from finger_mr_plot_stats import effect_band
from reproduction_io import dump


def main():
    directions=np.array([[np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a)),0] for a in (5,30,110)])
    mr=float(angle_between(directions[1:2],directions[2:3])[0]);im=float(angle_between(directions[:1],directions[1:2])[0])
    m,s=fixture();membership=cohort_sets(m,s)
    x=np.array([-2.,0,2]);a=effect_band(x,3,.5);b=effect_band(x,3,.5,3)
    dump(HERE/'IMPACT.json',dict(assumptions='All points, scores and people below are invented; not study magnitudes.',
        IM_degrees=im,corrected_MR_degrees=mr,definition_difference_degrees=mr-im,
        selected_synthetic_people=len(membership['subject_audit']),included_synthetic_people=len(membership['included_subjects']),
        all_missing_people_now_listed=len(membership['excluded_subjects']),
        x=x.tolist(),marginal_lower=a['lower'].tolist(),family3_lower=b['lower'].tolist(),
        centered_band_not_individual_prediction=True))
    print('MR_SYNTHETIC_IMPACT_SAVED')


if __name__=='__main__':main()
