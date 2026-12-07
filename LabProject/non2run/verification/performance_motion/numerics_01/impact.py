"""Pure synthetic numerical impact of consistent SVD residuals, keeping the estimand fixed."""
import json
from pathlib import Path
import sys
import numpy as np

UNIT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(UNIT/'tools'),str(UNIT/'tests')]
from test_performance_motion import synthetic_frame
from angle_emg_score import fit_within
from performance_motion import fit_association


def build():
    rows=[]
    for scale in (1.,1000.,100000.):
        f=synthetic_frame();f['Score']*=scale
        old,_=fit_within(f,'Score',['heading_area'],family=6)
        new,_,_=fit_association(f,'Score','heading_area')
        rows.append(dict(synthetic_score_scale=scale,
            max_covariance_difference=float(np.max(abs(np.array(old['covariance'])-new['covariance']))),
            slope_difference=float(new['coefficients']['heading_area_W']['estimate']-old['coefficients']['heading_area_W']['estimate'])))
    return rows


if __name__=='__main__':print(json.dumps(build(),indent=2))
