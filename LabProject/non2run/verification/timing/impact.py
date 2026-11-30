"""Measure method alternatives on analytic signals; never reads study data."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from timing import SampleAxis,synchronize
from candidate import angular_adapter


def main():
    rows=[]
    for fs in [100,120,200]:
        t=np.arange(2*fs)/fs;theta=.2+.1*t+.02*t*t
        r=Rotation.from_rotvec(np.column_stack([t*0,t*0,theta])).as_matrix().transpose(1,2,0)
        v,a=angular_adapter(r,fs);vl,al=angular_adapter(r,180)
        rows.append({'motion_rate_hz':fs,'fixed_180_velocity_ratio':float(np.mean(vl[:,2]/v[:,2])),
                     'fixed_180_acceleration_ratio':float(np.mean(al[:,2]/a[:,2])),
                     'analytic_velocity_max_error':float(np.max(np.abs(v[10:-10,2]-(.1+.04*t[10:-10])))),
                     'analytic_acceleration_max_error':float(np.max(np.abs(a[10:-10,2]-.04)))})
    synthetic_axis=SampleAxis(200,1000,first=250)
    interpretations={basis:synthetic_axis.frame_index(300,basis) for basis in ['relative_index','ezc3d_frame','c3d_label']}
    result={'synthetic_angular_comparison':rows,'synthetic_stage_interpretations':interpretations,
            'stage_one_sample_difference_s':1/200,
            'bounds_example':synchronize(SampleAxis(120,360),SampleAxis(2000,6000),1.25,.4,1.5,2),
            'assumptions':'Synthetic quadratic fixed-axis rotation; no quaternion sign transition. Not a validated range for real motion.'}
    for key in ['motion_indices','emg_fractional_indices','emg_nearest_indices','nearest_error_s']:result['bounds_example'].pop(key)
    out=ROOT/'verification/timing/IMPACT.json';out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
