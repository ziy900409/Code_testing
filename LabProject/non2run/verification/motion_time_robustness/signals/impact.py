"""Execute only assumed synthetic geometry/filter perturbations."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent;UNIT=HERE.parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from motion_time_robustness_signals import subset_speed,filter_branches
from motion_time_structure import summarize
spec=importlib.util.spec_from_file_location('robustness_signal_impact_inputs',HERE/'inputs.py')
inputs=importlib.util.module_from_spec(spec);spec.loader.exec_module(inputs)
PROPOSAL=json.loads((HERE.parent/'PARAMETERS_PROPOSAL.json').read_text(encoding='utf-8'))
BASE=dict(filter=PROPOSAL['baseline']['filter'],minimum_move_s=.1,merge_low_gap_s=.05)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    out=ap.parse_args().output;rows=[]
    for fs in (50,100,180,200,250):
        for name,fixture in [('translation',inputs.translation),('center_rotation',inputs.rotation)]:
            p,r,lo,hi=fixture(fs=fs)
            for subset in ((0,1,2),(0,1),(0,2),(1,2)):
                result=subset_speed(p,r,fs,lo,hi,1,BASE,subset)
                rows.append(dict(case=name,fs=fs,subset=list(subset),speed_median_mm_s=float(np.median(result['speed'])),
                    speed_maximum_mm_s=float(result['speed'].max()),interpretation='SYNTHETIC_GEOMETRY_NOT_TRACKING_ERROR_ESTIMATE'))
        p,r,lo,hi=inputs.translation(fs=fs,velocity=(.5,0,0))
        t=np.arange(len(p))/fs
        p[:,:,0]+= (.1*np.sin(2*np.pi*15*t))[:,None]
        p+=np.random.default_rng(731).normal(0,.01,p.shape)
        for branch in filter_branches(p,r,fs,lo,hi,1,PROPOSAL['phase_secondary']['filter_sensitivity']['branches']):
            for threshold in PROPOSAL['baseline']['thresholds_mm_s']:
                summary=summarize(branch['result']['speed'],fs,threshold,BASE,lo)
                rows.append(dict(case='assumed_sinusoid_0.1mm_15Hz_and_independent_noise_sigma_0.01mm',fs=fs,
                    branch=branch['id'],threshold_mm_s=threshold,low_speed_fraction=summary['low_speed_fraction'],
                    moving_speed_median=summary['moving_speed_median'],interpretation='ASSUMPTION_NOT_LAB_ERROR_BOUND'))
    with out.open('x',encoding='utf-8',newline='\n') as f:json.dump(rows,f,indent=2,allow_nan=False)
    print('SYNTHETIC_IMPACT_ROWS',len(rows))


if __name__=='__main__':main()
