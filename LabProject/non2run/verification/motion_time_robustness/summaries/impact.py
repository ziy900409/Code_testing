"""Measure impacts of assumed choices on synthetic cases only."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[2]
sys.path.insert(0,str(UNIT/'tools'))
import motion_time_robustness_summaries as m
spec=importlib.util.spec_from_file_location('summary_impact_inputs',HERE/'inputs.py')
inputs=importlib.util.module_from_spec(spec);spec.loader.exec_module(inputs)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);out=ap.parse_args().output
    rows=inputs.rows();rows[-1]['moving_speed_median']=None
    repetition=m.repeatability(rows,[1,2])
    speed=np.array([10]*10+[0]*4+[10]*10,dtype=float)
    result=dict(data_kind='SYNTHETIC_ONLY_ASSUMPTIONS_NOT_LAB_MEASUREMENTS',
        near_band_sweep=m.near_threshold([4,5,6,8],100,[5],[0,.1,.2]),
        available_vs_common=[r for r in repetition['available']+repetition['common'] if r['metric']=='moving_speed_median'],
        global_mask_bins=m.time_bins(speed,np.ones(24,dtype=bool),100,offset=13),
        naive_threshold_only_bins=m.time_bins(speed,speed>5,100,offset=13),
        alternative_label='THRESHOLD_ONLY_RECLASSIFICATION_IS_NOT_THE_APPROVED_GLOBAL_MASK_SLICE',
        method_status='PROVISIONAL',researcher_status_judge=None)
    with out.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('SYNTHETIC_IMPACT_WRITTEN')


if __name__=='__main__':main()
