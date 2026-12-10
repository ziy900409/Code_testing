"""Synthetic fixed-grid impact, assumed inputs rather than lab noise or truth."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from motion_time_robustness_masks import stage_masks,rule_grid,segment_overlap_graph


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    s=np.r_[[0]*20,[10]*9,[0]*4,[10]*9,[0]*20,[30]*20]
    grid=rule_grid(s,100,[1,2,5,10,20,50],[0,.05,.1,.2],[0,.025,.05,.1],offset=17)
    rows=[]
    for r in grid['summaries']:
        rows.append({k:r[k] for k in ('threshold_mm_s','minimum_move_s','merge_low_gap_s','low_speed_fraction','moving_speed_median','is_baseline')})
    # Worst-case alternating masks are synthetic complexity controls, not clinical acceptance.
    performance=[]
    for n in (1000,10000):
        x=np.arange(n)%2==0;y=np.arange(n)%3==0
        t=time.perf_counter();z=segment_overlap_graph(x,y,200,17);elapsed=time.perf_counter()-t
        performance.append(dict(intervals=n,components=len(z['components']),edges=sum(len(c['edges']) for c in z['components']),elapsed_s=elapsed))
    result=dict(data_kind='SYNTHETIC',assumption='Analytic piecewise speed and arbitrary alternating masks; no lab error bounds',
        method_status='PROVISIONAL',grid=rows,performance=performance)
    with a.output.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False)
    print('SYNTHETIC_MASK_IMPACT_WRITTEN')


if __name__=='__main__':main()
