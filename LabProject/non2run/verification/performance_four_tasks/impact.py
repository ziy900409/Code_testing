"""Synthetic impact of fixed family expansion and M2-only sensitivity; not physiological bounds."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'));sys.path.insert(0,str(HERE))
from checks import build
from performance_occlusion import reconstruction_window
from heading_duration import analyse_heading_window,heading_window


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    truth,damaged,r,l=build()
    # Add an invented finger excursion so the covariance ellipse is nondegenerate.
    t=np.arange(1000)/50
    damaged[:,3]+=np.c_[np.sin(2*t),2*np.cos(1.7*t),.1*np.sin(t)]
    accepted=True
    try:heading_window(damaged[:,:4],r[:,:4],50,1,20)
    except ValueError:accepted=False
    w,audit,_=reconstruction_window(damaged,r,l,'Cortex',50,1,20,1)
    result=analyse_heading_window(w,1)
    record=dict(synthetic_only=True,assumed_trajectories=True,primary_occluded_window_accepted=accepted,
        reconstructed_area=result['heading_area'],filled_frames=audit['filled_frames'],
        families=[dict(old=old,new=new,raw_p=.01,old_corrected_p=min(1.,.01*old),new_corrected_p=min(1.,.01*new),
            old_t_critical=float(stats.t.ppf(1-.05/(2*old),11)),new_t_critical=float(stats.t.ppf(1-.05/(2*new),11)))
            for old,new in [(6,8),(8,12),(9,12),(12,18),(18,24)]],
        sample_sd=float(np.std([10,20,30],ddof=1)),mistaken_ddof0=float(np.std([10,20,30],ddof=0)))
    with a.output.open('x',encoding='utf-8') as f:json.dump(record,f,ensure_ascii=False,indent=2)
    print('FOUR_TASK_SYNTHETIC_IMPACT_SAVED')


if __name__=='__main__':main()
