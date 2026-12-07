"""Measured alternatives on assumed synthetic trajectories; no lab observations."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from heading_duration import analyse_heading_window, heading_window
from ellipse_metrics import ellipse_metrics


def main():
    t=np.arange(1000)/50
    p=np.tile([[0.,0,0],[20,0,0],[0,15,0],[10,4,1]],(1000,1,1))
    p[:,3,0] += np.sin(t*2); p[:,3,1] += np.cos(t*3)
    q=p.copy();c,s=np.cos(t/20)[:,None],np.sin(t/20)[:,None]
    q[:,:,0]=c*p[:,:,0]-s*p[:,:,1];q[:,:,1]=s*p[:,:,0]+c*p[:,:,1]
    result=analyse_heading_window(heading_window(q,np.zeros((1000,4)),50,1,20))
    heading=result['heading_area']; global_area=ellipse_metrics(result['relative_xyz'][:,:2],5.99,2.45,'axes')['area']
    output=dict(assumption='Synthetic yaw t/20 radians; unit-amplitude sinusoids; not lab magnitudes',
        heading_area=heading, global_xy_area=global_area, yaw_removal_area_difference=heading-global_area,
        area_factor_5_99=heading, area_factor_6=heading*6/5.99,
        score_repeat_sd_ddof1=float(np.std([10,20,30],ddof=1)),
        mistaken_ddof0=float(np.std([10,20,30],ddof=0)),
        subject_equal_mean_difference=float(np.mean([10,20])),
        mistaken_recording_weighted_difference=float(np.average([10,20],weights=[3,1])))
    print(json.dumps(output,indent=2))
    return output


if __name__ == '__main__':main()
