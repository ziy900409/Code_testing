"""Invented four-marker recording; no study signals."""
import numpy as np
from finger_angle_score import ROLES,FILTER,window_four,analyse_four


def build():
    n=2000
    points=np.zeros((n,4,3))
    points[:,1,0]=2
    points[:,2]=[4,3,1]
    points[:,3]=points[:,2]+[0,3,0]
    return [dict(name='invented_orthogonal_recording',call=lambda:analyse_four(window_four(points,np.zeros((n,4)),100,1,
        ROLES,['invented']*4,'invented',np.repeat(np.arange(n)[:,None],4,axis=1)),FILTER))]
