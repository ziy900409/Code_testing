"""Invented four-point motion, paired table and slope inputs only."""
import numpy as np
from finger_mr_angle import ROLES,FILTER,window_four,analyse_four
from finger_mr_plot_stats import effect_band


def build():
    n=2000;p=np.zeros((n,4,3));p[:,1,0]=2;p[:,2]=[4,3,1];p[:,3]=p[:,2]+[0,3,0]
    return [dict(name='invented_orthogonal_recording',call=lambda:analyse_four(window_four(p,np.zeros((n,4)),100,1,
        ROLES,['invented']*4,'invented',np.repeat(np.arange(n)[:,None],4,axis=1)),FILTER)),
        dict(name='invented_signed_slope_band',call=lambda:effect_band([-2,0,2],3,.5,3))]
