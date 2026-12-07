"""Synthetic M2 gap with nonzero source origin; no expected answers here."""
import numpy as np
from performance_occlusion import reconstruction_window


def build():
    t=np.arange(1000)/50
    body=np.array([[0,0,0],[12,0,0],[0,20,0],[3,4,2],[5,7,9]],float)
    p=body[None]+np.c_[t,np.sin(t),np.cos(t)][:,None]
    r=np.zeros((1000,5));p[200:240,1]=np.nan;r[200:240,1]=-1
    p=np.concatenate([np.zeros((7,5,3)),p]);r=np.concatenate([np.zeros((7,5)),r])
    return [dict(name='M2_gap_with_source_origin',call=lambda:reconstruction_window(p,r,
        ['M1','M2','M3','R.M.Finger1','M4'],'Cortex',50,8,20,1.))]
