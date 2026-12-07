"""Synthetic rotating mouse cluster, local finger trajectory and metre-scale variant."""
import numpy as np
from heading_duration import heading_window, analyse_heading_window


def build():
    t = np.arange(1000)/50
    local = np.tile([[0.,0,0],[20,0,0],[0,15,0],[10,4,1]],(1000,1,1))
    local[:,3,0] += np.sin(2*t); local[:,3,1] += np.cos(3*t)
    p = local.copy(); c,s = np.cos(t/20)[:,None],np.sin(t/20)[:,None]
    p[:,:,0] = c*local[:,:,0]-s*local[:,:,1]
    p[:,:,1] = s*local[:,:,0]+c*local[:,:,1]
    return [dict(name='yaw_and_local_motion',call=lambda:analyse_heading_window(
        heading_window(p,np.zeros((1000,4)),50,1,20))),
        dict(name='metre_coordinates',call=lambda:analyse_heading_window(
        heading_window(p/1000,np.zeros((1000,4)),50,1,20),1000))]
