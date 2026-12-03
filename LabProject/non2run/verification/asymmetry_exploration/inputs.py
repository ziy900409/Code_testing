"""Synthetic inputs: two displaced straight segments and a changed fourth point."""
import numpy as np


def build():
    p=np.tile([[0,0,0],[1,0,0],[3,0,0],[4,1,0]],(15000,1,1))
    return [dict(name='explicit_long_task',args=[p,np.zeros((15000,4)),100,1,150])]
