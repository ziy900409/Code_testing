"""Tiny invented geometry; no study subjects or observations."""
import numpy as np
from scipy.spatial.transform import Rotation
from dispersion_diagnostics import covariance_partition, step_lengths, pair_distances, body_relative


def build():
    p=np.array([[0,0],[2,0],[0,4],[2,4]],float)
    template=np.array([[0,0,0],[2,0,0],[0,1,0],[.5,-1,0]],float)
    r=Rotation.from_euler('z',np.array([[0],[30],[60],[90]]),degrees=True).as_matrix()
    rotated=np.einsum('nij,mj->nmi',r,template)
    return [dict(name='invented_two_groups',call=lambda:covariance_partition(p,[0,0,1,1])),
            dict(name='invented_step',call=lambda:step_lengths([[0,0,0],[3,4,0],[6,8,0]])),
            dict(name='invented_pairs',call=lambda:pair_distances(rotated,[(0,1),(0,2)])),
            dict(name='invented_rotation',call=lambda:body_relative(*(rotated[:,j] for j in range(4))))]
