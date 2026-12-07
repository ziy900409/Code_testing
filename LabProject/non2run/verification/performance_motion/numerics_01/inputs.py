"""Three synthetic clusters, a within-cluster predictor and finite residual perturbations."""
import numpy as np
from performance_motion import svd_cluster_estimate


def build():
    groups=np.repeat(['synthetic_A','synthetic_B','synthetic_C'],3)
    x=np.tile([-1.,0.,1.],3)
    X=np.column_stack([np.ones(9),(groups=='synthetic_B').astype(float),
                       (groups=='synthetic_C').astype(float),x])
    y=np.repeat([10.,20.,30.],3)+2*x+np.array([.1,-.2,.1,.3,-.4,.1,-.2,.1,.1])
    return [dict(name='clustered_SVD',call=lambda:svd_cluster_estimate(X,y,groups,6)),
            dict(name='large_endpoint_units',call=lambda:svd_cluster_estimate(X,y*100000,groups,6))]
