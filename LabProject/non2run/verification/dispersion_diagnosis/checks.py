"""Independent diagnostic known answers, all invented."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

UNIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from dispersion_diagnostics import covariance_partition,step_lengths,pair_distances,body_relative


class Checks(unittest.TestCase):
    def test_covariance_known_answer(self):
        p=np.array([[0,0],[2,0],[0,4],[2,4]],float)
        r=covariance_partition(p,[0,0,1,1])
        np.testing.assert_allclose(r['total'],np.cov(p,rowvar=False,ddof=1))
        np.testing.assert_allclose(r['between'],np.diag([0,16/3]))
        self.assertAlmostEqual(r['between_trace_share'],.8)
        self.measurement={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in r.items()}

    def test_distances_known_answer(self):
        np.testing.assert_allclose(step_lengths([[0,0,0],[3,4,0],[6,8,0]]),[5,5])
        d=pair_distances([[[0,0,0],[3,4,0]]],[(0,1)])
        np.testing.assert_allclose(d,[[5]])
        self.measurement=dict(step_lengths=[5,5],rigid_length=5)

    def test_known_local_vector_under_rotation(self):
        q=Rotation.from_euler('z',np.array([0,30,60,90])[:,None],degrees=True).as_matrix()
        points=np.einsum('nij,mj->nmi',q,np.array([[0,0,0],[2,0,0],[0,1,0],[.5,-1,0]]))
        local=body_relative(points[:,0],points[:,1],points[:,2],points[:,3])
        np.testing.assert_allclose(local,[[1.5,0,-1]]*4,atol=1e-10)
        self.measurement=dict(local=local.tolist(),global_trace=float(np.trace(np.cov((points[:,1]-points[:,3]).T))),body_trace=float(np.trace(np.cov(local.T))))


if __name__=='__main__':unittest.main()
