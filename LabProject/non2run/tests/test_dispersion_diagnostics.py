"""Analytic diagnostics on invented data only."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from dispersion_diagnostics import covariance_partition,step_lengths,pair_distances,body_relative
from reproduction_io import ReproductionError


class DiagnosticTests(unittest.TestCase):
    def test_covariance_partition_hand_answer(self):
        p=np.array([[0,0],[2,0],[0,2],[2,2]],float)
        r=covariance_partition(p,[0,0,1,1])
        np.testing.assert_allclose(r['total'],np.diag([4/3,4/3]))
        np.testing.assert_allclose(r['within'],np.diag([4/3,0]))
        np.testing.assert_allclose(r['between'],np.diag([0,4/3]))
        np.testing.assert_allclose(r['within']+r['between'],r['total'])
        self.assertAlmostEqual(r['between_trace_share'],.5)
        self.assertAlmostEqual(covariance_partition(p*[1,2],[0,0,1,1])['between_trace_share'],.8)
        other=covariance_partition((p+[7,-3])[[3,0,2,1]],[1,0,1,0])
        for key in ('total','within','between'):np.testing.assert_allclose(other[key],r[key])
        with self.assertRaises(ReproductionError):covariance_partition(p,[0])

    def test_steps_and_rigid_distances(self):
        p=np.array([[0,0,0],[3,4,0],[6,8,0]],float)
        np.testing.assert_allclose(step_lengths(p),[5,5])
        points=np.array([[[0,0,0],[3,4,0],[0,0,2]]]*3,float)
        base=pair_distances(points,[(0,1),(0,2)])
        np.testing.assert_allclose(base,[[5,2]]*3)
        q=Rotation.from_euler('z',np.array([0,30,60])[:,None],degrees=True).as_matrix()
        transformed=np.einsum('nij,nmj->nmi',q,points)+[9,2,-3]
        np.testing.assert_allclose(pair_distances(transformed,[(0,1),(0,2)]),base)
        with self.assertRaises(ReproductionError):pair_distances(points,[(0,0)])

    def test_body_rotation_removal_without_changing_norm(self):
        q=Rotation.from_euler('z',np.array([0,30,60,90])[:,None],degrees=True).as_matrix()
        base=np.array([[0,0,0],[2,0,0],[0,1,0],[.5,-1,0]])
        points=np.einsum('nij,mj->nmi',q,base)+[5,-3,2]
        result=body_relative(points[:,0],points[:,1],points[:,2],points[:,3])
        np.testing.assert_allclose(result,[[1.5,0,-1]]*4,atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(result,axis=1),np.linalg.norm(points[:,1]-points[:,3],axis=1))
        self.assertGreater(np.var((points[:,1]-points[:,3])[:,0]),.1)
        with self.assertRaises(ValueError):body_relative(points[:,0],points[:,0],points[:,2],points[:,3])


if __name__=='__main__':unittest.main()
