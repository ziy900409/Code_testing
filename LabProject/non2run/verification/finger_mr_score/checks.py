"""New MR contracts and an independent scipy-distance oracle."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.distance import cosine
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path[:0]=[str(UNIT/'tools'),str(UNIT/'tests')]
from test_finger_mr_angle import MRTests
from test_finger_mr_cohort import CohortTests
from test_finger_mr_plot_stats import BandTests
import finger_mr_angle as mr


class IndependentMR(unittest.TestCase):
    def test_distance_and_fourth_point(self):
        n=2000;p=np.zeros((n,4,3));p[:,1]=[2,0,0];p[:,2]=[5,3,1]
        t=np.arange(n)/100;p[:,3]=p[:,2]+np.column_stack((np.ones(n),2+.1*np.sin(t),.4*np.cos(t)))
        w=mr.window_four(p,np.zeros((n,4)),100,1,mr.ROLES,['invented']*4,'invented',np.repeat(np.arange(n)[:,None],4,axis=1))
        r=mr.analyse_four(w,mr.FILTER)
        oracle=np.array([np.degrees(np.arccos(np.clip(1-cosine(u,v),-1,1))) for u,v in zip(r['u'],r['v'])])
        np.testing.assert_allclose(r['angles'],oracle,atol=1e-7)
        self.assertAlmostEqual(r['mean_angle'],oracle.mean(),places=8)
        print('PASS MR cosine-distance oracle; maximum degrees error =',float(np.max(abs(r['angles']-oracle))))


def suite():
    return unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in (MRTests,CohortTests,BandTests,IndependentMR))


if __name__=='__main__':
    r=unittest.TextTestRunner(verbosity=1).run(suite());raise SystemExit(0 if r.wasSuccessful() else 1)
