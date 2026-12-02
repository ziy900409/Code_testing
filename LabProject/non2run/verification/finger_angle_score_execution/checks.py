"""Independent scalar/cosine distance acceptance of synthetic four-point results."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.distance import cosine

UNIT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(UNIT/'tools'),str(UNIT/'tests')]
from finger_angle_score import analyse_four,window_four,FILTER,pair_records,locate_four,ROLES
from test_finger_angle_score import fixture,calculate,FourMarkerTests


class IndependentAngle(unittest.TestCase):
    def test_distance_oracle(self):
        f=fixture(37)
        f['points'][:,3,2]+=.4*np.sin(np.arange(len(f['points']))/10)
        r=calculate(f)
        oracle=np.array([np.degrees(np.arccos(np.clip(1-cosine(a,b),-1,1))) for a,b in zip(r['u'],r['v'])])
        np.testing.assert_allclose(r['angles'],oracle,atol=1e-7)
        self.assertAlmostEqual(r['mean_angle'],oracle.mean(),places=9)
        self.assertAlmostEqual(r['sd_angle'],oracle.std(ddof=0),places=9)
        print('PASS cosine-distance oracle; max absolute degrees error =',float(np.max(abs(r['angles']-oracle))))


def suite():
    result=unittest.TestSuite()
    result.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(FourMarkerTests))
    result.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(IndependentAngle))
    return result


if __name__=='__main__':
    r=unittest.TextTestRunner(verbosity=1).run(suite())
    raise SystemExit(0 if r.wasSuccessful() else 1)
