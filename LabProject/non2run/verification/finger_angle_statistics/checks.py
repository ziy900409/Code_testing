"""Independent scalar REML oracle and hand-computable within slope checks."""
from pathlib import Path
import sys
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(UNIT/'tools'),str(UNIT/'tests')]
from finger_angle_statistics import decompose,fit_association
from test_finger_angle_statistics import synthetic_table,StatisticsTests
from oracle import block_reml


class IndependentStatistics(unittest.TestCase):
    def test_profile_reml_and_ci(self):
        frame=decompose(synthetic_table())
        for adjusted in (False,True):
            r=fit_association(frame.to_dict('records'),'Score',adjusted)
            self.assertEqual(r['status'],'SUCCESS')
            o=block_reml(r['design'],r['response'],frame.subject.to_numpy())
            beta=np.array([c['estimate'] for c in r['coefficients'].values()])
            ci=np.array([c['ci95'] for c in r['coefficients'].values()])
            np.testing.assert_allclose(beta,o['beta'],atol=1e-6)
            np.testing.assert_allclose(ci,o['ci'],atol=2e-5,rtol=2e-5)
            self.assertAlmostEqual(r['residual_variance'],o['sigma2'],places=4)
            np.testing.assert_allclose(r['variance_ratio'],o['rho'],rtol=2e-4)
            print('PASS scalar-profile REML / block GLS adjusted =',adjusted,'max beta error =',float(np.max(abs(beta-o['beta']))))


def suite():
    r=unittest.TestSuite()
    r.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(StatisticsTests))
    r.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(IndependentStatistics))
    return r


if __name__=='__main__':
    r=unittest.TextTestRunner(verbosity=1).run(suite())
    raise SystemExit(0 if r.wasSuccessful() else 1)
