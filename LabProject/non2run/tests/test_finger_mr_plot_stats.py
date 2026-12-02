"""Analytic slope confidence bands and family adjustment."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.stats import norm
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from finger_mr_plot_stats import effect_band


class BandTests(unittest.TestCase):
    def test_negative_zero_positive_known_answer(self):
        r=effect_band([-2,0,2],3,.5)
        np.testing.assert_array_equal(r['estimate'],[-6,0,6])
        np.testing.assert_allclose(r['lower'],[-6-norm.ppf(.975),0,6-norm.ppf(.975)])
        np.testing.assert_allclose(r['upper'],[-6+norm.ppf(.975),0,6+norm.ppf(.975)])
        self.assertTrue(np.all(r['lower']<=r['upper']))

    def test_family_and_rejection(self):
        a=effect_band([-1,1],2,.3);b=effect_band([-1,1],2,.3,3)
        self.assertTrue(np.all(b['upper']>a['upper']))
        np.testing.assert_allclose(b['upper']-b['estimate'],.3*norm.ppf(1-.05/6))
        for args in (([np.nan],1,1),([1],1,-1),([1],1,1,0),([1],1,1,True)):
            with self.assertRaises(ValueError):effect_band(*args)


if __name__=='__main__':unittest.main()
