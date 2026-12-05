"""Synthetic known answers for reversing a ratio and its confidence interval."""
from decimal import Decimal,localcontext
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from emg_condition_fcr_group_plot import convert_ratios,orient_ratios


class ReversedRatioTests(unittest.TestCase):
    def test_known_answers_are_reciprocals_not_sign_flips(self):
        r,lo,hi=orient_ratios([.5,1.,2.,.8],[.5,1.,2.,.8],[.5,1.,2.,.8],'B-over-others')
        np.testing.assert_allclose(convert_ratios(r),[100.,0.,-50.,25.],rtol=0,atol=1e-12)

    def test_interval_bound_order_with_independent_decimal_oracle(self):
        r,lo,hi=orient_ratios([.8],[.5],[1.],'B-over-others')
        with localcontext() as c:
            c.prec=50
            expected=[float(Decimal(1)/Decimal(v)) for v in ('.8','1','.5')]
        np.testing.assert_allclose([r[0],lo[0],hi[0]],expected,rtol=0,atol=1e-12)
        self.assertLessEqual(lo[0],r[0]);self.assertLessEqual(r[0],hi[0])

    def test_roundtrip_and_same_people_log_mean(self):
        b=np.array([10.,100.,20.]);other=np.array([5.,200.,30.])
        forward=np.exp2(np.mean(np.log2(other/b)))
        ratio,lo,hi=orient_ratios([forward],[forward/2],[forward*3],'B-over-others')
        self.assertAlmostEqual(ratio[0],np.exp2(np.mean(np.log2(b/other))),places=13)
        original=orient_ratios(ratio,lo,hi,'B-over-others')
        np.testing.assert_allclose([v[0] for v in original],[forward,forward/2,forward*3],rtol=1e-12)

    def test_original_orientation_stays_available_and_copies_inputs(self):
        raw=np.array([.5,1.,2.]);r,lo,hi=orient_ratios(raw,raw,raw)
        np.testing.assert_allclose(convert_ratios(r),[-50.,0.,100.])
        r[0]=100.;self.assertEqual(raw[0],.5)

    def test_invalid_values_intervals_and_direction_rejected(self):
        for invalid in (0.,-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):orient_ratios([invalid],[invalid],[invalid],'B-over-others')
        with self.assertRaises(ValueError):orient_ratios([1.],[2.],[3.],'B-over-others')
        with self.assertRaises(ValueError):orient_ratios([1.,2.],[.5],[3.],'B-over-others')
        with self.assertRaises(ValueError):orient_ratios([1.],[.5],[2.],'unknown')


if __name__=='__main__':unittest.main()
