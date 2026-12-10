"""Synthetic signal-unit acceptance; BA coefficients and analytic answers are oracles."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[2]
sys.path.insert(0, str(UNIT/'tools'))
spec = importlib.util.spec_from_file_location('robustness_signals_inputs', HERE/'inputs.py')
inputs = importlib.util.module_from_spec(spec);spec.loader.exec_module(inputs)
target = os.environ.get('ROBUSTNESS_SIGNALS_MODULE')
if target:
    spec = importlib.util.spec_from_file_location('signal_target_under_check', target)
    m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
else:
    import motion_time_robustness_signals as m
BASE_FILTER = dict(order=2, cutoff_hz=12.468827930174562, padtype='odd', padlen=9)
CONFIG = dict(filter=BASE_FILTER)
BRANCHES = json.loads((HERE.parent/'PARAMETERS_PROPOSAL.json').read_text(encoding='utf-8'))['phase_secondary']['filter_sensitivity']['branches']


class SpecAnswers(unittest.TestCase):
    def test_known_velocity_and_native_axis(self):
        for fs in (50,100,180,200,250):
            for velocity, expected in (((0,0,0),0),((3,4,0),5),((.5,0,0),.5),((0,0,7),0)):
                p,r,lo,hi = inputs.translation(fs=fs,velocity=velocity)
                for subset in ((0,1,2),(0,1),(0,2),(1,2)):
                    result = m.subset_speed(p,r,fs,lo,hi,1,CONFIG,subset)
                    self.assertGreater(len(result['speed'][fs:-fs]),0)
                    np.testing.assert_allclose(result['speed'][fs:-fs],expected,atol=1e-3)
                    self.assertEqual(len(result['speed']),hi-lo-1)
                    self.assertEqual(result['raw_indices'],[lo,hi])
                    self.assertEqual(result['interval_indices'],[lo,hi-1])
                    self.assertEqual(result['exposure_s'],(hi-lo-1)/fs)

    def test_source_unit_conversion(self):
        p,r,lo,hi = inputs.translation()
        one = m.subset_speed(p,r,100,lo,hi,1,CONFIG)
        scaled = m.subset_speed(p/1000,r,100,lo,hi,1000,CONFIG)
        np.testing.assert_allclose(one['speed'],scaled['speed'],atol=1e-8,rtol=1e-8)
        np.testing.assert_allclose(one['centroid_xy_mm'],scaled['centroid_xy_mm'],atol=1e-8,rtol=1e-8)

    def test_all_three_required_for_pair(self):
        p,r,lo,hi = inputs.translation();p[0] = np.nan
        m.subset_speed(p,r,100,lo,hi,1,CONFIG,(0,1))
        p[lo,2,0] = np.nan
        with self.assertRaises(ValueError):m.subset_speed(p,r,100,lo,hi,1,CONFIG,(0,1))
        p,r,lo,hi = inputs.translation();r[lo,2] = -1
        with self.assertRaises(ValueError):m.subset_speed(p,r,100,lo,hi,1,CONFIG,(0,1))

    def test_centered_rotation_is_not_marker_noise(self):
        p,r,lo,hi = inputs.rotation()
        full = m.subset_speed(p,r,100,lo,hi,1,CONFIG)
        pair = m.subset_speed(p,r,100,lo,hi,1,CONFIG,(0,1))
        self.assertLess(float(full['speed'].max()),1e-9)
        np.testing.assert_allclose(pair['speed'][100:-100],2,atol=1e-3)


class SignalChecks(unittest.TestCase):
    def test_independent_ba_oracle_all_branches(self):
        p,r,lo,hi = inputs.translation()
        t = np.arange(len(p))/100
        p += np.sin(7*t)[:,None,None]*np.array([.5,1,0])
        rows = m.filter_branches(p,r,100,lo,hi,1,BRANCHES)
        self.assertEqual([x['id'] for x in rows],[b['id'] for b in BRANCHES])
        for row, f in zip(rows, BRANCHES):
            self.assertEqual(row['status'],'COMPUTED_PROVISIONAL')
            b,a = signal.butter(f['order'],f['cutoff_hz'],fs=100)
            xy = signal.filtfilt(b,a,p[lo:hi,:,:2].mean(axis=1),axis=0,padtype=f['padtype'],padlen=f['padlen'])
            oracle = np.array([100*np.hypot(*(xy[i+1]-xy[i])) for i in range(len(xy)-1)])
            np.testing.assert_allclose(row['result']['speed'],oracle,atol=1e-8,rtol=1e-8)

    def test_baseline_exact_legacy_windows(self):
        from motion_time_structure import marker_speed
        for fs in (100,200):
            for seconds in (20,150):
                p,r,lo,hi = inputs.translation(fs,seconds)
                new = m.subset_speed(p,r,fs,lo,hi,1,CONFIG)
                old = marker_speed(p,r,fs,lo+1,seconds,1,dict(CONFIG,minimum_move_s=.1))
                for key in ('speed','centroid_xy_mm','filtered_mm','filter_sos'):
                    np.testing.assert_array_equal(new[key],old[key])

    def test_once_per_branch_and_input_immutability(self):
        p,r,lo,hi = inputs.translation();before_p=p.copy();before_r=r.copy()
        with patch.object(m.signal,'sosfiltfilt',wraps=signal.sosfiltfilt) as spy:
            m.subset_speed(p,r,100,lo,hi,1,CONFIG)
            self.assertEqual(spy.call_count,1)
        with patch.object(m.signal,'sosfiltfilt',wraps=signal.sosfiltfilt) as spy:
            m.filter_branches(p,r,100,lo,hi,1,BRANCHES)
            self.assertEqual(spy.call_count,len(BRANCHES))
        np.testing.assert_array_equal(p,before_p);np.testing.assert_array_equal(r,before_r)

    def test_invariances(self):
        p,r,lo,hi = inputs.translation();p[:,:,0] += np.sin(np.arange(len(p))/11)[:,None]
        original = m.subset_speed(p,r,100,lo,hi,1,CONFIG)['speed']
        shift = m.subset_speed(p+[100,-40,70],r,100,lo,hi,1,CONFIG)['speed']
        rot = np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        rotated = m.subset_speed(p@rot,r,100,lo,hi,1,CONFIG)['speed']
        permute = m.subset_speed(p[:,[2,0,1]],r,100,lo,hi,1,CONFIG)['speed']
        for other in (shift,rotated,permute):np.testing.assert_allclose(other,original,atol=1e-8,rtol=1e-8)

    def test_unsupported_is_not_invalid_source(self):
        p,r,lo,hi = inputs.translation(fs=30)
        rows = m.filter_branches(p,r,30,lo,hi,1,BRANCHES)
        by = {v['id']:v for v in rows}
        self.assertEqual(set(by),set(b['id'] for b in BRANCHES))
        self.assertEqual(by['baseline']['status'],'COMPUTED_PROVISIONAL')
        self.assertEqual(by['cutoff_20']['status'],'NOT_SUPPORTED')
        self.assertIsNone(by['cutoff_20']['result'])
        rows = m.filter_branches(p,r,30,lo,lo+12,1,BRANCHES)
        self.assertEqual(next(v for v in rows if v['id']=='padlen_21')['status'],'NOT_SUPPORTED')
        p[lo,2,0] = np.nan
        with self.assertRaises(ValueError):m.filter_branches(p,r,30,lo,hi,1,[BRANCHES[2]])

    def test_invalid_inputs_and_configuration(self):
        p,r,lo,hi = inputs.translation()
        for fs in (0,-1,np.nan,np.inf,True):
            with self.assertRaises(ValueError):m.subset_speed(p,r,fs,lo,hi,1,CONFIG)
        for scale in (0,-1,np.nan,True):
            with self.assertRaises(ValueError):m.subset_speed(p,r,100,lo,hi,scale,CONFIG)
        for window in ((-1,hi),(lo,hi+100),(lo+.5,hi),(True,hi),(lo,lo+1)):
            with self.assertRaises(ValueError):m.subset_speed(p,r,100,*window,1,CONFIG)
        for subset in ((0,),(0,0),(0,3),(True,1),(),(0,1,2,3)):
            with self.assertRaises(ValueError):m.subset_speed(p,r,100,lo,hi,1,CONFIG,subset)
        for f in (dict(BASE_FILTER,order=0),dict(BASE_FILTER,cutoff_hz=0),dict(BASE_FILTER,padlen=-1),dict(BASE_FILTER,padtype='invalid')):
            with self.assertRaises(ValueError):m.subset_speed(p,r,100,lo,hi,1,dict(filter=f))
        with self.assertRaises(ValueError):m.filter_branches(p,r,100,lo,hi,1,[BRANCHES[0],BRANCHES[0]])
        with self.assertRaises(ValueError):m.filter_branches(p,r,100,lo,hi,1,[dict(id='bad',cutoff_hz=2)])

    def test_numeric_failure_is_not_filter_unsupported(self):
        p,r,lo,hi = inputs.translation();p[:] = 1e308
        with np.errstate(over='ignore',invalid='ignore'):
            with self.assertRaisesRegex(ValueError,'NONFINITE_FILTER_OUTPUT'):
                m.subset_speed(p,r,100,lo,hi,10,CONFIG)
            with self.assertRaisesRegex(ValueError,'NONFINITE_FILTER_OUTPUT'):
                m.filter_branches(p,r,100,lo,hi,10,BRANCHES)

    def test_no_velocity_window_rejected_even_without_padding(self):
        p,r,lo,hi = inputs.translation()
        config = dict(filter=dict(BASE_FILTER,padlen=0))
        with self.assertRaisesRegex(ValueError,'INVALID_RAW_WINDOW'):
            m.subset_speed(p,r,100,lo,lo+1,1,config)


if __name__ == '__main__':unittest.main(verbosity=2)
