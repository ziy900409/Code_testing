"""Pure synthetic acceptance and independent scalar/statistics checks."""
import copy
import importlib.util
import math
import os
from pathlib import Path
import statistics
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[2]
TARGET = Path(os.environ.get('ROBUSTNESS_SUMMARIES_MODULE', str(UNIT/'tools/motion_time_robustness_summaries.py')))
spec = importlib.util.spec_from_file_location('summary_target', TARGET)
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
fixture_spec = importlib.util.spec_from_file_location('summary_synthetic_inputs', HERE/'inputs.py')
fixture = importlib.util.module_from_spec(fixture_spec);fixture_spec.loader.exec_module(fixture)


class ReferenceContract(unittest.TestCase):
    def test_closed_band_denominator(self):
        z = m.near_threshold([4, 5, 6, 8], 100, [5], [.2])[0]
        self.assertEqual(z['near_intervals'], 3)
        self.assertEqual(z['near_fraction'], .75)
        self.assertEqual(z['equal_threshold_intervals'], 1)
        self.assertEqual(z['intervals'], 4)
        self.assertEqual(z['exposure_s'], .04)

    def test_native_time_and_offset(self):
        s = [0, 0, 10, 10, 0, 0, 10, 10, 10, 10]
        mask = [False, False, True, True, False, False, True, True, True, True]
        for fs in (50, 100, 180, 200, 250):
            z = m.time_bins(s, mask, fs, offset=13)
            self.assertEqual([x['raw_interval'] for x in z], [[13,16],[16,19],[19,23]])
            self.assertAlmostEqual(sum(x['exposure_s'] for x in z), 10/fs)
            self.assertAlmostEqual(sum(x['low_time_s'] for x in z), 4/fs)
            self.assertAlmostEqual(z[0]['time_interval_s'][0], 13/fs)

    def test_sample_sd(self):
        z = m.repeatability(fixture.rows(), [1, 2])['available']
        selected = next(x for x in z if x['threshold_mm_s'] == 1 and x['metric'] == 'moving_speed_median')
        self.assertEqual(selected['n'], 3)
        self.assertEqual(selected['mean'], statistics.mean([10,20,30]))
        self.assertEqual(selected['sample_sd'], statistics.stdev([10,20,30]))
        skew = fixture.rows()
        for row in skew:
            row['moving_speed_median']={'alpha':10.,'bravo':10.,'charlie':70.}[row['job_id']]
        means=m.repeatability(skew,[1,2])['available']
        self.assertEqual(next(x for x in means if x['metric']=='moving_speed_median')['mean'],30.)


class SummaryChecks(unittest.TestCase):
    def test_bandwidth_sweep_and_empty(self):
        z = m.near_threshold([4,5,6,8], 200, [5], [0,.1,.2])
        self.assertEqual([x['near_fraction'] for x in z], [.25,.25,.75])
        self.assertEqual([x['near_time_s'] for x in z], [1/200,1/200,3/200])
        empty = m.near_threshold([],100,[5],[.1])[0]
        self.assertEqual(empty['status'],'EMPTY_SPEED_INTERVALS')
        self.assertIsNone(empty['near_fraction'])

    def test_available_common_and_reason(self):
        rows = fixture.rows();rows[-1]['moving_speed_median'] = None;rows[-1]['reason'] = 'SYNTHETIC_NO_MOVING'
        z = m.repeatability(rows,[1,2])
        a = next(x for x in z['available'] if x['threshold_mm_s']==1 and x['metric']=='moving_speed_median')
        c = next(x for x in z['common'] if x['threshold_mm_s']==1 and x['metric']=='moving_speed_median')
        self.assertEqual(a['n'],3);self.assertEqual(c['n'],2)
        self.assertEqual(c['recording_ids'],['alpha','bravo'])
        self.assertEqual(c['excluded_recording_ids'],['charlie'])
        self.assertEqual(c['sample_sd'],statistics.stdev([10,20]))
        self.assertTrue(any(x['source_reason']=='SYNTHETIC_NO_MOVING' for x in z['missing']))
        low = next(x for x in z['common'] if x['metric']=='low_speed_fraction')
        self.assertEqual(low['n'],3)

    def test_single_zero_and_missing_threshold(self):
        rows = [dict(r) for r in fixture.rows() if r['job_id']=='alpha']
        for r in rows:r['task']='GridShot'
        z = m.repeatability(rows,[1,2])
        self.assertTrue(all(x['sample_sd'] is None and x['status']=='NOT_ESTIMABLE_NO_REPEATS' for x in z['available']))
        for r in rows:r['moving_speed_median']=None
        z=m.repeatability(rows,[1,2])
        self.assertTrue(all(x['n']==0 and x['sample_sd'] is None and x['mean'] is None for x in z['available'] if x['metric']=='moving_speed_median'))
        missing=m.repeatability(fixture.rows()[:-1],[1,2])
        self.assertTrue(any(x['reason']=='MISSING_THRESHOLD_ROW' for x in missing['missing']))

    def test_grouping_and_pair_unit(self):
        rows = fixture.rows();other = copy.deepcopy(rows)
        for r in other:r['condition']='I';r['job_id']='other_'+r['job_id'];r['moving_speed_median']+=100
        z=m.repeatability(rows+other,[1,2]);self.assertEqual(len(z['available']),8)
        means={x['condition']:x['mean'] for x in z['available'] if x['metric']=='moving_speed_median' and x['threshold_mm_s']==1}
        self.assertEqual(means,{'B':20.,'I':120.})
        a=next(x for x in z['available'] if x['condition']=='B' and x['metric']=='moving_speed_median')
        self.assertEqual(a['n_pairs'],3);self.assertEqual(a['n_unique_recordings'],3)
        self.assertTrue(all(p['pairs_are_independent_samples'] is False for p in z['pairs']))

    def test_order_reversal_ties_missing(self):
        rows=[r for r in fixture.rows() if r['job_id']!='charlie']
        for r in rows:
            if r['threshold_mm_s']==2:r['moving_speed_median']=30-r['moving_speed_median']
        z=m.compare_recordings(rows,[1,2]);a=next(x for x in z if x['metric']=='moving_speed_median')
        self.assertEqual(a['status'],'ORDER_REVERSED');self.assertEqual((a['sign_a'],a['sign_b']),(1,-1))
        for r in rows:r['moving_speed_median']=10
        self.assertEqual(next(x for x in m.compare_recordings(rows,[1,2]) if x['metric']=='moving_speed_median')['status'],'TIE_BOTH')
        rows[-1]['moving_speed_median']=None
        self.assertEqual(next(x for x in m.compare_recordings(rows,[1,2]) if x['metric']=='moving_speed_median')['status'],'NOT_ESTIMABLE')

    def test_global_mask_median_and_empty_bins(self):
        z=m.time_bins([0,10],[True,True],100,offset=17)
        self.assertEqual(z[0]['status'],'EMPTY_TIME_BIN');self.assertIsNone(z[0]['low_speed_fraction'])
        self.assertEqual(z[1]['moving_speed_median'],0.)
        self.assertEqual(z[1]['moving_intervals'],1)
        self.assertEqual(z[2]['moving_speed_median'],10.)
        e=m.time_bins([],[],100)
        self.assertTrue(all(x['status']=='EMPTY_TIME_BIN' for x in e))
        long=m.time_bins([10]*5+[30]*2,[True]*7,100,num_bins=2)
        self.assertNotEqual(statistics.mean(x['moving_speed_median'] for x in long), statistics.median([10]*5+[30]*2))
        self.assertEqual(m.time_bins([10,10,30],[True]*3,100,num_bins=1)[0]['moving_speed_median'],10.)

    def test_invariance_reordering_and_input_not_mutated(self):
        rows=fixture.rows();before=copy.deepcopy(rows)
        self.assertEqual(m.repeatability(rows,[1,2]),m.repeatability(list(reversed(rows)),[2,1]))
        self.assertEqual(rows,before)
        s=np.array([0,0,10,10],float);mask=np.array([False,True,True,True]);a=s.copy();b=mask.copy()
        m.time_bins(s,mask,100);np.testing.assert_array_equal(s,a);np.testing.assert_array_equal(mask,b)

    def test_invalid_inputs_and_ignored_score(self):
        for s,fs in (([1,np.nan],100),([-1,1],100),([1],0),([1],'bad'),([1],1+1j),([1+1j],100),([True],100)):
            with self.assertRaises(ValueError):m.near_threshold(s,fs,[5],[.1])
        with self.assertRaises(ValueError):m.time_bins([1],[True,False],100)
        with self.assertRaises(ValueError):m.time_bins([1],[2],100)
        with self.assertRaises(ValueError):m.time_bins([1],[True],100,offset=-1)
        with self.assertRaises(ValueError):m.repeatability(fixture.rows()+[fixture.rows()[0]],[1,2])
        rows=fixture.rows();rows[0]['fs']=200
        with self.assertRaises(ValueError):m.repeatability(rows,[1,2])
        class NoScore(dict):
            def get(self,key,*args):
                if key=='Score':raise AssertionError('Score access')
                return super().get(key,*args)
            def __getitem__(self,key):
                if key=='Score':raise AssertionError('Score access')
                return super().__getitem__(key)
        m.repeatability([NoScore(r,Score=object()) for r in fixture.rows()],[1,2])


if __name__=='__main__':unittest.main(verbosity=2)
