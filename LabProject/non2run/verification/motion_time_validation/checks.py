"""Synthetic acceptance. No participant inputs; independent BA and scalar oracles."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
import motion_time_validation as m
import motion_time_structure as prior
CONFIG = json.loads((HERE/'analysis_config_02.json').read_text(encoding='utf-8'))


def fixture(fs=100, seconds=4, offset=13, velocity=10):
    t = np.arange(round(fs*seconds)+offset+11)/fs
    base = np.array([[0, 0, 0], [30, 0, 2], [0, 20, 1.]])
    p = base[None]+t[:, None, None]*np.array([velocity, 0, 0])
    return p, np.zeros(p.shape[:2]), offset, offset+round(fs*seconds)


def reference(fs=100, lo=13, hi=413, speed=10):
    return dict(recording_id='synthetic', c3d_sha256='a'*64, independent=True,
        evidence_verified=True, processing_state='raw', system='Vicon', split='acceptance',
        configuration_id='synthetic', compatibility='same_verified',
        position_resolution_mm=.001, time_resolution_s=.0001,
        speed_uncertainty_mm_s=.001, sync_uncertainty_s=.0001,
        sync=dict(scale=1., offset_s=0., anchors=[
            dict(reference_s=lo/fs, c3d_s=lo/fs, role='fit'),
            dict(reference_s=(hi-1)/fs, c3d_s=(hi-1)/fs, role='fit'),
            dict(reference_s=(lo+hi-1)/2/fs, c3d_s=(lo+hi-1)/2/fs, role='check')]),
        segments=[dict(start_s=lo/fs-.01, end_s=(hi-1)/fs+.01, speed_mm_s=speed,
            stationary_confirmed=speed == 0, displacement_confirmed=speed > 0)],
        scenarios=['stationary' if speed == 0 else 'slow' if speed < 5 else 'fast'])


def metadata(fs=100, lo=13, hi=413):
    return dict(c3d_sha256='a'*64, fs=fs, raw_indices=[lo, hi],
                system='Vicon', configuration_id='synthetic')


def scan_oracle(values, fs, threshold, minimum=.1, gap=.05):
    mask = [x > threshold for x in values]
    for pass_no in (0, 1):
        snapshot = mask[:]
        i = 0
        while i < len(mask):
            j = i+1
            while j < len(mask) and snapshot[j] == snapshot[i]:
                j += 1
            merge = pass_no == 0 and not snapshot[i] and i > 0 and j < len(mask) and (j-i)/fs < gap-1e-12
            remove = pass_no == 1 and snapshot[i] and (j-i)/fs < minimum-1e-12
            if merge or remove:
                mask[i:j] = [merge]*(j-i)
            i = j
    return np.array(mask, bool)


class SummaryContract(unittest.TestCase):
    def test_denominator_origin(self):
        z = m.summarize(np.r_[[0]*20, [10]*20], 100, 5, CONFIG, 13)
        self.assertEqual(z['low_speed_fraction'], .5)
        self.assertEqual(z['moving_speed_median'], 10)
        self.assertEqual(z['exposure_s'], .4)
        self.assertEqual([x['raw_interval'] for x in z['segments']], [[13, 33], [33, 53]])
        self.assertEqual(z['segments'][1]['time_interval_s'], [.33, .53])

    def test_equality_short_and_gap(self):
        for values in ([5]*10, [10]*9, [10]*10, [10]*20+[0]*4+[10]*20,
                       [10]*20+[0]*5+[10]*20, [0]*2+[10]*20+[0]*2):
            z = m.summarize(values, 100, 5, CONFIG, 13)
            mask = scan_oracle(values, 100, 5)
            self.assertEqual(z['low_speed_fraction'], sum(not x for x in mask)/len(values))
            self.assertEqual(z['moving_speed_median'], float(np.median(np.asarray(values)[mask])) if mask.any() else None)

    def test_pooled_median(self):
        z = m.summarize([10]*50+[0]*20+[30]*20, 100, 5, CONFIG)
        self.assertEqual(z['moving_speed_median'], 10)
        self.assertAlmostEqual(z['low_speed_fraction'], 20/90)

    def test_random_native_fs(self):
        rng = np.random.default_rng(92)
        for fs in (50, 100, 180, 250):
            s = rng.choice([0, 5, 10], 1000)
            z = m.summarize(s, fs, 5, CONFIG, 17)
            self.assertEqual(z['low_speed_fraction'], float((~scan_oracle(s, fs, 5)).mean()))
            self.assertEqual(sum(b['raw_interval'][1]-b['raw_interval'][0] for b in z['segments']), len(s))


class RawSignal(unittest.TestCase):
    def test_analytic_speeds(self):
        for fs in (50, 100, 180, 250):
            for speed in (0, .5, 10, 60):
                p, r, lo, hi = fixture(fs, velocity=speed)
                z = m.raw_speed(p, r, fs, lo, hi, 1, CONFIG)
                np.testing.assert_allclose(z['speed'][fs:-fs], speed, atol=1e-3)
                self.assertEqual(len(z['speed']), hi-lo-1)
                self.assertAlmostEqual(z['exposure_s'], (hi-lo-1)/fs)

    def test_ba_units_and_single_filter(self):
        p, r, lo, hi = fixture()
        p[:, :, 1] += np.sin(np.arange(len(p))/100*9)[:, None]
        z = m.raw_speed(p, r, 100, lo, hi, 1, CONFIG)
        b, a = signal.butter(2, CONFIG['filter']['cutoff_hz'], fs=100)
        xy = signal.filtfilt(b, a, p[lo:hi, :, :2].mean(axis=1), axis=0, padtype='odd', padlen=9)
        oracle = np.hypot(*np.diff(xy, axis=0).T)*100
        np.testing.assert_allclose(z['speed'], oracle, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(m.raw_speed(p/10, r, 100, lo, hi, 10, CONFIG)['speed'], z['speed'], atol=1e-8)
        with patch.object(m.signal, 'sosfiltfilt', wraps=signal.sosfiltfilt) as filt:
            m.raw_speed(p, r, 100, lo, hi, 1, CONFIG)
            self.assertEqual(filt.call_count, 1)

    def test_old_window_equivalence(self):
        for seconds in (20, 150):
            p, r, lo, hi = fixture(seconds=seconds)
            z = m.raw_speed(p, r, 100, lo, hi, 1, CONFIG)
            old = prior.marker_speed(p, r, 100, lo+1, seconds, 1, CONFIG)
            np.testing.assert_array_equal(z['speed'], old['speed'])

    def test_missing_and_bounds(self):
        p, r, lo, hi = fixture()
        p[0] = np.nan
        m.raw_speed(p, r, 100, lo, hi, 1, CONFIG)
        p[lo, 0, 0] = np.nan
        with self.assertRaises(ValueError): m.raw_speed(p, r, 100, lo, hi, 1, CONFIG)
        p, r, lo, hi = fixture()
        r[lo, 2] = -1
        with self.assertRaises(ValueError): m.raw_speed(p, r, 100, lo, hi, 1, CONFIG)
        for bad in ((-1, hi), (lo, hi+100), (lo, lo+8), (lo+.5, hi)):
            with self.assertRaises(ValueError): m.raw_speed(p, r*0, 100, *bad, 1, CONFIG)
        with self.assertRaises(ValueError): m.raw_speed(p, r*0, 100, lo, hi, 1, CONFIG, 'filtered')

    def test_horizontal_and_invariance(self):
        p, r, lo, hi = fixture(velocity=0)
        p[:, :, 2] += np.arange(len(p))[:, None]
        z = m.raw_speed(p, r, 100, lo, hi, 1, CONFIG)
        self.assertLess(float(z['speed'].max()), 1e-9)
        q = p[:, [2, 0, 1]]+[100, -90, 40]
        np.testing.assert_allclose(m.raw_speed(q, r, 100, lo, hi, 1, CONFIG)['speed'], z['speed'], atol=1e-8)

    def test_common_translation_blindness(self):
        p, r, lo, hi = fixture(velocity=0)
        rng = np.random.default_rng(2)
        common = rng.normal(0, .1, (len(p), 1, 3))
        independent = rng.normal(0, .1, p.shape)
        q = p+common
        np.testing.assert_allclose(np.linalg.norm(q[:, 0]-q[:, 1], axis=1), np.linalg.norm(p[:, 0]-p[:, 1], axis=1))
        self.assertGreater(float(m.raw_speed(q, r, 100, lo, hi, 1, CONFIG)['speed'].mean()), .01)
        self.assertGreater(float(m.raw_speed(p+independent, r, 100, lo, hi, 1, CONFIG)['speed'].mean()), .01)


class ReferenceGate(unittest.TestCase):
    def test_good_and_identity(self):
        ref = reference()
        self.assertEqual(m.reference_quality(ref, metadata(), CONFIG)['blockers'], [])
        ref['c3d_sha256'] = 'b'*64
        self.assertIn('C3D_IDENTITY_UNVERIFIED', m.reference_quality(ref, metadata(), CONFIG)['blockers'])

    def test_evidence_and_independence(self):
        for key in ('independent', 'evidence_verified'):
            ref = reference(); ref[key] = False
            self.assertTrue(m.reference_quality(ref, metadata(), CONFIG)['blockers'])
        ref = reference(speed=0); ref['segments'][0]['stationary_confirmed'] = False
        self.assertIn('STATIONARY_NOT_CONFIRMED', m.reference_quality(ref, metadata(), CONFIG)['blockers'])

    def test_mapping_error_coverage(self):
        ref = reference(); ref['sync']['anchors'][2]['c3d_s'] += .1
        self.assertIn('SYNC_RESIDUAL_EXCEEDS_BOUND', m.reference_quality(ref, metadata(), CONFIG)['blockers'])
        ref = reference(); ref['sync']['anchors'] = ref['sync']['anchors'][:2]
        self.assertIn('NO_INDEPENDENT_SYNC_CHECK', m.reference_quality(ref, metadata(), CONFIG)['blockers'])
        ref = reference(); ref['sync']['anchors'][0]['c3d_s'] += .02
        self.assertTrue(m.reference_quality(ref, metadata(), CONFIG)['blockers'])

    def test_precision_and_configuration(self):
        ref = reference(); ref['time_resolution_s'] = None
        self.assertIn('REFERENCE_PRECISION_UNSPECIFIED', m.reference_quality(ref, metadata(), CONFIG)['blockers'])
        ref = reference(); ref['compatibility'] = 'different_configuration'
        quality = m.reference_quality(ref, metadata(), CONFIG)
        self.assertEqual(quality['transfer_to_historical'], 'NOT_ESTABLISHED')
        cfg = copy.deepcopy(CONFIG); cfg['reference_requirements']['position_resolution_mm'] = .01
        ref['position_resolution_mm'] = 1
        self.assertIn('REFERENCE_PRECISION_INSUFFICIENT', m.reference_quality(ref, metadata(), cfg)['blockers'])

    def test_split_leakage(self):
        a = reference(); b = reference(); a['split'] = 'setting'
        self.assertIn('RECORDING_SPLIT_LEAKAGE', m.split_quality([a, b])['blockers'])
        b['c3d_sha256'] = 'b'*64
        self.assertEqual(m.split_quality([a, b])['blockers'], [])

    def test_below_threshold_not_false_negative(self):
        p, r, lo, hi = fixture(velocity=.5)
        z = m.raw_speed(p, r, 100, lo, hi, 1, CONFIG)
        result = m.compare(z, reference(speed=.5), metadata(), 5, CONFIG)
        self.assertEqual(result['raw_classification']['false_negative_intervals'], 0)
        self.assertEqual(result['raw_classification']['true_low_intervals'], hi-lo-1)
        self.assertTrue(result['displacement_present'])
        self.assertEqual(result['method_status'], 'PROVISIONAL_ACCEPTANCE_UNSET')

    def test_uncertain_threshold(self):
        p, r, lo, hi = fixture(velocity=5)
        result = m.compare(m.raw_speed(p, r, 100, lo, hi, 1, CONFIG), reference(speed=5), metadata(), 5, CONFIG)
        self.assertEqual(result['raw_classification']['eligible_intervals'], 0)
        self.assertIsNone(result['low_fraction_error'])

    def test_stationary_and_error(self):
        p, r, lo, hi = fixture(velocity=0)
        result = m.compare(m.raw_speed(p, r, 100, lo, hi, 1, CONFIG), reference(speed=0), metadata(), 5, CONFIG)
        self.assertEqual(result['false_moving_s_stationary'], 0)
        self.assertAlmostEqual(result['low_fraction_error'], 0)
        self.assertIsNone(result['moving_median_error_mm_s'])
        ref = reference(speed=0); ref['independent'] = False
        result = m.compare(m.raw_speed(p, r, 100, lo, hi, 1, CONFIG), ref, metadata(), 5, CONFIG)
        self.assertEqual(result['status'], 'NOT_ESTIMABLE_REFERENCE_INVALID')
        self.assertNotIn('low_fraction_error', result)

    def test_time_uncertainty_excludes_transition(self):
        p, r, lo, hi = fixture()
        ref = reference(); boundary = 2.13
        ref['segments'] = [dict(start_s=.13, end_s=boundary, speed_mm_s=0, stationary_confirmed=True, displacement_confirmed=False),
                           dict(start_s=boundary, end_s=4.12, speed_mm_s=10, stationary_confirmed=False, displacement_confirmed=True)]
        ref['sync_uncertainty_s'] = .02
        result = m.compare(m.raw_speed(p, r, 100, lo, hi, 1, CONFIG), ref, metadata(), 5, CONFIG)
        self.assertGreater(result['raw_classification']['uncertain_intervals'], 0)
        self.assertIsNone(result['low_fraction_error'])

    def test_exact_switch_and_boundaries(self):
        ref = reference(); ref.update(time_resolution_s=0, sync_uncertainty_s=0, speed_uncertainty_mm_s=0)
        ref['segments'] = [dict(start_s=.12, end_s=2.13, speed_mm_s=0, stationary_confirmed=True),
                           dict(start_s=2.13, end_s=4.13, speed_mm_s=10, displacement_confirmed=True)]
        raw = dict(speed=np.r_[[0]*200, [10]*199], raw_indices=[13, 413], fs=100)
        result = m.compare(raw, ref, metadata(), 5, CONFIG)
        self.assertAlmostEqual(result['low_fraction_error'], 0)
        self.assertEqual(result['moving_median_error_mm_s'], 0)
        boundary = result['nominal_boundary_errors']['moving_segments'][0]
        self.assertEqual(boundary['start_error_s'], 0)
        self.assertIsNone(boundary['end_error_s'])
        self.assertEqual(boundary['duration_error_s'], 0)

    def test_nonidentity_clock(self):
        ref = reference(); ref['sync']['scale'] = 1.01;ref['sync']['offset_s'] = .03
        for anchor in ref['sync']['anchors']:
            anchor['reference_s'] = (anchor['c3d_s']-.03)/1.01
        for seg in ref['segments']:
            seg['start_s'] = (seg['start_s']-.03)/1.01
            seg['end_s'] = (seg['end_s']-.03)/1.01
        raw = dict(speed=np.ones(399)*10, raw_indices=[13, 413], fs=100)
        result = m.compare(raw, ref, metadata(), 5, CONFIG)
        self.assertEqual(result['raw_classification']['eligible_intervals'], 399)
        self.assertEqual(result['moving_median_error_mm_s'], 0)

    def test_boundary_missing_segments_not_hidden(self):
        observed = np.r_[[False]*5, [True]*20, [False]*5, [True]*20, [False]*5]
        expected = np.r_[[False]*7, [True]*20, [False]*28]
        z = m.segment_errors(observed, expected, 100, 13)
        self.assertEqual(z['unmatched_estimated'], 1)
        self.assertEqual(z['moving_segments'][0]['start_error_s'], -.02)
        self.assertEqual(z['moving_segments'][0]['end_error_s'], -.02)
        self.assertEqual(z['moving_segments'][0]['duration_error_s'], 0)

    def test_short_rule_impact(self):
        raw = dict(speed=np.r_[[0]*20, [10]*9, [0]*20], raw_indices=[13, 63], fs=100)
        ref = reference(hi=63); ref.update(time_resolution_s=0, sync_uncertainty_s=0, speed_uncertainty_mm_s=0)
        ref['segments'] = [dict(start_s=.12, end_s=.33, speed_mm_s=0, stationary_confirmed=True),
            dict(start_s=.33, end_s=.42, speed_mm_s=10, displacement_confirmed=True),
            dict(start_s=.42, end_s=.63, speed_mm_s=0, stationary_confirmed=True)]
        result = m.compare(raw, ref, metadata(hi=63), 5, CONFIG)
        self.assertEqual(result['signal_rule_impact']['changed_intervals'], 9)
        self.assertEqual(result['nominal_reference_rule_impact']['changed_intervals'], 9)
        self.assertEqual(result['low_fraction_error'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
