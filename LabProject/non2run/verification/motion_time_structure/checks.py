"""Synthetic, score-blind acceptance and independent numerical oracles."""
import importlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import signal, stats
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
import motion_time_structure as m
CONFIG = json.loads((HERE/'analysis_config.json').read_text())


def fixture(fs=100, seconds=20, offset=7, velocity=(3., 4., 0.)):
    t = np.arange(int(fs*seconds)+offset+11)/fs
    base = np.array([[0, 0, 0], [30, 0, 2], [0, 20, 1.]])
    p = base[None] + t[:, None, None]*np.array(velocity)
    return p, np.zeros(p.shape[:2])


def oracle_mask(speed, fs, threshold, minimum=.1, gap=.05):
    """Independent Python run scan, with edits based on each pass's snapshot."""
    values = [bool(v > threshold) for v in speed]
    for pass_number in (0, 1):
        old = values[:]
        start = 0
        while start < len(old):
            stop = start+1
            while stop < len(old) and old[stop] == old[start]:
                stop += 1
            duration = (stop-start)/fs
            fill = (pass_number == 0 and not old[start] and start > 0 and stop < len(old)
                    and duration < gap-1e-12)
            remove = pass_number == 1 and old[start] and duration < minimum-1e-12
            if fill or remove:
                values[start:stop] = [fill]*(stop-start)
            start = stop
    return np.array(values)


class KnownAnswers(unittest.TestCase):
    def test_stationary(self):
        p, r = fixture(velocity=(0, 0, 0))
        v = m.marker_speed(p, r, 100, 8, 20, 1, CONFIG)
        self.assertLess(float(v['speed'].max()), 1e-9)
        z = m.summarize(v['speed'], 100, 5, CONFIG, 7)
        self.assertEqual(z['low_speed_fraction'], 1)
        self.assertIsNone(z['moving_speed_median'])
        self.assertEqual(z['moving_speed_median_status'], 'NOT_ESTIMABLE_NO_MOVING_INTERVALS')

    def test_units_equal_speed(self):
        p, r = fixture()
        v = m.marker_speed(p, r, 100, 8, 20, 1, CONFIG)
        np.testing.assert_allclose(v['speed'][100:-100], 5, atol=1e-3)
        w = m.marker_speed(p/10, r, 100, 8, 20, 10, CONFIG)
        np.testing.assert_allclose(v['speed'], w['speed'], atol=1e-9)

    def test_vertical_only(self):
        p, r = fixture(velocity=(0, 0, 7))
        self.assertLess(m.marker_speed(p, r, 100, 8, 20, 1, CONFIG)['speed'].max(), 1e-9)

    def test_half_and_offset(self):
        z = m.summarize(np.r_[np.zeros(20), np.ones(20)*10], 100, 5, CONFIG, 13)
        self.assertEqual(z['low_speed_fraction'], .5)
        self.assertEqual(z['moving_speed_median'], 10)
        self.assertEqual(z['exposure_s'], .4)
        self.assertEqual(z['segments'][0]['raw_interval'], [13, 33])
        self.assertEqual(z['segments'][1]['raw_interval'], [33, 53])

    def test_short_excursion(self):
        z = m.summarize(np.r_[np.zeros(30), [10]*9, np.zeros(30)], 100, 5, CONFIG)
        self.assertEqual(z['low_speed_fraction'], 1)

    def test_merge_and_equal(self):
        for n in (4, 5):
            speed = np.r_[[10]*20, [0]*n, [10]*20]
            mask = m.segment_speed(speed, 100, 5, .1, .05)
            np.testing.assert_array_equal(mask, oracle_mask(speed, 100, 5))
            self.assertEqual(int((~mask).sum()), 0 if n == 4 else 5)
        self.assertTrue(m.segment_speed(np.ones(10)*10, 100, 5, .1, .05).all())
        self.assertFalse(m.segment_speed(np.ones(10)*5, 100, 5, .1, .05).any())

    def test_censored_edges(self):
        s = np.r_[[0]*2, [10]*20, [0]*2]
        z = m.summarize(s, 100, 5, CONFIG)
        self.assertAlmostEqual(z['low_speed_fraction'], 4/24)
        self.assertTrue(z['segments'][0]['censored'])
        self.assertTrue(z['segments'][-1]['censored'])
        self.assertFalse(z['segments'][1]['censored'])

    def test_interval_partition(self):
        rng = np.random.default_rng(92)
        for fs in (50, 100, 180, 250):
            s = rng.uniform(0, 30, fs*2)
            z = m.summarize(s, fs, 5, CONFIG, 17)
            self.assertEqual(sum(b['raw_interval'][1]-b['raw_interval'][0] for b in z['segments']), len(s))
            self.assertEqual(z['segments'][0]['raw_interval'][0], 17)
            self.assertEqual(z['segments'][-1]['raw_interval'][1], 17+len(s))
            self.assertAlmostEqual(sum(b['duration_s'] for b in z['segments']), len(s)/fs)


class SignalChecks(unittest.TestCase):
    def test_fs_windows(self):
        for fs in CONFIG['fs_synthetic']:
            for seconds in (20, 150):
                p, r = fixture(fs, seconds)
                v = m.marker_speed(p, r, fs, 8, seconds, 1, CONFIG)
                self.assertEqual(len(v['speed']), fs*seconds-1)
                self.assertEqual(v['raw_indices'], [7, 7+fs*seconds])
                self.assertAlmostEqual(v['exposure_s'], seconds-1/fs)
                self.assertEqual(v['minimum_move_samples'], int(np.ceil(.1*fs-1e-10)))
                np.testing.assert_allclose(v['speed'][fs:-fs], 5, atol=1e-3)

    def test_missing_and_window(self):
        p, r = fixture()
        p[0] = np.nan
        m.marker_speed(p, r, 100, 8, 20, 1, CONFIG)
        p[20, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'INVALID_MOUSE'):
            m.marker_speed(p, r, 100, 8, 20, 1, CONFIG)
        p, r = fixture()
        r[20, 1] = -1
        with self.assertRaisesRegex(ValueError, 'INVALID_MOUSE'):
            m.marker_speed(p, r, 100, 8, 20, 1, CONFIG)
        with self.assertRaises(ValueError):
            m.marker_speed(p[:1000], r[:1000], 100, 8, 20, 1, CONFIG)

    def test_label_independence(self):
        self.assertEqual(m.locate_mouse(['MOS1', 'MOS2', 'MOS3'], 'Vicon'), [0, 1, 2])
        self.assertEqual(m.locate_mouse(['M3', 'Finger', 'M1', 'M2'], 'Cortex'), [2, 3, 0])
        with self.assertRaises(ValueError):
            m.locate_mouse(['M1', 'MOS1', 'M2', 'M3'], 'Vicon')

    def test_ba_oracle_and_invariance(self):
        p, r = fixture()
        t = np.arange(len(p))/100
        p += np.sin(t*7)[:, None, None]*np.array([.5, 1, 0])
        v = m.marker_speed(p, r, 100, 8, 20, 1, CONFIG)
        b, a = signal.butter(2, CONFIG['filter']['cutoff_hz'], fs=100)
        centroid = p[7:2007, :, :2].mean(axis=1)
        oracle = signal.filtfilt(b, a, centroid, axis=0, padtype='odd', padlen=9)
        speed = np.linalg.norm(np.diff(oracle, axis=0), axis=1)*100
        np.testing.assert_allclose(v['speed'], speed, atol=1e-8, rtol=1e-8)
        q = p[:, [2, 0, 1]].copy()+np.array([100, -90, 4])
        np.testing.assert_allclose(m.marker_speed(q, r, 100, 8, 20, 1, CONFIG)['speed'], v['speed'], atol=1e-8)
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
        np.testing.assert_allclose(m.marker_speed(p@rotation, r, 100, 8, 20, 1, CONFIG)['speed'], v['speed'], atol=1e-8)

    def test_mask_oracle(self):
        rng = np.random.default_rng(71)
        for fs in CONFIG['fs_synthetic']:
            for _ in range(10):
                s = rng.choice([0, 5, 10], 1000)
                np.testing.assert_array_equal(m.segment_speed(s, fs, 5, .1, .05), oracle_mask(s, fs, 5))

    def test_noise_and_transition(self):
        for fs in CONFIG['fs_synthetic']:
            p, r = fixture(fs, velocity=(0, 0, 0))
            t = np.arange(len(p))/fs
            p[:, :, 0] += (10*np.minimum(t, 10))[:, None]
            v = m.marker_speed(p, r, fs, 8, 20, 1, CONFIG)
            z = m.summarize(v['speed'], fs, 5, CONFIG)
            self.assertLess(abs(z['low_speed_fraction']-.5), .02)
            self.assertAlmostEqual(z['moving_speed_median'], 10, places=2)
            noisy = p+np.random.default_rng(3).normal(0, .01, p.shape)
            n = m.marker_speed(noisy, r, fs, 8, 20, 1, CONFIG)
            self.assertLess(abs(m.summarize(n['speed'], fs, 5, CONFIG)['low_speed_fraction']-z['low_speed_fraction']), .02)

    def test_summary_is_interval_median(self):
        speed = np.r_[np.ones(50)*10, np.zeros(20), np.ones(20)*30]
        z = m.summarize(speed, 100, 5, CONFIG)
        self.assertEqual(z['moving_speed_median'], 10)
        self.assertAlmostEqual(z['low_speed_fraction'], 20/90)

    def test_bad_parameters(self):
        for fs, threshold in ((0, 5), (100, -1), (100, np.nan)):
            with self.assertRaises(ValueError):
                m.segment_speed(np.array([1., 2.]), fs, threshold, .1, .05)
        with self.assertRaises(ValueError):
            m.segment_speed(np.array([1., np.nan]), 100, 5, .1, .05)


class ModelChecks(unittest.TestCase):
    def test_score_gate(self):
        with patch.object(m, 'fit_association', side_effect=AssertionError('Closed gate called model')):
            result, diagnostics, subset = m.score_model(pd.DataFrame(), 'low_speed_fraction', CONFIG)
        self.assertEqual(result['status'], 'NOT_ASSESSED_THRESHOLD_UNVALIDATED')
        self.assertEqual(result['family'], 8)
        self.assertTrue(diagnostics.empty and subset.empty)

    def test_independent_cluster_model(self):
        rng = np.random.default_rng(901)
        rows = []
        for person in range(12):
            for condition in ('B', 'I', 'DA', 'HS'):
                for trial in range(3):
                    x = rng.normal()
                    rows.append(dict(subject=f'p{person}', task='LargeFlick', condition=condition,
                        trial=f'{person}_{condition}_{trial}', capture_trial=trial+1,
                        low_speed_fraction=x, Score=person*2+3*x+(condition == 'I')*5+rng.normal()))
        f = pd.DataFrame(rows)
        c = dict(CONFIG, score_gate='OPEN_VALIDATED_AND_FIXED', independent_threshold_validation='SYNTHETIC_ONLY')
        result, diag, subset = m.score_model(f, 'low_speed_fraction', c)
        self.assertEqual(result['status'], 'ESTIMATED')
        centered = subset.low_speed_fraction-subset.groupby('subject').low_speed_fraction.transform('mean')
        x = np.column_stack([np.ones(len(subset)), *[(subset.subject == s).to_numpy(float) for s in sorted(subset.subject.unique())[1:]],
            *[(subset.condition == co).to_numpy(float) for co in ('I', 'DA', 'HS')], centered])
        fit = sm.OLS(subset.Score.to_numpy(), x).fit(cov_type='cluster', cov_kwds={'groups': subset.subject, 'use_correction': True})
        np.testing.assert_allclose(result['covariance'], fit.cov_params(), atol=1e-8, rtol=1e-8)
        coef = result['coefficients']['low_speed_fraction_W']
        self.assertAlmostEqual(coef['estimate'], fit.params[-1], places=9)
        p = 2*stats.t.sf(abs(fit.params[-1]/fit.bse[-1]), 11)
        self.assertAlmostEqual(coef['p_bonferroni'], min(1., p*8), places=10)
        self.assertAlmostEqual(coef['simultaneous_ci_high'], fit.params[-1]+stats.t.ppf(1-.05/16, 11)*fit.bse[-1], places=9)
        self.assertEqual(len(subset), len(f))


if __name__ == '__main__':
    unittest.main(verbosity=2)
