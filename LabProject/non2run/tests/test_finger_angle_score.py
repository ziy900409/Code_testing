"""Synthetic contracts for four-marker integration; no study files."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from finger_angle_score import ROLES, FILTER, locate_four, window_four, analyse_four, pair_records


def fixture(angle=60, n=2000):
    p = np.zeros((n, 4, 3))
    p[:, 1, 0] = 2
    p[:, 2, :] = [4, 3, 1]
    p[:, 3, :] = p[:, 2, :] + [3*np.cos(np.deg2rad(angle)), 3*np.sin(np.deg2rad(angle)), 0]
    return dict(points=p, residuals=np.zeros((n, 4)), fs=100, start_1based=1,
                roles=ROLES, source_ids=['synthetic']*4, expected_source='synthetic',
                sample_indices=np.repeat(np.arange(n)[:, None], 4, axis=1))


def calculate(f):
    return analyse_four(window_four(**f), FILTER)


class FourMarkerTests(unittest.TestCase):
    def test_known_answers_and_fourth_point(self):
        for a in (0, 90, 180):
            np.testing.assert_allclose(calculate(fixture(a))['angles'], a, atol=1e-6)
        f = fixture(45)
        old = calculate(f)['mean_angle']
        f['points'][:, 3] = f['points'][:, 2] + [0, 2, 0]
        self.assertAlmostEqual(calculate(f)['mean_angle'], 90, places=7)
        self.assertGreater(abs(old-90), 40)

    def test_rigid_and_scale_invariance(self):
        f = fixture(67)
        base = calculate(f)
        raw = f['points'].copy()
        f['points'] = (raw @ Rotation.from_euler('xyz', [25, 16, -39], degrees=True).as_matrix().T)*3 + [10, -20, 30]
        np.testing.assert_allclose(calculate(f)['angles'], base['angles'], atol=1e-7)
        np.testing.assert_array_equal(raw, fixture(67)['points'])

    def test_window_filter_order_and_sd(self):
        f = fixture(40, 2100)
        f['start_1based'] = 51
        t = np.arange(2100)/100
        f['points'][:, 3, 1] += .2*np.sin(2*np.pi*30*t)
        from scipy.signal import butter, filtfilt
        b, a = butter(2, 10/.802, fs=100)
        raw = f['points'][50:2050]
        filtered = filtfilt(b, a, raw, axis=0, padtype='odd', padlen=9)
        u, v = filtered[:, 1]-filtered[:, 0], filtered[:, 3]-filtered[:, 2]
        ref = np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.einsum('ij,ij->i', u, v)))
        r = calculate(f)
        np.testing.assert_allclose(r['angles'], ref, atol=1e-7)
        self.assertAlmostEqual(r['mean_angle'], ref.mean(), places=8)
        self.assertAlmostEqual(r['sd_angle'], ref.std(ddof=0), places=8)
        self.assertEqual(window_four(**f)['raw_indices'], [50, 2050])

    def test_reject_contracts(self):
        alterations = [lambda f: f.update(roles=ROLES[::-1]),
                       lambda f: f['source_ids'].__setitem__(3, 'another'),
                       lambda f: f['sample_indices'].__setitem__((3, 1), 4),
                       lambda f: f.update(start_1based=2),
                       lambda f: f.update(points=f['points'][:, :3]),
                       lambda f: f['points'].__setitem__((10, 3, 0), np.nan),
                       lambda f: f['residuals'].__setitem__((20, 1), -1),
                       lambda f: f['points'].__setitem__((30, 1), f['points'][30, 0]),
                       lambda f: f.update(sample_indices=f['sample_indices'][:, :1])]
        for alter in alterations:
            f = fixture()
            alter(f)
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                calculate(f)

    def test_label_roles(self):
        self.assertEqual(locate_four(['RID1', 'RID2', 'RMD1', 'RMD2', 'M2'], 'Vicon'), [0, 1, 2, 3])
        self.assertEqual(locate_four(list(ROLES)+['M2'], 'Cortex'), [0, 1, 2, 3])
        for labels in (list(ROLES)+['x:R.M.Finger2'], ['RID1', 'RID2', 'RMD1', 'M2']):
            with self.assertRaises(ValueError):
                locate_four(labels, 'Vicon')

    def test_pairing_not_position(self):
        motions = [dict(subject='synthetic', task='SmallFlick', condition=c, capture_trial=str(i),
                        staging_trial=str(i), job_id='j'+str(i), system='Vicon') for i,c in enumerate(('I', 'B'), 1)]
        scores = [dict(subject='synthetic', task='SmallFlick', raw_task='SamllFlick', condition=c,
                       score_trial=i, system='Vicon', excel_row=i+1) for i,c in enumerate(('I','B'), 1)]
        try:
            pairs = pair_records(scores, motions)
            shuffled = pair_records(scores[::-1], motions[::-1])
        except ValueError:
            self.fail('A valid unique-key join must succeed independently of row order.')
        self.assertEqual(pairs, shuffled)
        self.assertEqual([p['motion']['job_id'] for p in pairs], ['j2', 'j1'])
        for s,m in ((scores+scores[:1],motions), (scores,motions+motions[:1]), (scores,motions[:1])):
            with self.assertRaises(ValueError):
                pair_records(s,m)
        bad = copy.deepcopy(motions)
        bad[0]['system'] = 'Cortex'
        with self.assertRaises(ValueError):
            pair_records(scores,bad)
        bad = copy.deepcopy(motions)
        bad[0]['staging_trial'] = '99'
        with self.assertRaises(ValueError):
            pair_records(scores,bad)


if __name__ == '__main__':
    unittest.main()
