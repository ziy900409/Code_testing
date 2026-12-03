"""Synthetic checks only; never opens participant data."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

UNIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UNIT/'tools'))
if os.environ.get('ASYMMETRY_MODULE_DIR'):
    sys.path.insert(0, os.environ['ASYMMETRY_MODULE_DIR'])
from asymmetry_exploration import (canonical_task, match_trials, numeric_cell, duration_angles,
                                   endpoint_cells, joint_score_model)
from finger_mr_angle import window_four, analyse_four, ROLES, FILTER
from reproduction_io import ReproductionError


def points(angle, seconds=150, fs=100):
    a = np.radians(angle)
    frame = [[0, 0, 0], [1, 0, 0], [3, 0, 0], [3+np.cos(a), np.sin(a), 0]]
    return np.tile(frame, (seconds*fs, 1, 1)), np.zeros((seconds*fs, 4))


def joint_fixture():
    rng = np.random.default_rng(128)
    rows = []
    for s in range(24):
        angle_base, emg_base, intercept = rng.normal(size=3)
        for k, c in enumerate(('I', 'B', 'HS', 'DA')):
            angle, emg = angle_base+rng.normal(), emg_base+rng.normal()
            rows.append(dict(subject=f'fiction{s}', condition=c, mean_angle=angle,
                             endpoint_value=emg, Score=10+2*angle+3*emg+4*intercept+k+rng.normal()))
    return rows


class ExplorationChecks(unittest.TestCase):
    def test_retry_records_old_attempt_before_analysis(self):
        import asymmetry_exploration_run as runner
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'synthetic_study';root.mkdir();prior=root/'old';prior.mkdir()
            (prior/'INCOMPLETE').write_text('fiction',encoding='utf-8');out=root/'new'
            with patch.object(runner,'archive_ref',side_effect=ReproductionError('SYNTHETIC_STOP')):
                code=runner.main(['--data-root',str(root),'--output',str(out),'--prior-attempt',str(prior)])
            self.assertEqual(code,1)
            self.assertTrue((out/'prior_attempt.json').is_file())
            self.assertEqual((prior/'INCOMPLETE').read_text(encoding='utf-8'),'fiction')

    def test_workbook_missing_cells_and_formula_evidence(self):
        from openpyxl import Workbook
        from asymmetry_exploration_run import sheet_rows
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.xlsx';w=Workbook();s=w.active
            s.append(['subject','Score','accuracy']);s.append(['fiction',None,'=1+1']);w.save(path);w.close()
            row=sheet_rows(path)[0]
            self.assertEqual(row['cells']['Score']['cell'],'B2')
            self.assertIsNone(row['cells']['Score']['value'])
            self.assertEqual(row['cells']['accuracy']['type'],'f')
            self.assertEqual(row['cells']['accuracy']['value'],'=1+1')

    def test_exact_task_aliases(self):
        self.assertEqual(canonical_task('SamllFlick'), 'SmallFlick')
        self.assertEqual(canonical_task('SamllTrack'), 'SmallTrack')
        with self.assertRaises(ReproductionError): canonical_task('smallflick')

    def test_pairing_not_row_order(self):
        scores = [dict(subject='fiction', task=t, condition='I', score_trial='1')
                  for t in ('SamllFlick', 'GridShot')]
        jobs = [dict(subject='fiction', task=t, condition='I', capture_trial=1,
                     staging_trial=None, job_id=t) for t in ('GridShot', 'SmallFlick')]
        pairs, failures, unmatched = match_trials(scores, jobs)
        self.assertEqual([p['motion']['job_id'] for p in pairs], ['SmallFlick', 'GridShot'])
        self.assertEqual((failures, unmatched), ([], []))
        self.assertEqual(len(match_trials(scores, jobs+jobs[:1])[1]), 1)
        jobs[0]['staging_trial'] = 2
        self.assertEqual(match_trials(scores, jobs)[1][0]['reason'], 'CAPTURE_STAGING_CONFLICT')

    def test_numeric_cells_do_not_promote_formula_cache(self):
        self.assertIsNone(numeric_cell(dict(value='=1+1', cache=2, type='f')))
        self.assertIsNone(numeric_cell(dict(value=True, type='b')))
        self.assertIsNone(numeric_cell(dict(value=float('inf'), type='n')))
        self.assertEqual(numeric_cell(dict(value=0, type='n')), 0)

    def test_known_angles_both_durations(self):
        for seconds in (20, 150):
            for angle in (0, 45, 90, 180):
                p, r = points(angle, seconds)
                result = duration_angles(p, r, 100, 1, seconds)
                np.testing.assert_allclose(result['angles'], angle, atol=1e-6)
                self.assertEqual(result['raw_indices'], [0, seconds*100])

    def test_20_second_equivalence(self):
        p, r = points(33, 22)
        p[:, 3, 2] += np.sin(np.arange(len(p))/100)*.1
        w = window_four(p, r, 100, 101, ROLES, ['fiction']*4, 'fiction',
                        np.repeat(np.arange(len(p))[:, None], 4, axis=1))
        old, new = analyse_four(w, FILTER), duration_angles(p, r, 100, 101, 20)
        for k in ('raw', 'filtered', 'u', 'v', 'angles', 'sos'):
            np.testing.assert_array_equal(old[k], new[k])

    def test_rotation_translation_fourth_marker_and_boundary(self):
        p, r = points(30)
        result = duration_angles(p, r, 100, 1, 150)
        rot = Rotation.from_euler('xyz', [12, 31, 57], degrees=True).as_matrix()
        moved = duration_angles(p@rot.T+[5, -2, 8], r, 100, 1, 150)
        np.testing.assert_allclose(result['angles'], moved['angles'], atol=1e-6)
        p[:, 3, 1] += .5
        self.assertGreater(duration_angles(p, r, 100, 1, 150)['mean_angle'], result['mean_angle'])
        with self.assertRaises(ReproductionError): duration_angles(p[:-1], r[:-1], 100, 1, 150)
        r[0, 3] = -1
        with self.assertRaises(ReproductionError): duration_angles(p, r, 100, 1, 150)

    def test_cells_use_same_trials(self):
        rows = [dict(subject='fiction', condition=c, trial=c+str(i), mean_angle=v,
                     sd_angle=1, Score=10*v, accuracy=v) for c in ('I', 'B', 'HS', 'DA')
                for i, v in enumerate((1, 2, 6))]
        rows[0]['accuracy'] = None
        table, cohort = endpoint_cells(rows, 'accuracy')
        cell = next(r for r in table if r['condition']=='I')
        self.assertEqual(cell['Score'], 40)
        self.assertEqual(cell['mean_angle'], 4)
        self.assertEqual(cell['trials'], ['I1', 'I2'])
        emg = {r['trial']:100 for r in rows if r['condition'] != 'DA'}
        self.assertEqual(endpoint_cells(rows, 'unused', emg)[0], [])
        self.assertEqual(cohort['included_subjects'], ['fiction'])

    def test_joint_model_independent_profile(self):
        result = joint_score_model(joint_fixture())
        self.assertEqual(result['status'], 'SUCCESS', result)
        self.assertEqual(result['design_columns'], ['Intercept','theta_W','theta_B','emg_W',
                                                   'emg_B','condition_B','condition_HS','condition_DA'])
        design=np.asarray(result['design']);groups=np.asarray(result['groups'])
        for g in set(groups):
            np.testing.assert_allclose(design[groups==g,3].mean(),0,atol=1e-12)
        spec = importlib.util.spec_from_file_location('independent_profile',
               UNIT/'verification/finger_angle_statistics/oracle.py')
        oracle = importlib.util.module_from_spec(spec); spec.loader.exec_module(oracle)
        truth = oracle.block_reml(result['design'], result['response'], result['groups'])
        estimates = [result['coefficients'][k]['estimate'] for k in result['design_columns']]
        np.testing.assert_allclose(estimates, truth['beta'], rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(result['covariance'], truth['covariance'], rtol=2e-4, atol=2e-5)


if __name__ == '__main__': unittest.main()
