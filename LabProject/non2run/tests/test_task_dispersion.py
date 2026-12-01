"""Synthetic motion, geometry and repeated-measures integration checks."""
from pathlib import Path
import sys
import tempfile
import unittest

import ezc3d
import numpy as np
from scipy import stats
from statsmodels.stats.anova import AnovaRM
import pandas as pd

UNIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from task_dispersion import marker_window, analyse_window, ellipse_geometry
from dispersion_statistics import subject_condition_table, condition_anova, paired_comparisons
from task_dispersion_run import historical_config, prepare_manifest, calculate
from reproduction_io import ReproductionError, dump, sha, new_archive
from dispersion_plotting import trial_figure, participant_overview


def invented_markers(n=2300, fs=100):
    t = np.arange(n) / fs
    points = np.zeros((n, 2, 3))
    points[:, 0, 0] = 2 * np.cos(2 * np.pi * t)
    points[:, 0, 1] = np.sin(2 * np.pi * t)
    points[:, 1, :] = [10, 5, 3]
    return points, np.zeros((n, 2))


class TaskDispersionTests(unittest.TestCase):
    def test_exact_twenty_seconds_and_no_clipping(self):
        points, residuals = invented_markers(250, 10)
        w = marker_window(points, residuals, 10, 3, 20)
        self.assertEqual(w['raw_indices'], [2, 202])
        self.assertEqual(len(w['raw']), 200)
        np.testing.assert_array_equal(w['times'], np.arange(2, 202) / 10)
        with self.assertRaises(ValueError): marker_window(points[:201], residuals[:201], 10, 3, 20)
        with self.assertRaises(ReproductionError): marker_window(points, residuals, 10, 3, 15)

    def test_invalid_residual_is_not_zero_filled_or_dropped(self):
        points, residuals = invented_markers()
        residuals[50, 0] = -1
        with self.assertRaises(ReproductionError): marker_window(points, residuals, 100, 1, 20)
        residuals[50, 0] = 0
        points[50, 0, 0] = np.nan
        with self.assertRaises(ReproductionError): marker_window(points, residuals, 100, 1, 20)
        # Invalid samples outside the chosen interval do not get silently removed from it.
        points[50, 0, 0] = 0
        points[2200, 0, 0] = np.nan
        self.assertEqual(len(marker_window(points, residuals, 100, 1, 20)['raw']), 2000)

    def test_geometry_known_axes_area_and_translation(self):
        xy = np.array([[2, 0], [-2, 0], [0, 1], [0, -1]], dtype=float)
        g = ellipse_geometry(xy, 2.45)
        np.testing.assert_allclose(g['eigenvalues'], [8 / 3, 2 / 3])
        self.assertAlmostEqual(g['axis_ratio'], 2)
        self.assertAlmostEqual(g['geometric_area'], 2.45 ** 2 * np.pi * 4 / 3)
        other = ellipse_geometry(xy + [10, -5], 2.45)
        self.assertAlmostEqual(other['geometric_area'], g['geometric_area'])
        np.testing.assert_allclose(other['vertices'] - [10, -5], g['vertices'], atol=1e-10)
        with self.assertRaises(ReproductionError): ellipse_geometry([[0, 0], [1, 1], [2, 2]], 2.45)

    def test_filter_relative_signal_and_rerun_consistency(self):
        points, residuals = invented_markers()
        c = historical_config()
        w = marker_window(points, residuals, 100, 5, 20)
        first = analyse_window(w, 100, c['filter'], c['ellipse'])
        again = analyse_window(w, 100, c['filter'], c['ellipse'])
        np.testing.assert_array_equal(first['xy'], again['xy'])
        np.testing.assert_allclose(first['relative_xyz'], first['filtered'][:, 0] - first['filtered'][:, 1])
        self.assertAlmostEqual(first['geometric_area'] / first['reported_area'], 2.45 ** 2 / 5.99)
        translated = marker_window(points + [8, 3, -6], residuals, 100, 5, 20)
        other = analyse_window(translated, 100, c['filter'], c['ellipse'])
        self.assertAlmostEqual(other['reported_area'], first['reported_area'])
        with self.assertRaises(ReproductionError): analyse_window(w, 200, c['filter'], c['ellipse'])

    def test_reader_and_batch_agree_and_invalid_expected_trials_block_statistics(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            audit = root / '6.Reproducibility/audit_20261130_02'
            audit.mkdir(parents=True)
            (audit / 'staging_links.csv').write_text('canonical_id,staging_row,task,is_task\n', encoding='utf-8')
            points, residuals = invented_markers()
            c = ezc3d.c3d()
            c['parameters']['POINT']['RATE']['value'] = [100]
            c['parameters']['POINT']['LABELS']['value'] = ['invented:M2', 'invented:R.M.Finger1']
            c['parameters']['POINT']['UNITS']['value'] = ['mm']
            c['data']['points'] = np.concatenate((points.transpose(2, 1, 0), np.ones((1, 2, len(points)))))
            c['data']['meta_points']['residuals'] = residuals.T[None]
            p = root / 'invented.c3d'
            c.write(str(p))
            original = dict(job_id='invented_job', source_identity='invented_subject', system='Vicon',
                task='LargeFlick', condition='I', capture_trial='1', staging_trial=None, staging_links=[],
                sources=[dict(role='motion', path=p.name, sha256=sha(p))])
            cohort = root / 'cohort.json'
            dump(cohort, dict(jobs=[original], source_identities=[dict(canonical_id='invented_subject')]))
            pre = new_archive(root, root / 'preflight')
            manifest, _ = prepare_manifest(root, cohort, pre)
            self.assertEqual(manifest['cases'][0]['status'], 'READY')
            self.assertEqual(manifest['cases'][0]['raw_indices'], [0, 2000])
            out = new_archive(root, root / 'run')
            jobs, analyses = calculate(root, manifest, out)
            self.assertEqual(jobs[0]['status'], 'SUCCESS')
            read_points, read_res = __import__('task_dispersion_run').read_markers(p, [0, 1])
            config = historical_config()
            direct = analyse_window(marker_window(read_points, read_res, 100, 1, 20), 100, config['filter'], config['ellipse'])
            with np.load(out / 'trials/invented_job/intermediates.npz') as saved:
                np.testing.assert_array_equal(saved['xy'], direct['xy'])
            self.assertTrue(all(a['status'] == 'STATISTICS_BLOCKED' for a in analyses))
            c['parameters']['POINT']['LABELS']['value'] = ['MOS2', 'RMD1']
            native = root / 'invented_native_vicon.c3d'
            c.write(str(native))
            import copy
            native_job = copy.deepcopy(original)
            native_job['sources'] = [dict(role='motion', path=native.name, sha256=sha(native))]
            native_manifest = root / 'native_cohort.json'
            dump(native_manifest, dict(jobs=[native_job], source_identities=[dict(canonical_id='invented_subject')]))
            native_out = new_archive(root, root / 'native_preflight')
            native_cases, _ = prepare_manifest(root, native_manifest, native_out)
            self.assertEqual(native_cases['cases'][0]['status'], 'READY')
            self.assertEqual(native_cases['cases'][0]['marker_indices'], [0, 1])
            self.assertEqual(native_cases['cases'][0]['marker_labels'], ['MOS2', 'RMD1'])
            original['sources'][0]['sha256'] = '0' * 64
            altered = root / 'altered_cohort.json'
            dump(altered, dict(jobs=[original], source_identities=[dict(canonical_id='invented_subject')]))
            second = new_archive(root, root / 'preflight_hash_reject')
            rejected, _ = prepare_manifest(root, altered, second)
            self.assertTrue(rejected['cases'][0]['selected'])
            self.assertEqual(rejected['cases'][0]['status'], 'PREFLIGHT_FAILED')


class DispersionStatisticsTests(unittest.TestCase):
    MATRIX = np.array([[5, 4, 2, 1], [6, 4, 3, 2], [7, 4, 1, 6], [8, 4, 5, 3]], dtype=float)
    CONDITIONS = ['I', 'B', 'HS', 'DA']

    def test_equal_trial_means_subject_pairing_and_complete_set(self):
        rows = []
        for s in ('invented_a', 'invented_b', 'invented_c'):
            for c in self.CONDITIONS:
                for trial, value in [('1', 0), ('2', 6)]:
                    rows.append(dict(subject=s, condition=c, trial=trial, task='invented_task',
                        metric='invented_area', unit='invented_length^2', method='invented', status='SUCCESS',
                        value=value, lineage=s + c + trial))
        table = subject_condition_table(rows, rows)
        np.testing.assert_array_equal(table['matrix'], np.full((3, 4), 3))
        with self.assertRaises(ReproductionError): subject_condition_table(rows[:-1], rows)
        with self.assertRaises(ReproductionError): subject_condition_table(rows + [rows[0]], rows)
        rows[-1]['unit'] = 'another_unit'
        with self.assertRaises(ReproductionError): subject_condition_table(rows, rows)

    def test_anova_hand_answer_and_independent_statsmodels(self):
        result = condition_anova(self.MATRIX, self.CONDITIONS, 'none')
        row = result['table'][0]
        self.assertAlmostEqual(row['SS'], 563 / 16)
        self.assertAlmostEqual(result['table'][1]['SS'], 297 / 16)
        self.assertAlmostEqual(row['F'], 563 / 99)
        self.assertEqual(row['DF'], 3)
        self.assertAlmostEqual(row['p-unc'], stats.f.sf(563 / 99, 3, 9))
        frame = pd.DataFrame(self.MATRIX, columns=self.CONDITIONS).assign(subject=range(4)).melt(id_vars='subject', var_name='condition', value_name='value')
        oracle = AnovaRM(frame, 'value', 'subject', within=['condition']).fit().anova_table
        self.assertAlmostEqual(row['F'], oracle.iloc[0]['F Value'])
        with self.assertRaises(ReproductionError): condition_anova(self.MATRIX[:2], self.CONDITIONS, 'auto')

    def test_paired_t_ci_and_explicit_family(self):
        records = paired_comparisons(self.MATRIX, self.CONDITIONS, .95, 'bonferroni', 6)
        first = records[0]
        self.assertEqual(len(records), 6)
        self.assertAlmostEqual(first['mean_difference'], 2.5)
        self.assertAlmostEqual(first['t'], 2.5 / (np.sqrt(5 / 3) / 2))
        self.assertEqual(first['df'], 3)
        self.assertAlmostEqual(first['p_bonf'], min(6 * first['p_unc'], 1))
        ci = stats.ttest_1samp([1, 2, 3, 4], 0).confidence_interval(.95)
        np.testing.assert_allclose(first['marginal_ci'], [ci.low, ci.high])
        self.assertLess(first['simultaneous_ci'][0], first['marginal_ci'][0])
        with self.assertRaises(ReproductionError): paired_comparisons(self.MATRIX, self.CONDITIONS, .95, 'bonferroni', 1)


if __name__ == '__main__':
    unittest.main()
