"""Synthetic acceptance for sets, weighting, contrast direction and FE/CR1 inference."""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from performance_motion import (condition_cells, paired_contrast, fit_association,
    association_set, validate_recordings, align_metric_score)


def synthetic_frame():
    rng = np.random.default_rng(451)
    rows = []
    for i in range(8):
        for j, condition in enumerate(('B', 'I', 'DA', 'HS')):
            for trial in range(1, 4):
                x = i*5 + rng.normal(3, 1)
                rows.append(dict(subject=f'synthetic_{i}', system='Vicon' if i < 4 else 'Cortex',
                    task='LargeFlick', condition=condition, capture_trial=trial,
                    trial=f'synthetic_{i}_{j}_{trial}', heading_area=x, mr_angle_sd=x,
                    Score=100*i + 2.5*x + j*7 + rng.normal(), accuracy=50+rng.normal(),
                    hittcount=100+trial, score_grain='recording_trial'))
    return pd.DataFrame(rows)


class PerformanceMotionTests(unittest.TestCase):
    def test_contrast_oracle_and_fixed_family(self):
        frame = synthetic_frame()
        cells = condition_cells(frame, 'Score')
        result, pairs = paired_contrast(cells, 'I', 9)
        oracle = stats.ttest_rel(pairs.value_B, pairs.value_C)
        self.assertEqual(result['status'], 'ESTIMATED')
        self.assertAlmostEqual(result['t'], oracle.statistic)
        self.assertAlmostEqual(result['p'], oracle.pvalue)
        self.assertAlmostEqual(result['p_bonferroni'], min(1., oracle.pvalue*9))
        half = stats.t.ppf(1-.05/18, 7)*stats.sem(pairs.difference)
        self.assertAlmostEqual(result['simultaneous_ci_high'], pairs.difference.mean()+half)
        self.assertEqual(result['noninferiority_status'], 'NOT_ASSESSED_NO_MARGIN')

    def test_equal_person_weight_and_positive_direction(self):
        f = synthetic_frame()
        f['Score'] = np.where(f.condition == 'B', 30., 20.)
        # Additional B recording only for one person, without changing its cell mean.
        extra = f[(f.subject == 'synthetic_0') & (f.condition == 'B')].copy()
        extra['capture_trial'] += 3
        r, _ = paired_contrast(condition_cells(pd.concat([f, extra]), 'Score'), 'I', 9)
        self.assertEqual(r['mean_difference'], 10.)
        self.assertEqual(r['n_pairs'], 8)
        self.assertEqual(r['status'], 'DESCRIPTIVE_ONLY')
        self.assertEqual(r['reason'], 'DEGENERATE_DIFFERENCES')

    def test_pair_specific_sets_and_missing_endpoint_independence(self):
        f = synthetic_frame()
        f.loc[f.condition == 'HS', 'accuracy'] = np.nan
        self.assertEqual(paired_contrast(condition_cells(f, 'accuracy'), 'I', 12)[0]['n_pairs'], 8)
        missing, _ = paired_contrast(condition_cells(f, 'accuracy'), 'HS', 12)
        self.assertEqual(missing['n_pairs'], 0)
        self.assertEqual(missing['family'], 12)
        self.assertEqual(len(association_set(f, 'Score', 'heading_area')), 96)
        self.assertEqual(len(association_set(f, 'accuracy', 'heading_area')), 72)

    def test_fe_cr1_independent_statsmodels(self):
        f = synthetic_frame()
        model, diagnostic, subset = fit_association(f, 'Score', 'heading_area')
        # Independently build raw-x fixed effects, then transform the intercepts only.
        X = pd.concat([pd.Series(1., index=f.index, name='intercept'),
            pd.get_dummies(f.subject, drop_first=True, dtype=float),
            pd.get_dummies(pd.Categorical(f.condition, categories=['B', 'I', 'DA', 'HS']), drop_first=True, dtype=float),
            f[['heading_area']]], axis=1).to_numpy(float)
        oracle = sm.OLS(f.Score.to_numpy(), X).fit(cov_type='cluster',
            cov_kwds={'groups':f.subject.to_numpy(), 'use_correction':True}, use_t=True)
        coefficient = model['coefficients']['heading_area_W']
        self.assertEqual(model['status'], 'ESTIMATED')
        self.assertAlmostEqual(coefficient['estimate'], oracle.params[-1], places=9)
        self.assertAlmostEqual(coefficient['se']**2, oracle.cov_params()[-1, -1], places=8)
        self.assertAlmostEqual(coefficient['ci_low'], oracle.conf_int()[-1, 0], places=8)
        self.assertEqual(model['family'], 8)
        self.assertEqual(len(subset), len(diagnostic))
        self.assertTrue(np.allclose(diagnostic.groupby('subject').heading_area_W.mean(), 0))

    def test_known_slope_and_pure_between_counterexample(self):
        f = synthetic_frame()
        offset = f.subject.str.rsplit('_', n=1).str[-1].astype(float)*100
        condition = f.condition.map({'B':0, 'I':5, 'DA':12, 'HS':20})
        f['Score'] = offset + condition + 3*f.heading_area
        m, _, _ = fit_association(f, 'Score', 'heading_area')
        self.assertAlmostEqual(m['coefficients']['heading_area_W']['estimate'], 3, places=9)
        f['Score'] = offset + condition
        m, _, _ = fit_association(f, 'Score', 'heading_area')
        self.assertEqual(m['status'], 'NOT_ESTIMABLE')
        self.assertEqual(m['reason'], 'NO_ADJUSTED_ENDPOINT_VARIATION')

    def test_each_person_requires_b_and_non_b(self):
        f = synthetic_frame()
        f = f[~((f.subject == 'synthetic_0') & (f.condition == 'B'))]
        self.assertNotIn('synthetic_0', set(association_set(f, 'Score', 'heading_area').subject))
        f = f[f.subject.isin([f'synthetic_{i}' for i in range(5)])]
        self.assertEqual(fit_association(f, 'Score', 'heading_area')[0]['status'], 'NOT_ESTIMABLE')

    def test_large_score_scale_covariance_retains_fixed_tolerance(self):
        # Analytic rescaling of a synthetic endpoint, unrelated to study observations.
        from performance_motion_validate import model_oracle
        for scale in (1., 1000., 100000.):
            f = synthetic_frame(); f['Score'] *= scale
            m, _, _ = fit_association(f, 'Score', 'heading_area')
            oracle, _ = model_oracle(f, 'Score', 'heading_area')
            self.assertEqual(m['status'], 'ESTIMATED')
            np.testing.assert_allclose(m['covariance'], oracle['covariance'], rtol=1e-9, atol=1e-8)

    def test_duplicate_keys_quarantined_and_trial_types(self):
        f = synthetic_frame()
        clean, audit = validate_recordings(pd.concat([f, f.iloc[:1]]))
        self.assertEqual(len(clean), len(f)-1)
        self.assertIn('MANY_TO_ONE', set(audit.status))
        for invalid in (True, 1.0, '1.0', '01x', 0):
            bad = f.copy(); bad['capture_trial'] = bad.capture_trial.astype(object)
            bad.loc[0, 'capture_trial'] = invalid
            with self.assertRaises(ValueError): validate_recordings(bad)

    def test_condition_grain_does_not_duplicate_score(self):
        f = synthetic_frame()
        scores = f[['subject', 'task', 'condition']].drop_duplicates().copy()
        scores['Score'] = 42.; scores['score_grain'] = 'condition'
        result, _ = align_metric_score(f.drop(columns='Score'), scores, 'heading_area', 'Score')
        self.assertEqual(len(result), 32)
        self.assertTrue((result.contributing_recordings == 3).all())
        scores.loc[scores.index[0], 'score_grain'] = 'recording_trial'
        with self.assertRaises(ValueError): align_metric_score(f, scores, 'heading_area', 'Score')


if __name__ == '__main__': unittest.main()
