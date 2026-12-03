"""Synthetic-only acceptance criteria for the three-way integration."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, os.environ.get('ANGLE_EMG_MODULE_ROOT', str(Path(__file__).resolve().parents[1]/'tools')))
import angle_emg_score as a


def synthetic():
    rows = []
    for i in range(8):
        for c, condition in enumerate(a.CONDITIONS):
            for t in range(3):
                theta = 20+6*i+2*c+np.sin(i*2+c*3+t*4)
                emg = .3*c+.2*np.cos(i*3+t*2+c)
                score = 400+i*30+2*theta+3*emg+4*c+.5*np.cos(i+c+t)
                rows.append(dict(subject=f'synthetic_{i}', system='X' if i < 5 else 'Y',
                                 task='Synthetic', condition=condition, capture_trial=t+1,
                                 trial=f'synthetic_{i}_{c}_{t}', angle=theta, emg=emg, score=score))
    return pd.DataFrame(rows)


class IntegrationAcceptance(unittest.TestCase):
    def test_shuffle_and_ambiguous_key_no_inflation(self):
        l = [dict(subject='x', task='T', condition=c, capture_trial=t) for c in ('B','I') for t in (1,2)]
        pairs, audit = a.unique_join(l, l[::-1], a.KEY)
        self.assertEqual(len(pairs), 4)
        self.assertTrue(all(x == y for x,y in pairs))
        pairs, audit = a.unique_join(l, l+[l[0]], a.KEY)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(sum(r['status'] == 'ONE_TO_MANY' for r in audit), 1)
        pairs, audit = a.unique_join(l+[l[0]], l+[l[0]], a.KEY)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(sum(r['status'] == 'MANY_TO_MANY' for r in audit), 1)

    def test_condition_grain_never_replicates_score(self):
        f = pd.DataFrame([dict(subject='x',task='T',condition='B',capture_trial=t,trial=str(t),angle=v)
                          for t,v in ((1,10.),(2,20.),(3,30.))])
        scores = pd.DataFrame([dict(subject='x',task='T',condition='B',score=99.)])
        out, audit = a.align_score_grain(f, scores, ['angle'], 'condition')
        self.assertEqual(len(out), 1)
        self.assertEqual(out.angle.iloc[0], 20.)
        self.assertEqual(out.contributing_recordings.iloc[0], 3)

    def test_trial_representations_and_global_identity(self):
        left=[dict(subject=s,task='T',condition='B',capture_trial=1) for s in ('Vicon:same','Cortex:same')]
        right=[dict(r,capture_trial='1') for r in left[::-1]]
        pairs,audit=a.unique_join(left,right,a.KEY)
        self.assertEqual(len(pairs),2)
        self.assertTrue(all(x['subject']==y['subject'] for x,y in pairs))
        self.assertIsInstance(pairs[0][0]['capture_trial'],int)
        self.assertIsInstance(pairs[0][1]['capture_trial'],str)
        with self.assertRaises(ValueError):
            a.unique_join([dict(left[0],capture_trial=True)],right,a.KEY)
        pairs,audit=a.unique_join([left[0],dict(left[0],capture_trial='1')],right,a.KEY)
        self.assertEqual(len(pairs),0)

    def test_centering_and_subset_independence(self):
        f = synthetic(); f.loc[:6, 'emg'] = np.nan
        centered = a.prepare_model(f, 'score', ['angle'])
        self.assertEqual(len(centered), len(f))
        np.testing.assert_allclose(centered.groupby('subject').angle_W.sum(), 0, atol=1e-12)
        self.assertEqual(len(a.prepare_model(f, 'emg', ['angle'])), len(f)-7)

    def test_unit_invariance_and_direction(self):
        np.testing.assert_allclose(a.unit_ratio([2.,4.,8.], 2.), [0.,1.,2.])
        np.testing.assert_allclose(a.unit_ratio([2e6,4e6,8e6], 2e6), [0.,1.,2.])
        self.assertEqual(a.direction(42, True), 42)
        self.assertEqual(a.direction(42, False), -42)
        self.assertTrue(np.isnan(a.direction(None, True)))
        with self.assertRaises(ValueError):
            a.unit_ratio([1.], 0.)

    def test_independent_lstsq_and_cluster_oracle(self):
        f = synthetic()
        r, d = a.fit_within(f, 'score', ['angle','emg'], 12)
        self.assertEqual(r['status'], 'EXPLORATORY_CR1_T')
        # Independent design: no production center/design/covariance helper.
        subjects = sorted(f.subject.unique())
        X = np.column_stack([np.ones(len(f)), *[(f.subject == s).to_numpy(float) for s in subjects[1:]],
                             *[(f.condition == c).to_numpy(float) for c in ('I','DA','HS')],
                             f.angle-f.groupby('subject').angle.transform('mean'),
                             f.emg-f.groupby('subject').emg.transform('mean')])
        fit = sm.OLS(f.score.to_numpy(), X).fit(cov_type='cluster',
            cov_kwds={'groups':f.subject.to_numpy(),'use_correction':True}, use_t=True)
        for idx,name in ((-2,'angle_W'),(-1,'emg_W')):
            np.testing.assert_allclose(r['coefficients'][name]['estimate'], fit.params[idx], atol=1e-10)
            np.testing.assert_allclose(r['coefficients'][name]['se'], fit.bse[idx], atol=1e-10)
            np.testing.assert_allclose(r['coefficients'][name]['ci_low'], fit.params[idx]-stats.t.ppf(.975,7)*fit.bse[idx], atol=1e-9)
        self.assertEqual(r['clusters_df'], 7)

    def test_pure_between_does_not_become_within(self):
        f = synthetic(); f['score'] = f.subject.map({s:i*500 for i,s in enumerate(sorted(f.subject.unique()))})
        r,d = a.fit_within(f,'score',['angle'])
        self.assertEqual(r['status'], 'EXPLORATORY_CR1_T')
        self.assertAlmostEqual(r['coefficients']['angle_W']['estimate'], 0., places=9)

    def test_known_slope_and_five_degree_unit(self):
        f = synthetic(); f['score'] = 7*f.angle + f.subject.map({s:i*100 for i,s in enumerate(sorted(f.subject.unique()))})
        r,d = a.fit_within(f,'score',['angle'])
        self.assertEqual(r['status'], 'EXPLORATORY_CR1_T')
        self.assertAlmostEqual(r['coefficients']['angle_W']['estimate'], 7., places=9)
        self.assertAlmostEqual(5*r['coefficients']['angle_W']['estimate'], 35., places=9)

    def test_condition_overlap_and_small_sample_gates(self):
        f = synthetic(); f['angle'] = f.condition.map({'B':1.,'I':2.,'DA':3.,'HS':4.})
        r,d = a.fit_within(f,'score',['angle'])
        self.assertEqual(r['status'], 'NOT_ESTIMABLE')
        self.assertEqual(a.fit_within(synthetic().iloc[:48],'score',['angle'])[0]['status'], 'NOT_ESTIMABLE')

    def test_condition_aggregate_uses_same_complete_trials(self):
        f = synthetic(); f.loc[0,'emg'] = np.nan
        cells = a.condition_aggregate(f,['angle','emg','score'])
        first = cells[(cells.subject=='synthetic_0') & (cells.condition=='B')].iloc[0]
        self.assertEqual(first.contributing_recordings, 2)
        self.assertAlmostEqual(first.angle, f.iloc[1:3].angle.mean())


if __name__ == '__main__':
    unittest.main()
