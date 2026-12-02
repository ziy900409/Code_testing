"""Synthetic statistical contracts; subjects and values are invented."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from finger_angle_statistics import aggregate_pairs, decompose, fit_association, secondary_conditions


def synthetic_table(within=2.5):
    rng = np.random.default_rng(7633)
    rows = []
    for i in range(16):
        mean = 20 + i*1.1
        shifts = np.array([-3, -1, 1, 3]) + rng.normal(0, .6, 4)
        shifts -= shifts.mean()
        intercept = rng.normal(0, 14)
        for j,c in enumerate(('I','B','HS','DA')):
            rows.append(dict(subject='invented_'+str(i), condition=c, mean_angle=mean+shifts[j],
                Score=100+intercept-1.3*mean+within*shifts[j]+rng.normal(0, 2),
                accuracy=.5+shifts[j]*.001+rng.normal(0, .01), hitcount=20+shifts[j],
                heading_area=50+2*shifts[j], trial='t'+str(i)+'_'+str(j), sd_angle=1.0))
    return rows


class StatisticsTests(unittest.TestCase):
    def test_equal_trial_aggregation_and_shuffle(self):
        rows = [dict(subject='invented', condition='I', trial=str(i), mean_angle=a,
                     sd_angle=1, Score=s, accuracy=.5, hitcount=10, heading_area=5)
                for i,a,s in ((1,10,20),(2,30,40))]
        result = aggregate_pairs(rows, [r['trial'] for r in rows])
        self.assertEqual(result, aggregate_pairs(rows[::-1], ['2','1']))
        self.assertEqual(result[0]['mean_angle'], 20)
        self.assertEqual(result[0]['Score'], 30)
        self.assertEqual(result[0]['trials'], ['1','2'])
        for invalid in (rows[:1], rows+rows[:1]):
            with self.assertRaises(ValueError):
                aggregate_pairs(invalid, ['1','2'])
        with self.assertRaises(ValueError):
            aggregate_pairs([dict(rows[0], Score=np.nan)], ['1'])

    def test_decomposition(self):
        rows = synthetic_table()
        frame = decompose(rows)
        for _,group in frame.groupby('subject'):
            self.assertAlmostEqual(group['theta_W'].sum(), 0, places=10)
            self.assertEqual(group['theta_B'].nunique(), 1)
        self.assertAlmostEqual(frame.groupby('subject')['theta_B'].first().mean(), 0, places=10)

    def test_known_within_and_wald(self):
        frame = decompose(synthetic_table())
        x = frame.theta_W.to_numpy()
        y = (frame.Score-frame.groupby('subject').Score.transform('mean')).to_numpy()
        expected = float(x@y/(x@x))
        r = fit_association(frame.to_dict('records'), 'Score')
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertAlmostEqual(r['coefficients']['theta_W']['estimate'], expected, places=7)
        c = r['coefficients']['theta_W']
        np.testing.assert_allclose(c['ci95'], np.array([c['estimate']]*2) + stats.norm.ppf(.975)*c['se']*np.array([-1,1]), atol=1e-10)
        self.assertGreater(c['estimate'], 2)
        self.assertLess(r['coefficients']['theta_B']['estimate'], 0)

    def test_between_only_has_zero_within(self):
        rows = synthetic_table(within=0)
        row_lookup = {(r['subject'],r['condition']): r for r in rows}
        # A balanced residual pattern orthogonal to the predictor, hand constructed.
        frame = decompose(rows)
        for _,group in frame.groupby('subject', sort=True):
            x = group.theta_W.to_numpy()
            z = np.array([1.,-1.,-1.,1.])
            z -= z.mean()
            z -= x*(x@z)/(x@x)
            for record,val in zip(group.to_dict('records'), z):
                original = row_lookup[(record['subject'],record['condition'])]
                original['Score'] = 20+3*group.mean_angle.mean()+ (int(record['subject'].split('_')[-1]) % 3)*10 + val
        r = fit_association(rows, 'Score')
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertAlmostEqual(r['coefficients']['theta_W']['estimate'], 0, places=8)

    def test_adjusted_and_rank_rejection(self):
        rows = synthetic_table()
        r = fit_association(rows, 'Score', adjusted=True)
        self.assertEqual(r['status'], 'SUCCESS')
        self.assertIn('condition_B', r['coefficients'])
        bad = [dict(r, mean_angle=20+int(r['subject'].split('_')[-1])) for r in rows]
        self.assertEqual(fit_association(bad, 'Score')['status'], 'FAILED')
        bad = [dict(r, mean_angle=20+('I','B','HS','DA').index(r['condition'])) for r in rows]
        self.assertEqual(fit_association(bad, 'Score', adjusted=True)['status'], 'FAILED')
        self.assertEqual(fit_association(rows, 'Score', maxiter=0)['status'], 'FAILED')

    def test_condition_comparison(self):
        rows = synthetic_table()
        r = secondary_conditions(rows)
        self.assertEqual(len(r['contrasts']), 6)
        from itertools import combinations
        frame = decompose(rows).pivot(index='subject', columns='condition', values='mean_angle')
        for result, (a,b) in zip(r['contrasts'], combinations(('I','B','HS','DA'),2)):
            d = (frame[a]-frame[b]).to_numpy()
            self.assertAlmostEqual(result['difference'], d.mean(), places=10)
            self.assertAlmostEqual(result['p_bonf'], min(1,6*stats.ttest_rel(frame[a],frame[b]).pvalue), places=10)


if __name__ == '__main__':
    unittest.main()
