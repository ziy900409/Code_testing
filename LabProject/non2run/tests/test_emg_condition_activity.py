"""Synthetic cases only: unequal trials, missing conditions, quality and inference."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from emg_condition_activity import activity_cells, paired_values, describe_ratios, common_patterns
from emg_cohort import MUSCLES


def fake_frame():
    rows = []
    for person, b, c in [('synthetic-A', [1., 3., 9.], [6., 12., 18.]),
                          ('synthetic-B', [10., 10., 10.], [5., 5., 5.])]:
        for condition, values in [('B', b), ('I', c), ('DA', b), ('HS', b)]:
            for i, value in enumerate(values):
                # Deliberately different identifiers across conditions.
                rows.append(dict(subject=person, system='Vicon', task='LargeFlick', condition=condition,
                                 muscle=MUSCLES[0], trial=f'{person}-{condition}-{i+20}', unit='V',
                                 rms=value, mean_rectified=.8*value, historic_notch_rms=.9*value,
                                 edge_trim_rms=value, status='VALID_RAW_AMPLITUDE', reason=None,
                                 source_path='synthetic.bin', source_sha256='0'*64,
                                 synchronization_status='synthetic', possible_flatline=False))
    rows[2].update(status='REJECTED', reason='synthetic_rejection')
    return pd.DataFrame(rows)


class TestActivity(unittest.TestCase):
    def test_equal_person_weight_and_no_trial_pairing(self):
        cells = activity_cells(fake_frame())
        a = cells[(cells.subject == 'synthetic-A') & (cells.condition == 'B')].iloc[0]
        self.assertEqual(a.activity, 2.)
        p = paired_values(cells)
        d = p[p.contrast == 'I-B'].log2_ratio
        self.assertEqual(len(d), 2)
        self.assertAlmostEqual(d.iloc[0], math.log2(6.))
        self.assertAlmostEqual(d.mean(), (math.log2(6.)-1)/2)

    def test_complete_cell_and_flag_sensitivity(self):
        f = fake_frame()
        c = activity_cells(f, 'complete_condition_trials')
        p = paired_values(c)
        self.assertEqual(len(p[(p.contrast == 'I-B') & (p.status == 'PAIRED_EXPLORATORY')]), 1)
        f.loc[0, 'possible_flatline'] = True
        c = activity_cells(f, 'exclude_possible_flatline')
        self.assertEqual(c[(c.subject == 'synthetic-A') & (c.condition == 'B')].iloc[0].activity, 3.)

    def test_nonpositive_missing_unit_and_duplicate(self):
        c = activity_cells(fake_frame())
        c.loc[(c.subject == 'synthetic-A') & (c.condition == 'B'), 'activity'] = 0.
        p = paired_values(c)
        self.assertEqual(p[p.subject == 'synthetic-A'].status.unique().tolist(), ['UNPAIRED'])
        self.assertTrue(p[p.subject == 'synthetic-A'].ratio.isna().all())
        c = c[c.condition != 'HS']
        self.assertTrue(paired_values(c).query("contrast == 'HS-B'").reasons.str.contains('MISSING').all())
        c = activity_cells(fake_frame())
        c.loc[c.condition == 'I', 'unit'] = 'mV'
        self.assertTrue(paired_values(c).query("contrast == 'I-B'").reasons.str.contains('INCOMPATIBLE_UNIT').all())
        f = fake_frame()
        with self.assertRaises(ValueError):
            activity_cells(pd.concat([f, f.iloc[:1]]))

    def test_gain_invariance_and_direction_counts(self):
        f = fake_frame()
        first = paired_values(activity_cells(f)).log2_ratio.to_numpy()
        f.loc[f.subject == 'synthetic-A', 'rms'] *= 17.
        second = paired_values(activity_cells(f)).log2_ratio.to_numpy()
        np.testing.assert_allclose(first, second, atol=1e-14)
        d = describe_ratios([-1., 0., 1., 2.])
        self.assertEqual((d['increased'], d['decreased'], d['exact_equal']), (2, 1, 1))

    def test_independent_t_interval_and_exact_sign(self):
        v = np.array([-.5, .1, .2, .4, .8, 1.2])
        d = describe_ratios(v)
        ci = stats.ttest_1samp(v, 0).confidence_interval()
        np.testing.assert_allclose([d['ci_low'], d['ci_high']], [ci.low, ci.high], atol=1e-14)
        exact = 2*sum(math.comb(6, i) for i in range(2))/2**6
        self.assertAlmostEqual(d['p_sign'], exact)
        all_up = describe_ratios(np.arange(1., 13.))
        self.assertAlmostEqual(all_up['p_sign_bonferroni'], 96*2/2**12)
        self.assertTrue(math.isnan(describe_ratios([1.])['ci_low']))
        self.assertTrue(math.isnan(describe_ratios([])['direction_consistency']))
        self.assertEqual(describe_ratios([1., 1., 1.])['ci_low'], 1.)
        self.assertTrue(math.isnan(describe_ratios([0., 0., 0.])['p_sign']))

    def test_common_subject_set_not_mixed_composition(self):
        p = paired_values(activity_cells(fake_frame()))
        expanded = pd.concat([p.assign(muscle=m) for m in MUSCLES], ignore_index=True)
        expanded.loc[(expanded.subject == 'synthetic-A') & (expanded.muscle == MUSCLES[-1]), 'status'] = 'UNPAIRED'
        person, group = common_patterns(expanded)
        self.assertEqual(set(person.subject), {'synthetic-B'})
        self.assertTrue((group.n == 1).all())


if __name__ == '__main__':
    unittest.main()
