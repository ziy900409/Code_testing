import sys
from pathlib import Path
import statistics
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from performance_repeatability import repeatability, sd_contrast


def repeats():
    return pd.DataFrame([dict(subject='synthetic', task='LargeFlick', condition=c,
        capture_trial=i+1, Score=v, accuracy=None) for c, values in
        [('B', [10, 20, 30]), ('I', [20]), ('DA', [10, 20]), ('HS', [20, 20, 20])]
        for i, v in enumerate(values)])


class RepeatabilityTests(unittest.TestCase):
    def test_known_sd_and_single_trial(self):
        summary = repeatability(repeats(), 'Score', {'LargeFlick':3}).set_index('condition')
        self.assertEqual(summary.loc['B', 'mean'], 20.)
        self.assertEqual(summary.loc['B', 'sd'], statistics.stdev([10, 20, 30]))
        self.assertEqual(summary.loc['HS', 'sd'], 0.)
        self.assertTrue(pd.isna(summary.loc['I', 'sd']))
        self.assertEqual(summary.loc['I', 'status'], 'NOT_ESTIMABLE_SINGLE_TRIAL')

    def test_complete_primary_and_unequal_sensitivity(self):
        s = repeatability(repeats(), 'Score', {'LargeFlick':3})
        self.assertEqual(sd_contrast(s, 'DA')[0]['n_pairs'], 0)
        result, pairs = sd_contrast(s, 'DA', False)
        self.assertEqual(result['n_pairs'], 1)
        self.assertFalse(pairs.equal_trial_counts.iloc[0])
        self.assertEqual(sd_contrast(s, 'HS')[0]['mean_sd_difference'], 10.)
        self.assertNotIn('p', result)

    def test_gridshot_and_missing_column_never_zero(self):
        f = repeats(); f['task'] = 'GridShot'
        for endpoint in ('Score', 'accuracy', 'hittcount'):
            s = repeatability(f, endpoint, {'GridShot':1})
            self.assertTrue(s.sd.isna().all())
            self.assertEqual(set(s.status), {'NOT_ESTIMABLE_NO_REPEATS'})
            if endpoint == 'hittcount': self.assertEqual(set(s.column_status), {'NOT_AVAILABLE_COLUMN'})
        f = repeats(); f['task'] = 'SmallTrack'
        s = repeatability(f, 'hittcount', {'SmallTrack':3})
        self.assertEqual(set(s.status), {'NOT_AVAILABLE_COLUMN'})

    def test_duplicate_or_missing_trials(self):
        f = repeats()
        with self.assertRaises(ValueError): repeatability(pd.concat([f, f.iloc[:1]]), 'Score', {'LargeFlick':3})
        s = repeatability(f, 'accuracy', {'LargeFlick':3})
        self.assertEqual(set(s.status), {'NOT_ESTIMABLE_NO_VALID_TRIALS'})


if __name__ == '__main__': unittest.main()
