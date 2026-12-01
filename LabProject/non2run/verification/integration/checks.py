"""Independent known answers. Runs read-only; results are captured by evidence.py."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import signal

UNIT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_io import ReproductionError
from reproduction_records import aggregate_records, compare_records, STRATA
from reproduction_synthetic import compose_trial, fixture
sys.path.insert(0, str(UNIT / 'tests'))
from test_reproduction import comparison, row


class KnownAnswers(unittest.TestCase):
    def test_composed_filter_and_exact_denominator_oracle(self):
        c = fixture()
        result = compose_trial(c)
        for i, channel in enumerate(c['channels']):
            f = c['filter']
            b, a = signal.butter(f['order'], f['cutoff'], fs=channel['fs'], btype=f['btype'])
            filtered = signal.filtfilt(b, a, channel['values'], padtype=f['padtype'], padlen=f['padlen'])
            index = c['denominators']['channels'].index(channel['name'])
            expected = abs(filtered) / c['denominators']['values'][index] * 100
            measured = result['intermediates'][i]['normalized']['values']
            error = float(np.max(np.abs(np.asarray(measured)[:, 0] - expected)))
            self.assertLess(error, 1e-10)
        self.measurement = {'max_ba_oracle_percent_error': error, 'denominator_indices': [1, 0]}

    def test_raw_peak_indices_and_half_open_seconds(self):
        c = fixture()
        result = compose_trial(c)
        for channel, metric in zip(c['channels'], result['metrics']):
            times = np.asarray(channel['times'])
            for idx, raw_peak in zip(metric['lineage']['peak_window_raw_indices'], metric['lineage']['raw_peak_indices']):
                t = times[raw_peak]
                indices = np.flatnonzero((times >= t - c['peak']['before']) & (times < t + c['peak']['after']))
                self.assertEqual(idx, [int(indices[0]), int(indices[-1]) + 1])
        self.assertEqual(result['window']['motion_start_index'], 2)
        self.assertAlmostEqual(result['window']['trigger_time_s'], .1)
        self.measurement = {'motion_start_index': 2, 'emg_window_s': result['window']['emg_interval_s'],
                            'raw_slices': [r['local_window']['emg_slice'] for r in result['intermediates']]}

    def test_spatial_known_answers(self):
        result = compose_trial(fixture())['spatial']
        np.testing.assert_allclose(result['virtual_marker'], [[2, 4, 6]], atol=1e-12)
        np.testing.assert_allclose(result['angles'], [[0, 0, 0]], atol=1e-12)
        np.testing.assert_allclose(result['fingers'], [90], atol=1e-12)
        self.assertAlmostEqual(result['ellipse']['area'], 5.99 * np.pi * 4 / 3)
        self.assertAlmostEqual(result['ellipse']['ratio'], 2)
        self.measurement = {'ellipse_area': result['ellipse']['area'], 'finger_degrees': 90,
                            'virtual_marker': result['virtual_marker']}

    def test_cross_person_and_cutoff_contract(self):
        c = fixture()
        other = copy.deepcopy(c); other['denominators']['owner'] = 'invented_other'
        with self.assertRaises(ReproductionError): compose_trial(other)
        original = compose_trial(c)['intermediates'][0]['filtered']
        c['filter']['cutoff'] = 7
        changed = compose_trial(c)['intermediates'][0]['filtered']
        difference = float(np.max(np.abs(np.asarray(original) - changed)))
        self.assertGreater(difference, .01)
        self.measurement = {'synthetic_cutoff_max_difference': difference, 'cross_owner_rejected': True}

    def test_hierarchy_hand_answer(self):
        rows = [dict(row(trial='1', value=0), block='x'), dict(row(trial='2', value=6), block='x'),
                dict(row(trial='3', value=9), block='y')]
        result = aggregate_records(rows, [list(STRATA) + ['block'], list(STRATA)])
        self.assertEqual(result[0]['value'], 6)
        self.assertEqual(len(result[0]['leaves']), 3)
        self.measurement = {'equal_group_mean': result[0]['value'], 'trial_weighted_alternative': 5}

    def test_comparison_hand_answer_and_unresolved_method(self):
        n, o, pair, tol = comparison()
        n['value'] = 11
        result = compare_records([n], [o], [pair], [tol])[0]
        self.assertEqual(result['status'], 'UNEXPLAINED')
        self.assertEqual(result['difference'], 1)
        self.assertEqual(result['limit'], .2)
        n['unit'] = 'another_unit'
        self.assertFalse(compare_records([n], [o], [pair], [tol])[0]['numeric_compared'])
        with self.assertRaises(ReproductionError): compare_records([n], [o], [pair, pair], [tol])
        self.measurement = {'synthetic_difference': 1, 'predefined_limit': .2, 'cause': None}


if __name__ == '__main__':
    unittest.main()
