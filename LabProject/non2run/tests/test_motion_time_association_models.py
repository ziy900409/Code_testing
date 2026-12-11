"""Synthetic model contract checks, including invalid data and effects-only output."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from motion_time_association_models import (fit_model, model_schema, INFERENCE_FIELDS,
    prepare_cohorts, fit_models, summarize_sensitivity)

_spec = importlib.util.spec_from_file_location('association_acceptance_inputs',
    ROOT/'verification/motion_time_association/validation/inputs.py')
_inputs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inputs)


class AssociationModelTests(unittest.TestCase):
    def test_all_coefficients_use_new_family(self):
        for outcome, family in [('Score', 96), ('accuracy', 144)]:
            frame = _inputs.model_case(varying_slopes=True)
            model, _, _ = fit_model(frame, outcome, 'moving_speed_median', family=family)
            self.assertEqual(model['status'], 'ESTIMATED')
            self.assertEqual(model['family'], family)
            critical = stats.t.ppf(1-.05/(2*family), model['clusters_df'])
            for value in model['coefficients'].values():
                self.assertAlmostEqual(value['simultaneous_ci_low'], value['estimate']-critical*value['se'])
                self.assertAlmostEqual(value['simultaneous_ci_high'], value['estimate']+critical*value['se'])
                self.assertEqual(value['p_bonferroni'], min(1., family*value['p']) if value['p'] is not None else None)

    def test_no_inference_anywhere_in_stress(self):
        model, _, _ = fit_model(_inputs.model_case(varying_slopes=True), 'Score',
                                 'moving_speed_median', inferential=False)
        def visit(value):
            if isinstance(value, dict):
                self.assertFalse(INFERENCE_FIELDS.intersection(value))
                for child in value.values(): visit(child)
            elif isinstance(value, list):
                for child in value: visit(child)
        visit(model)
        self.assertIsNotNone(model['beta'])
        self.assertIsNotNone(model['partial_r'])
        self.assertEqual(model['analysis_role'], 'DESCRIPTIVE_STRESS')
        json.dumps(model, allow_nan=False)

    def test_explicit_none_retains_other_recordings_but_nan_rejected(self):
        frame = _inputs.model_case(varying_slopes=True).astype(object)
        frame.loc[0, 'moving_speed_median'] = None
        model, _, included = fit_model(frame, 'Score', 'moving_speed_median')
        self.assertEqual(model['n_observations'], 71)
        self.assertEqual(len(included), 71)
        frame.loc[0, 'moving_speed_median'] = np.nan
        with self.assertRaisesRegex(ValueError, 'NONFINITE'):
            fit_model(frame, 'Score', 'moving_speed_median')

    def test_types_ranges_duplicates_and_task(self):
        for name, value in [('moving_speed_median', True), ('moving_speed_median', '3'),
                            ('moving_speed_median', -1.), ('moving_speed_median', np.inf),
                            ('accuracy', 101.), ('hittcount', -.1), ('hittcount', .5)]:
            frame = _inputs.model_case().astype(object)
            frame.loc[0, name] = value
            endpoint = name if name in ('accuracy', 'hittcount') else 'Score'
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                fit_model(frame, endpoint, 'moving_speed_median')
        duplicate = pd.concat([_inputs.model_case(), _inputs.model_case().iloc[:1]])
        with self.assertRaisesRegex(ValueError, 'DUPLICATE'):
            fit_model(duplicate, 'Score', 'moving_speed_median')
        mixed = _inputs.model_case()
        mixed.loc[0, 'task'] = 'SmallFlick'
        with self.assertRaisesRegex(ValueError, 'SINGLE_TASK'):
            fit_model(mixed, 'Score', 'moving_speed_median')

    def test_subject_gate_actual_included_ids_and_nulls(self):
        frame = _inputs.model_case(groups=7, varying_slopes=True)
        frame = frame[~((frame.subject == 'synthetic_0') & (frame.condition == 'B'))]
        model, diagnostic, included = fit_model(frame, 'Score', 'moving_speed_median')
        self.assertEqual(model['n_subjects'], 6)
        self.assertNotIn('synthetic_0', set(included.subject))
        self.assertEqual(set(diagnostic.subject), set(included.subject))
        failed, _, _ = fit_model(_inputs.model_case(groups=5), 'Score', 'moving_speed_median')
        self.assertEqual(failed['status'], 'NOT_ESTIMABLE')
        self.assertIsNone(failed['beta'])
        self.assertIsNone(failed['partial_r'])
        self.assertIsNone(failed['p'])
        json.dumps(failed, allow_nan=False)

    def test_synthetic_permutation_and_units(self):
        frame = _inputs.model_case(varying_slopes=True)
        first, _, _ = fit_model(frame, 'Score', 'moving_speed_median')
        frame['moving_speed_median'] *= 10
        scaled, _, _ = fit_model(frame.sample(frac=1., random_state=91), 'Score', 'moving_speed_median')
        self.assertAlmostEqual(first['beta']/10, scaled['beta'], places=9)
        self.assertAlmostEqual(first['partial_r'], scaled['partial_r'], places=9)
        self.assertEqual(scaled['beta_units'], 'Score/mm/s')
        self.assertIsNone(model_schema()['researcher_status_judge'])

    def test_fixed_slots_endpoint_cohorts_empty_fit_and_audit(self):
        rows, config = _inputs.cohort_case()
        prepared = prepare_cohorts(rows, config)
        self.assertEqual(len(prepared['cells']), 6480)
        baseline = [c for c in prepared['cells'] if c['key']['scenario_axis'] == 'baseline']
        self.assertEqual(len(baseline), 240)
        common = next(c for c in baseline if c['key'] == dict(task='LargeFlick', outcome='Score',
            metric='moving_speed_median', scenario_axis='baseline', scenario_id='baseline',
            threshold_mm_s=1, set_kind='COMMON_ALL_THRESHOLDS'))
        self.assertEqual(common['recording_ids'], ['synthetic_1_B', 'synthetic_1_I'])
        self.assertEqual(set(common['pre_model_ids'])-set(common['recording_ids']),
                         {'synthetic_0_I', 'synthetic_0_DA'})
        self.assertTrue(any(row['reason'].startswith('SUBJECT_REQUIRES') for row in prepared['audit']))
        # Exercise all 240 empty/nonestimable baseline slots without fabricating n.
        fitted = fit_models(dict(cells=baseline, audit=prepared['audit']), config)
        self.assertEqual(len(fitted['models']), 240)
        self.assertTrue(all(m['status'] == 'NOT_ESTIMABLE' for m in fitted['models']))
        self.assertTrue(all(m['family'] == (96 if m['outcome'] == 'Score' else 144) for m in fitted['models']))
        self.assertTrue(all(m['beta'] is None and m['partial_r'] is None for m in fitted['models']))
        json.dumps(fitted, allow_nan=False)

    def test_stress_summary_preserves_cohort_change_and_no_inference(self):
        rows, config = _inputs.cohort_case()
        prepared = prepare_cohorts(rows, config, axes=['filter'])
        cells = [c for c in prepared['cells'] if c['key']['task'] == 'LargeFlick'
                 and c['key']['outcome'] == 'Score' and c['key']['metric'] == 'low_speed_fraction'
                 and c['key']['threshold_mm_s'] == 20 and c['key']['scenario_id'] in ('baseline', 'cutoff_6')]
        for cell in cells:
            if cell['key']['set_kind'] == 'COMMON_ALL_AXIS_AND_THRESHOLDS':
                self.assertEqual(set(cell['recording_ids']),
                    {'synthetic_0_B', 'synthetic_0_DA', 'synthetic_1_B', 'synthetic_1_I'})
        fitted = fit_models(dict(cells=cells), config)
        summary = summarize_sensitivity(fitted, config)
        available = next(m for m in summary if m['scenario_id'] == 'cutoff_6' and m['set_kind'] == 'AVAILABLE')
        self.assertFalse(available['same_recordings'])
        self.assertEqual(available['removed_recording_ids'], ['synthetic_0_I'])
        self.assertIsNone(available['delta_beta'])
        self.assertFalse(INFERENCE_FIELDS.intersection(available))

    def test_malformed_long_rows_do_not_silently_change_cohorts(self):
        rows, config = _inputs.cohort_case()
        with self.assertRaisesRegex(ValueError, 'MISSING_NORMALIZED'):
            prepare_cohorts(rows[1:], config)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE'):
            prepare_cohorts(rows+[rows[0]], config)
        bad = [dict(r) for r in rows]
        bad[0]['Score'] = 999.
        with self.assertRaisesRegex(ValueError, 'CONFLICT'):
            prepare_cohorts(bad, config)


if __name__ == '__main__':
    unittest.main()
