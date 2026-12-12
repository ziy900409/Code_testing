"""Synthetic provenance, spreadsheet identity and capture-policy checks."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

UNIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
import motion_time_association_sources as sut
from reproduction_io import load

spec = importlib.util.spec_from_file_location('association_source_inputs', UNIT / 'verification/motion_time_association/sources/inputs.py')
fixture_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture_module)


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fixture = fixture_module.build(self.root, load(UNIT / 'verification/motion_time_association/analysis_config.json'))
        self.config = self.fixture['config']
        self.resolved = dict(paths=self.fixture['paths'])

    def tearDown(self): self.tmp.cleanup()

    def test_scoped_sealed_graph(self):
        r = sut.resolve_sources(self.root, self.config)
        self.assertEqual(r['paths']['performance_report'], self.fixture['paths']['performance_report'])
        self.assertEqual(r['source_role_run_statuses']['primary_validation'], 'PASS_MOTION_TIME_ROBUSTNESS_POSTSEAL')
        self.assertGreater(len(r['references']), 15)

    def test_entry_seal_mismatch_is_rejected(self):
        c = deepcopy(self.config); c['input']['entry']['seal_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'SEAL_HASH_MISMATCH'):
            sut.resolve_sources(self.root, c)

    def test_incomplete_archive_is_never_accepted(self):
        (self.fixture['paths']['robustness_final'] / 'INCOMPLETE').write_text('Synthetic failed run')
        with self.assertRaisesRegex(ValueError, 'INCOMPLETE_ARCHIVE'):
            sut.resolve_sources(self.root, self.config)

    def test_full_source_preflight_retains_motion_trial_and_score_source(self):
        p = sut.source_preflight(self.root, self.config)
        self.assertEqual(len(p['rows']), 162)
        self.assertEqual(p['pairing_jobs'][0]['staging_trial'], 1)
        self.assertTrue(all(r['capture_trial'] == 2 and r['Score'] == 120 for r in p['rows']))
        self.assertTrue(all(r['score_source']['excel_row'] == 2 for r in p['rows']))
        self.assertEqual(p['coverage']['mother_recordings'], 1)

    def test_validators_require_exact_report_and_passed_checks(self):
        real = sut.load
        for fault in ('pointer', 'false', 'empty', 'error'):
            def altered(path):
                value = real(path)
                if path == self.fixture['paths']['primary_validation'] / 'run.json' and fault == 'pointer':
                    value['report'] = 'some_other_sealed_stage'
                if path == self.fixture['paths']['primary_validation'] / 'checks.json':
                    if fault == 'false': value[0]['passed'] = False
                    if fault == 'empty': value = []
                    if fault == 'error': value[0]['error'] = True
                return value
            with self.subTest(fault=fault), patch.object(sut, 'load', altered):
                with self.assertRaisesRegex(ValueError, 'VALIDATOR_REPORT_POINTER|UPSTREAM_CHECKS'):
                    sut.resolve_sources(self.root, self.config)

    def test_passed_check_errors_accepts_only_zero_or_empty_list(self):
        # A sealed upstream validator may record "no errors" as errors=[] (a
        # list of error messages) rather than errors=0; both mean no errors.
        # Any recorded error, and any non-int/non-list or bool value, is not PASS.
        real = sut.load
        target = self.fixture['paths']['primary_validation'] / 'checks.json'

        def outcome(errors):
            def altered(path):
                value = real(path)
                if path == target:
                    value[0]['errors'] = deepcopy(errors)
                return value
            with patch.object(sut, 'load', altered):
                try:
                    sut.resolve_sources(self.root, self.config)
                except ValueError as e:
                    return str(e)
            return 'ACCEPTED'

        for errors in ([], 0):
            with self.subTest(accepted=errors):
                self.assertEqual(outcome(errors), 'ACCEPTED')
        for errors in (['synthetic error'], [[]], 1, -1, None, True, False, 'x', '', {}, 0.0):
            with self.subTest(rejected=errors):
                self.assertEqual(outcome(errors), 'UPSTREAM_CHECKS_NOT_PASS')

    def test_legacy_audit_summary_requires_each_true_field_and_figures(self):
        real = sut.load
        for fault in ('false', 'empty_figures', 'figure_false', 'no_synthetic'):
            def altered(path):
                value = real(path)
                if path == self.fixture['paths']['motion_audit_validation'] / 'checks.json':
                    if fault == 'false': value['scalar_axis_checks_passed'] = False
                    if fault == 'empty_figures': value['figures'] = []
                    if fault == 'figure_false': value['figures'][0]['passed'] = False
                    if fault == 'no_synthetic': value['independent_synthetic_checks'] = 0
                return value
            with self.subTest(fault=fault), patch.object(sut, 'load', altered):
                with self.assertRaisesRegex(ValueError, 'UPSTREAM_AUDIT_SUMMARY_NOT_PASS'):
                    sut.resolve_sources(self.root, self.config)

    def test_gridshot_uses_unique_staging_trial_and_missing_column(self):
        p = sut.fresh_pairing(self.root, self.resolved, self.fixture['recordings'], self.config)
        self.assertEqual(p['recordings'][0]['capture_trial'], 2)
        self.assertEqual(p['matched']['synthetic_recording']['Score'], 120)
        self.assertIsNone(p['matched']['synthetic_recording']['hittcount'])
        self.assertEqual(p['matched']['synthetic_recording']['hittcount_status'], 'NOT_AVAILABLE_COLUMN')
        self.assertEqual(p['pairing_audit']['matched_recordings'], 1)

    def test_every_cell_component_is_checked(self):
        real = sut.sheet_rows
        for component, altered_value in (('value', 121), ('type', 'f'), ('cache', 121), ('cell', 'Z99')):
            def changed(path):
                rows = real(path)
                if path.name == 'All_Score.xlsx': rows[0]['cells']['Score'][component] = altered_value
                return rows
            with self.subTest(component=component), patch.object(sut, 'sheet_rows', changed):
                with self.assertRaisesRegex(ValueError, 'SCORE_CELLS_CHANGED'):
                    sut.fresh_pairing(self.root, self.resolved, self.fixture['recordings'], self.config)

    def test_only_same_cells_score_packaging_revision_is_allowed(self):
        # A ZIP trailer changes bytes while openpyxl still reads identical cells.
        with (self.root / 'All_Score.xlsx').open('ab') as f: f.write(b'synthetic packaging revision')
        p = sut.fresh_pairing(self.root, self.resolved, self.fixture['recordings'], self.config)
        self.assertEqual(len(p['source_revisions']), 1)
        self.assertIs(p['source_revisions'][0]['allowed'], True)
        with (self.root / 'motion.bin').open('ab') as f: f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'SOURCE_HASH_GATE_FAILURE'):
            sut.fresh_pairing(self.root, self.resolved, self.fixture['recordings'], self.config)

    def test_source_unchanged_gate_detects_raw_bytes(self):
        p = sut.fresh_pairing(self.root, self.resolved, self.fixture['recordings'], self.config)
        p['references'] = []
        self.assertEqual(sut.verify_unchanged(self.root, p), p['inputs_before'])
        with (self.root / 'staging.xlsx').open('ab') as f: f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'SOURCE_BYTES_OR_METADATA_CHANGED'):
            sut.verify_unchanged(self.root, p)

    def test_duplicate_roles_are_rejected_only_in_consumed_scope(self):
        refs = [dict(role='validator', path='a'), dict(role='validator', path='b')]
        with self.assertRaisesRegex(ValueError, 'AMBIGUOUS'):
            sut.unique_reference(refs, 'validator')

    def test_mixed_endpoint_missingness_stays_none_never_nan(self):
        # GridShot lacks a hittcount column; the LargeFlick Score cell is blank.
        # Mixed None/number endpoint columns must keep None (a legal missing
        # value), never a pandas NaN, and must not drop the other endpoints.
        root = self.root / 'mixed'
        fixture = fixture_module.build(root, load(UNIT / 'verification/motion_time_association/analysis_config.json'), mixed=True)
        p = sut.source_preflight(root, fixture['config'])
        expected = {
            'synthetic_recording': dict(Score=(120., 'VALID'), accuracy=(60., 'VALID'),
                                        hittcount=(None, 'NOT_AVAILABLE_COLUMN')),
            'synthetic_flick_recording': dict(Score=(None, 'MISSING_OR_NONNUMERIC'), accuracy=(70., 'VALID'),
                                              hittcount=(3., 'VALID'))}

        def nan_paths(value, path='$'):
            if isinstance(value, float) and value != value:
                return [path]
            if isinstance(value, dict):
                return [x for k, v in value.items() for x in nan_paths(v, path + '.' + str(k))]
            if isinstance(value, (list, tuple)):
                return [x for i, v in enumerate(value) for x in nan_paths(v, path + '[' + str(i) + ']')]
            return []

        nans = nan_paths({k: p[k] for k in ('pairs', 'matched', 'rows', 'scores')})
        self.assertEqual((len(nans), nans[:4]), (0, []))
        self.assertEqual({q['motion']['job_id'] for q in p['pairs']}, set(expected))
        self.assertEqual(len(p['rows']), 2 * 162)
        records = [('pairs', q['motion']['job_id'], q['score']) for q in p['pairs']]
        records += [('matched', job, s) for job, s in p['matched'].items()]
        records += [('row', z['job_id'], z) for z in p['rows']]
        wrong = [(kind, job, endpoint, record[endpoint], record[endpoint + '_status'])
                 for kind, job, record in records for endpoint, (value, status) in expected[job].items()
                 if record[endpoint + '_status'] != status
                 or (record[endpoint] is not None if value is None
                     else (type(record[endpoint]), record[endpoint]) != (float, value))]
        self.assertEqual((len(wrong), wrong[:4]), (0, []))

    def test_formula_is_missing_even_with_cached_numeric_value(self):
        self.assertIsNone(sut.numeric_cell(dict(value='=1+1', type='f', cache=2)))
        self.assertIsNone(sut.numeric_cell(dict(value=True, type='b', cache=True)))

    def test_duplicate_score_keys_are_wholly_quarantined(self):
        import pandas as pd
        score = self.fixture['score']
        frame, audit = sut.validate_recordings(pd.DataFrame([score, deepcopy(score)]))
        self.assertTrue(frame.empty)
        self.assertGreater(len(audit), 0)

    def test_independent_normalizer_known_answers(self):
        validation = UNIT / 'verification/motion_time_association/validation'
        loader = importlib.util.spec_from_file_location('association_normalize_checks', validation / 'cohort_checks.py')
        sys.path.insert(0, str(validation))
        module = importlib.util.module_from_spec(loader); loader.loader.exec_module(module)
        self.assertEqual(len(list(module.check_normalize(sut.normalize_rows))), 4)


if __name__ == '__main__': unittest.main()
