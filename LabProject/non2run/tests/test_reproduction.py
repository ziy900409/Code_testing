"""Integration boundaries; all identifiers and numbers below are invented."""
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import reproduction_driver as driver
from reproduction_io import (CANDIDATE, ReproductionError, dump, new_archive,
                             seal, sha, snapshot, source, verify_archive)
from reproduction_records import aggregate_records, compare_records, STRATA
from reproduction_synthetic import compose_trial, fixture


def manifest(root):
    p = root / 'invented_input.txt'
    p.write_text('invented data bytes, never a study observation', encoding='utf-8')
    return dict(schema_version=1, candidate=CANDIDATE, expected_subject_count=12,
        source_identities=[dict(canonical_id='invented_directory', system='invented_system')],
        subjects=[], selection=['invented_job'], readiness={}, method=None,
        inclusion_rule='Every explicitly listed invented job; no exclusions.', jobs=[dict(
        job_id='invented_job', source_identity='invented_directory', system='invented_system',
        task='invented_task', condition='invented_condition', capture_trial='1', staging_trial='2',
        unresolved=[], sources=[dict(role=r, path=p.name, sha256=sha(p)) for r in
            ('motion', 'emg', 'mvc', 'tpose_elbow', 'tpose_hand')])])


def row(subject='invented_A', condition='A', trial='1', value=0):
    return dict(subject=subject, task='invented_task', condition=condition, trial=trial,
                metric='invented_metric', unit='invented_unit', definition='invented_definition',
                value=value, lineage=subject + ':' + condition + ':' + trial)


def comparison(value=10):
    n = dict(row(value=value), window='invented_half_open_window', source_set=['invented_input'],
             inclusion_set=['invented_A'])
    o = dict(n, locator=dict(sheet='invented_sheet', cell='C2'), workbook_sha256='0' * 64,
             formula=None, cached_value=value)
    pair = dict(new=n, old=o, evidence='invented_exact_key_and_cell_record')
    tolerance = dict(metric=n['metric'], definition=n['definition'], unit=n['unit'],
                     window=n['window'], atol=.2, rtol=0, basis='invented known-answer tolerance')
    return n, o, pair, tolerance


class ReproductionIntegration(unittest.TestCase):
    def test_preflight_has_no_scientific_calls_and_does_not_promote_identity(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            m = manifest(root)
            with patch('reproduction_synthetic.compose_trial', side_effect=AssertionError('must not compute')):
                result = driver.preflight(root, m)
            self.assertFalse(result['science_executed'])
            self.assertFalse(result['formal_cohort_passed'])
            self.assertEqual(result['verified_subject_count'], 0)
            self.assertEqual(result['jobs'][0]['status'], 'METHOD_UNRESOLVED')
            self.assertIn('SUBJECT_IDENTITY_UNCONFIRMED', result['jobs'][0]['reasons'])

    def test_all_approved_strings_do_not_promote_unaccepted_adapter(self):
        with tempfile.TemporaryDirectory() as t:
            m = manifest(Path(t))
            m['subjects'] = [dict(source_identity='invented_directory', evidence='invented')]
            m['readiness'] = {g: dict(method='RESEARCHER_APPROVED', evidence='invented') for g in driver.GATES}
            m['method'] = {'invented': True}
            result = driver.preflight(Path(t), m)
            self.assertEqual(result['jobs'][0]['status'], 'NOT_EXECUTED')
            self.assertIn('ADAPTER_NOT_ACCEPTED', result['jobs'][0]['reasons'])

    def test_source_hash_missing_and_duplicate_jobs(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            m = manifest(root)
            (root / 'invented_input.txt').write_text('changed', encoding='utf-8')
            self.assertEqual(driver.preflight(root, m)['jobs'][0]['status'], 'REJECTED')
            (root / 'invented_input.txt').unlink()
            self.assertEqual(driver.preflight(root, m)['jobs'][0]['status'], 'MISSING_SOURCE')
            m['jobs'].append(copy.deepcopy(m['jobs'][0]))
            with self.assertRaises(ReproductionError): driver.validate_manifest(m)
            m['jobs'][1]['sources'][0]['path'] = 'another_invented_motion.txt'
            with self.assertRaises(ReproductionError): driver.validate_manifest(m)
            m['jobs'][1]['job_id'] = 'another_invented_job'
            m['jobs'][1]['sources'][0]['path'] = m['jobs'][0]['sources'][0]['path']
            with self.assertRaises(ReproductionError): driver.validate_manifest(m)

    def test_system_and_selection_are_not_guessed(self):
        with tempfile.TemporaryDirectory() as t:
            m = manifest(Path(t))
            m['jobs'][0]['system'] = 'another_invented_system'
            with self.assertRaises(ReproductionError): driver.validate_manifest(m)
            m['jobs'][0]['system'] = 'invented_system'
            m['selection'] = ['unlisted']
            with self.assertRaises(ReproductionError): driver.validate_manifest(m)

    def test_failures_propagate_and_later_jobs_continue(self):
        jobs = [dict(job_id='a', status='READY_SYNTHETIC'), dict(job_id='b', status='MISSING_SOURCE'),
                dict(job_id='c', status='READY_SYNTHETIC'), dict(job_id='d', status='METHOD_UNRESOLVED')]
        def execute(job):
            if job['job_id'] == 'a': raise ValueError('invented failure')
            return dict(kind='SYNTHETIC_ONLY', number=7)
        records = driver.execute_jobs(jobs, execute)
        self.assertEqual([r['status'] for r in records],
            ['CALCULATION_FAILED', 'MISSING_SOURCE', 'SUCCESS_SYNTHETIC', 'METHOD_UNRESOLVED'])
        self.assertEqual([r['job_id'] for r in records], ['a', 'b', 'c', 'd'])
        self.assertFalse(records[1]['executed'])

    def test_complete_recipe_preserves_raw_indices_rates_and_repetition(self):
        config = fixture()
        before = copy.deepcopy(config)
        one = compose_trial(config)
        batch = driver.execute_jobs([dict(job_id='a', status='READY_SYNTHETIC', config=config)],
                                     lambda j: compose_trial(j['config']))
        self.assertEqual(one, batch[0]['payload'])
        self.assertEqual(one, compose_trial(config))
        self.assertEqual(config, before)
        self.assertEqual(one['window']['motion_slice'], [2, 6])
        self.assertEqual(one['window']['emg_interval_s'], [.1, .5])
        self.assertEqual([i['local_window']['emg_slice'] for i in one['intermediates']], [[5, 45], [4, 36]])
        self.assertEqual([m['lineage']['fs'] for m in one['metrics']], [100, 80])
        self.assertEqual([m['lineage']['denominator_index'] for m in one['metrics']], [1, 0])
        self.assertFalse(one['formal_usable'])

    def test_recipe_cutoff_mapping_and_units_are_effective(self):
        a = fixture()
        b = copy.deepcopy(a)
        b['filter']['cutoff'] = 7
        self.assertNotEqual(compose_trial(a)['metrics'], compose_trial(b)['metrics'])
        b = copy.deepcopy(a)
        b['denominators']['owner'] = 'another_person'
        with self.assertRaises(ReproductionError): compose_trial(b)
        b = copy.deepcopy(a)
        b['channels'][0]['unit'] = 'another_unit'
        with self.assertRaises(ReproductionError): compose_trial(b)
        b = copy.deepcopy(a)
        b['channels'][0]['times'][8] = None
        with self.assertRaises((ReproductionError, TypeError)): compose_trial(b)

    def test_archive_immutable_membership_hash_and_incomplete(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            out = new_archive(root, root / 'phase1')
            dump(out / 'value.json', {'invented': 1})
            with self.assertRaises(ReproductionError): verify_archive(out)
            digest = seal(out)
            verify_archive(out, digest)
            with self.assertRaises(ReproductionError): new_archive(root, out)
            (out / 'unlisted.txt').write_text('extra', encoding='utf-8')
            with self.assertRaises(ReproductionError): verify_archive(out, digest)
            (out / 'unlisted.txt').unlink()
            (out / 'value.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(ReproductionError): verify_archive(out, digest)
            with self.assertRaises(ReproductionError): source(root, '../elsewhere')
            with self.assertRaises(ReproductionError): source(root, 'C:/elsewhere')

    def test_stage_dry_run_and_reverification_detects_source_change(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            m = manifest(root)
            mp = root / 'manifest.json'
            dump(mp, m)
            out = root / 'phase'
            with patch.object(driver, 'provenance', return_value={'tools': {}}):
                code = driver.research_stage('cohort', root, mp, out, dry_run=True)
            self.assertEqual(code, 3)
            verify_archive(out)
            run = json.loads((out / 'run.json').read_text(encoding='utf-8'))
            self.assertTrue(run['dry_run'])
            (root / 'invented_input.txt').write_text('changed after seal', encoding='utf-8')
            with redirect_stdout(io.StringIO()) as console:
                with patch.object(driver, 'provenance', return_value={'tools': {}}):
                    code = driver.main(['verify', '--data-root', str(root), '--output', str(out),
                                        '--seal-sha256', sha(out / 'FINAL_HASHES.json')])
            self.assertEqual(code, 2)
            self.assertEqual(console.getvalue().strip(), 'REJECTED_BEFORE_START')


class ReproductionAggregation(unittest.TestCase):
    def test_hand_calculation_keys_and_order(self):
        rows = [row(trial='1', value=0), row(trial='2', value=6),
                row(condition='B', value=9), row(subject='invented_B', value=20)]
        result = aggregate_records(rows, [list(STRATA)])
        self.assertEqual([r['value'] for r in result], [3, 9, 20])
        other = aggregate_records(list(reversed(rows)), [list(STRATA)])
        self.assertEqual([(r['subject'], r['condition'], r['value']) for r in result],
                         [(r['subject'], r['condition'], r['value']) for r in other])
        self.assertEqual(len(result[0]['leaves']), 2)

    def test_duplicate_missing_nan_and_unsafe_level(self):
        with self.assertRaises(ReproductionError): aggregate_records([row(), row()], [list(STRATA)])
        with self.assertRaises(ReproductionError): aggregate_records([row(value=float('nan'))], [list(STRATA)])
        with self.assertRaises(ReproductionError): aggregate_records([row()], [['metric']])
        bad = row(); bad.pop('subject')
        with self.assertRaises(ReproductionError): aggregate_records([bad], [list(STRATA)])

    def test_hierarchy_equal_group_not_leaf_weighted(self):
        rows = [dict(row(trial='1', value=0), block='x'), dict(row(trial='2', value=6), block='x'),
                dict(row(trial='3', value=9), block='y')]
        result = aggregate_records(rows, [list(STRATA) + ['block'], list(STRATA)])
        self.assertEqual(result[0]['value'], 6)
        self.assertEqual(len(result[0]['leaves']), 3)


class ReproductionComparison(unittest.TestCase):
    def test_known_tolerance_and_unexplained_no_causal_claim(self):
        n, o, p, tol = comparison()
        n['value'] = 10.1
        self.assertEqual(compare_records([n], [o], [p], [tol])[0]['status'], 'IN_TOLERANCE')
        n['value'] = 11
        result = compare_records([n], [o], [p], [tol])[0]
        self.assertEqual(result['status'], 'UNEXPLAINED')
        self.assertIsNone(result['causal_conclusion'])

    def test_metadata_precedes_numeric_and_missing_tolerance(self):
        n, o, p, tol = comparison()
        n['window'] = 'another_window'
        result = compare_records([n], [o], [p], [tol])[0]
        self.assertEqual(result['status'], 'METADATA_DIFFERENT')
        self.assertFalse(result['numeric_compared'])
        self.assertIn('METHOD_DIFFERENT', result['categories'])
        n['window'] = o['window']
        self.assertEqual(compare_records([n], [o], [p], [])[0]['status'], 'TOLERANCE_UNRESOLVED')
        o['locator'] = None
        self.assertEqual(compare_records([n], [o], [p], [tol])[0]['status'], 'PAIRING_UNRESOLVED')

    def test_exact_key_order_unmatched_and_duplicate_pairs(self):
        n, o, p, tol = comparison()
        extra = dict(n, subject='invented_B')
        result = compare_records([extra, n], [o], [p], [tol])
        self.assertEqual(result[0]['status'], 'IN_TOLERANCE')
        self.assertEqual(result[1]['status'], 'UNMATCHED_NEW')
        with self.assertRaises(ReproductionError): compare_records([n], [o], [p, p], [tol])
        with self.assertRaises(ReproductionError): compare_records([n, n], [o], [p], [tol])


if __name__ == '__main__':
    unittest.main()
