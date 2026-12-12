"""Synthetic engineering-aggregation checks (entry/SPEC.md E1-E7). Heavy gates are stubbed."""
from contextlib import redirect_stderr, redirect_stdout
import io as text_io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

UNIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UNIT/'tools'))
import motion_time_association_engineering as eng
import motion_time_association_io as aio
from reproduction_io import dump, load, sha, verify_archive

HERE = UNIT/'verification/motion_time_association'
# D016 known answer, independent of the production constant.
NAVIGATION = tuple('LabProject/non2run/'+n for n in
                   ('README.md', 'PROGRESS.md', 'READINESS.md', 'NAVIGATION_HANDOFF.md', 'ARCHIVE_NAVIGATION.md'))
OTHER_GUARDED = ('LabProject/non2run/tools/historical.py', 'LabProject/non2run/CORTEX_TIMING_DECISIONS.md',
                 'LabProject/non2run/docs/README.md')


def quiet(call, *args, **kwargs):
    with redirect_stdout(text_io.StringIO()), redirect_stderr(text_io.StringIO()):
        return call(*args, **kwargs)


class CheckedRunAndAcceptance(unittest.TestCase):
    def test_E1_checked_run_separates_assertions_errors_and_json_checks(self):
        with tempfile.TemporaryDirectory(prefix='association_engineering_run_') as tmp:
            d = Path(tmp)
            (d/'test_ok.py').write_text('import unittest\nclass T(unittest.TestCase):\n def test_a(self): pass\n def test_b(self): pass\n', encoding='utf-8')
            (d/'test_fail.py').write_text('import unittest\nclass T(unittest.TestCase):\n def test_a(self): self.assertEqual(1, 2)\n', encoding='utf-8')
            (d/'test_err.py').write_text('import missing_module_for_synthetic_check\n', encoding='utf-8')
            (d/'test_xfail.py').write_text('import unittest\nclass T(unittest.TestCase):\n @unittest.expectedFailure\n def test_a(self): self.assertEqual(1, 2)\n def test_b(self): pass\n', encoding='utf-8')
            (d/'checks_json.py').write_text("import json,sys\nprint('PASS a')\nprint(json.dumps(dict(passed=['a','b'],assertion_failures=['c'],errors=[],exit_code=1)))\nsys.exit(1)\n", encoding='utf-8')
            (d/'crash.py').write_text("raise RuntimeError('synthetic crash')\n", encoding='utf-8')
            unittest_cmd = lambda p: ['-m', 'unittest', 'discover', '-s', '.', '-p', p]
            pick = lambda r: (r['tests'], r['assertion_failures'], r['errors'], r['exit_code'])
            self.assertEqual(pick(eng.checked_run(unittest_cmd('test_ok.py'), d)), (2, 0, 0, 0))
            self.assertEqual(pick(eng.checked_run(unittest_cmd('test_fail.py'), d)), (1, 1, 0, 1))
            err = eng.checked_run(unittest_cmd('test_err.py'), d)
            self.assertGreaterEqual(err['errors'], 1)
            self.assertEqual(err['assertion_failures'], 0)
            self.assertEqual(pick(eng.checked_run(unittest_cmd('test_xfail.py'), d)), (2, 0, 0, 0))
            self.assertEqual(pick(eng.checked_run(['checks_json.py'], d)), (3, 1, 0, 1))
            crash = eng.checked_run(['crash.py'], d)
            self.assertEqual((crash['tests'], crash['errors']), (0, 1))

    def test_E2_acceptable_never_counts_crash_or_empty_run(self):
        r = lambda tests, failures, errors, exit_code: dict(tests=tests, assertion_failures=failures, errors=errors, exit_code=exit_code)
        self.assertTrue(eng.acceptable(r(3, 0, 0, 0)))
        self.assertFalse(eng.acceptable(r(3, 1, 0, 1)))
        self.assertFalse(eng.acceptable(r(0, 0, 0, 0)))
        self.assertTrue(eng.acceptable(r(3, 1, 0, 1), mutant=True))
        for bad in (r(3, 1, 1, 1), r(3, 0, 1, 1), r(0, 0, 1, 1), r(3, 0, 0, 1), r(3, 1, 0, 0), r(3, 0, 0, 0)):
            with self.subTest(bad=bad):
                self.assertFalse(eng.acceptable(bad, mutant=True))


class EvidenceBinding(unittest.TestCase):
    """Copies of the real evidence plus the files they hash; tampering must fail."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='association_engineering_evidence_')
        self.unit = Path(self.tmp.name)/'repo/LabProject/non2run'
        self.here = self.unit/'verification/motion_time_association'
        models = load(HERE/'models/verification_results.json')
        # round_06 supersedes round_05 (D018 covariance rule; io.py and validator changed); round_01-05 are history.
        validation = load(HERE/'validation/validator_mutation_round_06.json')
        self.validation_bound, self.validation_mutants = len(validation['source_sha256']), len(validation['results'])-1
        names = [*models['hashes'], *validation['source_sha256'], 'tools/motion_time_association_sources.py',
                 'tests/test_motion_time_association_sources.py', *eng.ENTRY_BOUND,
                 'verification/motion_time_association/models/verification_results.json',
                 'verification/motion_time_association/models/mutation_results.json',
                 *('verification/motion_time_association/sources/evidence_%02d/RESULTS.json' % n for n in (3, 4, 5)),
                 *('verification/motion_time_association/validation/'+n for n in
                   ('validator_mutation_round_01.json', 'validator_mutation_round_02.json', 'validator_mutation_round_03.json',
                    'validator_mutation_round_04.json', 'validator_mutation_round_05.json', 'validator_mutation_round_06.json',
                    'spec_mutation_results.json', 'cohort_spec_mutation_results.json'))]
        for name in dict.fromkeys(names):
            (self.unit/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(UNIT/name, self.unit/name)

    def tearDown(self):
        self.tmp.cleanup()

    def edit_json(self, name, change):
        p = self.here/name
        value = load(p)
        change(value)
        p.write_text(json.dumps(value), encoding='utf-8')

    def test_E3_current_evidence_accepted_and_sha_bound(self):
        try:  # newest SHA-bound round (round_06) must bind; stale round_05 must not be selected
            result = eng.unit_evidence(self.here, self.unit)
        except ValueError as exc:
            self.fail('current evidence rejected: '+str(exc))
        self.assertEqual(result['models']['status'], 'PASS_CURRENT_SOURCE_SHA')
        self.assertEqual(result['sources']['status'], 'PASS_CURRENT_SOURCE_SHA')
        self.assertTrue(result['sources']['evidence'][0]['path'].endswith('sources/evidence_05/RESULTS.json'))
        self.assertEqual(result['sources']['mutants'], 16)
        self.assertEqual(result['validation']['status'], 'PASS_CURRENT_SOURCE_SHA')
        self.assertTrue(result['validation']['evidence'][0]['path'].endswith('validator_mutation_round_06.json'))
        # D018 adds three covariance mutants (11 -> 14); bound files unchanged at 12. Both must match the file.
        self.assertEqual((self.validation_bound, self.validation_mutants), (12, 14))
        self.assertEqual((result['validation']['bound_files'], result['validation']['mutants']),
                         (self.validation_bound, self.validation_mutants))
        history = {Path(r['path']).name for r in result['validation']['historical_not_gating']}
        self.assertEqual(history, {'validator_mutation_round_01.json', 'validator_mutation_round_02.json', 'validator_mutation_round_03.json',
                                   'validator_mutation_round_04.json', 'validator_mutation_round_05.json',
                                   'spec_mutation_results.json', 'cohort_spec_mutation_results.json'})
        self.assertEqual(result['models']['mutants'], 12)
        with (self.unit/'tools/motion_time_association_sources.py').open('a', encoding='utf-8') as f:
            f.write('\n# changed\n')
        with self.assertRaisesRegex(ValueError, 'UNIT_SOURCE_CHANGED:sources'):
            eng.unit_evidence(self.here, self.unit)

    def test_E3_models_hash_and_killed_flags(self):
        with (self.unit/'tools/motion_time_association_models.py').open('a', encoding='utf-8') as f:
            f.write('\n# changed\n')
        with self.assertRaisesRegex(ValueError, 'UNIT_SOURCE_CHANGED:models:tools/motion_time_association_models.py'):
            eng.unit_evidence(self.here, self.unit)

    def test_E3_survivor_or_crash_is_not_a_kill(self):
        cases = [('models/mutation_results.json', lambda v: v[1].update(killed_by_assertion_without_error=False)),
                 ('sources/evidence_05/RESULTS.json', lambda v: v['records'][1].update(errors=1)),
                 ('sources/evidence_05/RESULTS.json', lambda v: v['records'][0].update(exit_code=1)),
                 ('validation/validator_mutation_round_06.json', lambda v: v['results'][2].update(errors=1)),
                 ('validation/validator_mutation_round_06.json', lambda v: v['results'][3]['repo_tests'].update(errors=1)),
                 ('validation/validator_mutation_round_06.json', lambda v: v.update(status='NEEDS_REVIEW'))]
        for name, change in cases:
            with self.subTest(name=name):
                original = (self.here/name).read_bytes()
                self.edit_json(name, change)
                with self.assertRaisesRegex(ValueError, 'UNIT_EVIDENCE_NOT_PASS|UNIT_M0_ABSENT'):
                    eng.unit_evidence(self.here, self.unit)
                (self.here/name).write_bytes(original)

    def test_E3_stale_validation_history_never_gates(self):
        self.edit_json('validation/validator_mutation_round_02.json', lambda v: v[1].update(errors=5, killed_by_assertion=False))
        try:
            status = eng.unit_evidence(self.here, self.unit)['validation']['status']
        except ValueError as exc:
            self.fail('current evidence rejected: '+str(exc))
        self.assertEqual(status, 'PASS_CURRENT_SOURCE_SHA')

    def test_E3_validation_round_binds_every_recorded_sha(self):
        target = self.unit/'verification/motion_time_association/validation/validator_checks.py'
        with target.open('a', encoding='utf-8') as f:
            f.write('\n# changed\n')
        with self.assertRaisesRegex(ValueError, 'UNIT_SOURCE_CHANGED:validation:verification/motion_time_association/validation/validator_checks.py'):
            eng.unit_evidence(self.here, self.unit)

    def test_E3_sources_latest_current_pass_round_binds(self):
        current = load(self.here/'sources/evidence_05/RESULTS.json')
        newer = self.here/'sources/evidence_06/RESULTS.json'
        newer.parent.mkdir()
        for status, sha_value, expected in (('NEEDS_REVIEW', current['source_sha256'], 'evidence_05'),
                                            ('PASS', '0'*64, 'evidence_05'),
                                            ('PASS', current['source_sha256'], 'evidence_06')):
            with self.subTest(status=status, sha=sha_value[:4]):
                newer.write_text(json.dumps(dict(current, status=status, source_sha256=sha_value)), encoding='utf-8')
                try:
                    bound = eng.unit_evidence(self.here, self.unit)['sources']['evidence'][0]['path']
                except ValueError as exc:
                    self.fail('current PASS round rejected: '+str(exc))
                self.assertIn(expected+'/RESULTS.json', bound)

    def test_E3_fresh_validator_rows_crash_is_not_a_kill(self):
        row = lambda name, failures, errors, code, killed: dict(mutant=name, assertion_failures=failures, errors=errors,
                                                               exit_code=code, killed_by_assertion=killed)
        good = [row('M0', 0, 0, 0, False), row('m1', 1, 0, 1, True)]
        self.assertEqual(eng._rows_pass(good, 'validation/fresh'), 1)
        for bad in ([row('M0', 0, 0, 0, False), row('m1', 1, 1, 1, True)],
                    [row('M0', 0, 0, 0, False), row('m1', 0, 0, 0, False)],
                    [row('M0', 1, 0, 1, False), row('m1', 1, 0, 1, True)]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'UNIT_EVIDENCE_NOT_PASS'):
                eng._rows_pass(bad, 'validation/fresh')

    def test_E3_entry_evidence_absent_pending_stale_fatal(self):
        status, ready = eng.entry_evidence(self.here, self.unit)
        self.assertEqual((status['status'], ready), ('PENDING_ENTRY_MUTATION_EVIDENCE', False))
        ok = dict(tests=5, assertion_failures=0, errors=0, exit_code=0)
        kill = dict(tests=5, assertion_failures=1, errors=0, exit_code=1)
        evidence = dict(status='PASS', source_sha256={n: sha(self.unit/n) for n in eng.ENTRY_BOUND},
                        rows=[dict(mutant='M0', tests=ok), dict(mutant='m1', tests=kill)])
        target = self.here/'entry/evidence_01/RESULTS.json'
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(evidence), encoding='utf-8')
        status, ready = eng.entry_evidence(self.here, self.unit)
        self.assertTrue(ready)
        self.assertEqual(status['mutants'], 1)
        evidence['rows'][1]['tests'] = dict(kill, errors=1)
        target.write_text(json.dumps(evidence), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'UNIT_EVIDENCE_NOT_PASS:entry'):
            eng.entry_evidence(self.here, self.unit)
        evidence['rows'][1]['tests'] = kill
        evidence['source_sha256']['tools/motion_time_association_run.py'] = '0'*64
        target.write_text(json.dumps(evidence), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'UNIT_SOURCE_CHANGED:entry'):
            eng.entry_evidence(self.here, self.unit)

    def test_E3_latest_entry_round_binds_and_history_is_kept(self):
        ok = dict(tests=5, assertion_failures=0, errors=0, exit_code=0)
        kill = dict(tests=5, assertion_failures=1, errors=0, exit_code=1)
        current = {n: sha(self.unit/n) for n in eng.ENTRY_BOUND}
        rounds = {1: dict(status='NEEDS_REVIEW', source_sha256={n: '0'*64 for n in current},
                          rows=[dict(mutant='M0', tests=ok), dict(mutant='m1', tests=ok)]),
                  2: dict(status='PASS', source_sha256=current, rows=[dict(mutant='M0', tests=ok), dict(mutant='m1', tests=kill)])}
        for number, value in rounds.items():
            target = self.here/f'entry/evidence_{number:02d}/RESULTS.json'
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps(value), encoding='utf-8')
        try:
            status, ready = eng.entry_evidence(self.here, self.unit)
        except ValueError as exc:  # a stale older round must not be the one bound
            self.fail('latest round not selected: '+str(exc))
        self.assertTrue(ready)
        self.assertTrue(status['path'].endswith('entry/evidence_02/RESULTS.json'))

    def test_E6_baseline_guard_detects_changed_historical_bytes(self):
        tracked = self.unit/'tools/historical.py'
        tracked.write_text('x = 1\n', encoding='utf-8')
        repo = self.unit.parents[1]
        for name in NAVIGATION:
            (repo/name).write_text('# navigation\n', encoding='utf-8')
        dump(self.here/'BASELINE.json', dict(head='synthetic', files={'LabProject/non2run/tools/historical.py': sha(tracked),
                                                                      **{n: sha(repo/n) for n in NAVIGATION}}))
        self.assertEqual(eng.baseline_guard(self.here, self.unit)['files'], 1+len(NAVIGATION))
        tracked.write_text('x = 2\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'HISTORICAL_BASELINE_CHANGED'):
            eng.baseline_guard(self.here, self.unit)


class BaselineGuardD016(unittest.TestCase):
    """Synthetic BASELINE: five navigation docs reported, everything else byte-guarded."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='association_engineering_baseline_')
        self.addCleanup(tmp.cleanup)
        self.unit = Path(tmp.name)/'repo/LabProject/non2run'
        self.here = self.unit/'verification/motion_time_association'
        self.here.mkdir(parents=True)
        self.repo = self.unit.parents[1]
        for name in (*NAVIGATION, *OTHER_GUARDED):
            (self.repo/name).parent.mkdir(parents=True, exist_ok=True)
            (self.repo/name).write_text('# base '+name+'\n', encoding='utf-8')
        self.files = {n: sha(self.repo/n) for n in (*NAVIGATION, *OTHER_GUARDED)}
        dump(self.here/'BASELINE.json', dict(head='synthetic', files=self.files))

    def report(self):
        guard = eng.baseline_guard(self.here, self.unit)
        rows = guard['unguarded_navigation']
        return guard, [(r['path'], r['present'], r['unchanged_from_base']) for r in rows]

    def test_E6_constant_is_the_d016_list(self):
        self.assertEqual(getattr(aio, 'BASELINE_UNGUARDED_NAVIGATION', None), NAVIGATION)

    def test_E6_unchanged_tree_reports_every_excluded_file(self):
        try:
            guard, rows = self.report()
        except (KeyError, ValueError) as exc:
            self.fail('navigation report absent: '+repr(exc))
        self.assertEqual(rows, [(n, True, True) for n in NAVIGATION])
        self.assertEqual((guard['status'], guard['files'], guard['guarded_files']),
                         ('PASS_HISTORICAL_BYTES_UNCHANGED', len(self.files), len(OTHER_GUARDED)))
        self.assertEqual(guard['manifest_sha256'], sha(self.here/'BASELINE.json'))

    def test_E6_changed_navigation_doc_accepted_and_reported_changed(self):
        for name in NAVIGATION:
            with self.subTest(name=name):
                p = self.repo/name
                original = p.read_bytes()
                p.write_bytes(original+b'other workstream edit\n')
                try:
                    guard, rows = self.report()
                except (KeyError, ValueError) as exc:
                    self.fail('navigation edit rejected or unreported: '+repr(exc))
                finally:
                    p.write_bytes(original)
                self.assertEqual(rows, [(n, True, n != name) for n in NAVIGATION])
        (self.repo/NAVIGATION[-1]).unlink()
        try:
            guard, rows = self.report()
        except (KeyError, ValueError, OSError) as exc:
            self.fail('deleted navigation doc rejected or unreported: '+repr(exc))
        self.assertEqual(rows, [(n, n != NAVIGATION[-1], n != NAVIGATION[-1]) for n in NAVIGATION])

    def test_E6_any_other_baseline_file_changed_rejected(self):
        for name in OTHER_GUARDED:
            with self.subTest(name=name):
                p = self.repo/name
                original = p.read_bytes()
                p.write_bytes(original+b'changed\n')
                try:
                    with self.assertRaisesRegex(ValueError, 'HISTORICAL_BASELINE_CHANGED:'+name):
                        eng.baseline_guard(self.here, self.unit)
                finally:
                    p.write_bytes(original)

    def test_E6_exclusion_entry_missing_from_baseline_rejected(self):
        for name in NAVIGATION:
            with self.subTest(name=name):
                (self.here/'BASELINE.json').write_text(json.dumps(dict(head='synthetic', files={
                    k: v for k, v in self.files.items() if k != name})), encoding='utf-8')
                try:
                    with self.assertRaisesRegex(ValueError, 'BASELINE_EXCLUSION_NOT_IN_BASELINE:'+name):
                        eng.baseline_guard(self.here, self.unit)
                except KeyError as exc:
                    self.fail('missing exclusion not rejected by code: '+repr(exc))


class FreshUnits(unittest.TestCase):
    def test_E7_required_optional_and_failing_unit_tests(self):
        with tempfile.TemporaryDirectory(prefix='association_engineering_fresh_') as tmp:
            unit = Path(tmp)
            (unit/'tests').mkdir()
            (unit/'tests/test_req.py').write_text('import unittest\nclass T(unittest.TestCase):\n def test_a(self): pass\n', encoding='utf-8')
            fresh = {'a': dict(tests=['test_req.py'], checks=[]), 'b': dict(tests=['test_optional.py'], checks=[], optional=True)}
            with mock.patch.dict(eng.FRESH, fresh, clear=True):
                result = eng.fresh_units(unit)
                self.assertEqual(result['a']['status'], 'PASS_FRESH')
                self.assertEqual(result['b']['status'], 'ABSENT_OPTIONAL')
                (unit/'tests/test_req.py').write_text('import unittest\nclass T(unittest.TestCase):\n def test_a(self): self.fail()\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'FRESH_UNIT_CHECK_NOT_PASS:a'):
                    eng.fresh_units(unit)
            with mock.patch.dict(eng.FRESH, {'c': dict(tests=['test_absent.py'], checks=[])}, clear=True):
                with self.assertRaisesRegex(ValueError, 'REQUIRED_UNIT_TEST_ABSENT'):
                    eng.fresh_units(unit)


def chain(status):
    step = dict(step='preflight', passed=status == 'PASS_SYNTHETIC_CHAIN', failure_tail='ValueError: SYNTHETIC_BLOCKER\n')
    return dict(status=status, steps=[step])


class EngineeringStatus(unittest.TestCase):
    def run_engineering(self, smoke_status='PASS_SYNTHETIC_CHAIN', entry_ready=True, manifests=None):
        tmp = tempfile.TemporaryDirectory(prefix='association_engineering_status_')
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)/'engineering'
        smoke = dict(status='PASS_SYNTHETIC_SMOKE' if smoke_status == 'PASS_SYNTHETIC_CHAIN' else 'FAIL_SYNTHETIC_SMOKE',
                     scenarios={'single_task_estimable': chain('PASS_SYNTHETIC_CHAIN'), 'mixed_endpoint_missingness': chain(smoke_status)})
        entry = (dict(status='PASS_CURRENT_SOURCE_SHA'), True) if entry_ready else (dict(status='PENDING_ENTRY_MUTATION_EVIDENCE'), False)
        patches = [mock.patch.object(eng, 'fresh_units', lambda: {'models': dict(status='PASS_FRESH'), 'validation': dict(status='PASS_FRESH')}),
                   mock.patch.object(eng, 'fresh_validator_mutations', lambda: dict(status='PASS_FRESH_CURRENT_SOURCE')),
                   mock.patch.object(eng, 'unit_evidence', lambda: {'models': dict(status='PASS_CURRENT_SOURCE_SHA')}),
                   mock.patch.object(eng, 'entry_evidence', lambda: entry),
                   mock.patch.object(eng, 'baseline_guard', lambda: dict(status='PASS_HISTORICAL_BYTES_UNCHANGED')),
                   mock.patch.object(eng, 'smoke', lambda: smoke),
                   mock.patch.object(aio, 'check_sources', lambda expected: None)]
        if manifests is not None:
            patches.append(mock.patch.object(aio, 'source_manifest', mock.Mock(side_effect=manifests)))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return quiet(eng.engineering, out), out

    def test_E4_all_gates_pass_gives_accepted_sealed_archive(self):
        code, out = self.run_engineering()
        self.assertEqual(code, 0)
        verify_archive(out, sha(out/'FINAL_HASHES.json'))
        r = load(out/'run.json')
        self.assertEqual(r['status'], 'PASS_MOTION_TIME_ASSOCIATION_ENGINEERING')
        self.assertEqual(r['blockers'], [])
        self.assertTrue(r['sources'])
        self.assertEqual((r['method_status'], r['researcher_status_judge'], r['independent_measurement_validated']),
                         ('PROVISIONAL', None, False))
        self.assertEqual(aio.check_engineering(out)['status'], 'PASS_MOTION_TIME_ASSOCIATION_ENGINEERING')
        for name in ('units.json', 'evidence.json', 'smoke.json', 'version.json', 'RUN.ps1'):
            self.assertTrue((out/name).is_file(), name)

    def test_E4_failed_smoke_is_sealed_but_never_pass(self):
        code, out = self.run_engineering(smoke_status='FAIL_SYNTHETIC_CHAIN')
        self.assertEqual(code, 1)
        verify_archive(out, sha(out/'FINAL_HASHES.json'))
        r = load(out/'run.json')
        self.assertEqual(r['status'], 'READY_FOR_SYNTHETIC_INTEGRATION')
        self.assertEqual(r['blockers'], ['SMOKE_MIXED_ENDPOINT_MISSINGNESS:preflight:ValueError: SYNTHETIC_BLOCKER'])
        with self.assertRaisesRegex(ValueError, 'ENGINEERING_NOT_ACCEPTED'):
            aio.check_engineering(out)

    def test_E4_pending_entry_evidence_blocks_pass(self):
        code, out = self.run_engineering(entry_ready=False)
        self.assertEqual(code, 1)
        r = load(out/'run.json')
        self.assertEqual(r['status'], 'READY_FOR_SYNTHETIC_INTEGRATION')
        self.assertIn('PENDING_ENTRY_MUTATION_EVIDENCE', r['blockers'])

    def test_E5_sources_changed_during_run_is_unsealed_failure(self):
        code, out = self.run_engineering(manifests=[{'tools/a.py': '1'}, {'tools/a.py': '2'}])
        self.assertEqual(code, 1)
        self.assertTrue((out/'INCOMPLETE').is_file())
        self.assertFalse((out/'run.json').exists())
        self.assertEqual(load(out/'error.json')['reason'], 'ENGINEERING_SOURCES_CHANGED_DURING_RUN')


if __name__ == '__main__':
    unittest.main()
