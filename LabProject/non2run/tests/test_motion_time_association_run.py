"""Synthetic root-entry checks (entry/SPEC.md R1-R10). No real data or data root."""
import importlib.util
import io as text_io
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

UNIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UNIT/'tools'))
import motion_time_association_io as aio
import motion_time_association_run as run
import motion_time_association_validate
from reproduction_io import dump, load, new_archive, seal, sha, verify_archive

HERE = UNIT/'verification/motion_time_association'


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SOURCE_FIXTURE = _module('association_entry_source_inputs', HERE/'sources/inputs.py')
ENTRY_FIXTURE = _module('association_entry_inputs_for_tests', HERE/'entry/inputs.py')
BOUNDARY = dict(method_status='PROVISIONAL', researcher_status_judge=None, retention_final_judgement=None,
                independent_measurement_validated=False, score_gate='USER_AUTHORIZED_EXPLORATORY_ONLY')


def light_freeze(out):
    # Wiring tests only; R4 and the engineering smoke run the real code freeze.
    (out/'code').mkdir()
    dump(out/'code_version.json', dict(stub='LIGHT_FREEZE_FOR_WIRING_TEST'))


def quiet(call, *args, **kwargs):
    with redirect_stdout(text_io.StringIO()), redirect_stderr(text_io.StringIO()):
        return call(*args, **kwargs)


def gate(base, name, status='PASS_MOTION_TIME_ASSOCIATION_ENGINEERING', sealed=True):
    g = new_archive(base, base/name)
    dump(g/'run.json', dict(status=status, sources=aio.source_manifest(), synthetic_fixture_for_smoke_only=True))
    if sealed:
        seal(g)
    return g


def fake_fit(prepared, c):
    models = []
    for cell in prepared['cells']:
        k = cell['key']
        models.append(dict(k, status='NOT_ESTIMABLE', reason='STUB_FOR_WIRING', beta=None, partial_r=None,
            n_observations=0, n_subjects=0, family=96 if k['outcome'] == 'Score' else 144,
            analysis_role='BASELINE_EXPLORATORY' if k['scenario_axis'] == 'baseline' else 'DESCRIPTIVE_STRESS',
            recording_ids=cell['recording_ids'], method_status='PROVISIONAL', researcher_status_judge=None))
    return dict(models=models, diagnostics=[])


class EntryWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='association_entry_')
        cls.base = Path(cls.tmp.name).resolve()
        cls.root = cls.base/'root'
        cls.root.mkdir()
        fixture = SOURCE_FIXTURE.build(cls.root, load(aio.CONFIG))
        cls.config = cls.base/'synthetic_config.json'
        dump(cls.config, fixture['config'])
        cls.gate = gate(cls.base, 'engineering_pass')
        cls.patch = mock.patch.object(aio, 'freeze', light_freeze)
        cls.patch.start()
        code = cls.cli('preflight', 'shared_preflight', '--engineering', cls.gate)
        cls.preflight = cls.root/'6.Reproducibility/shared_preflight'
        cls.preflight_code = code
        cls.preflight_seal = sha(cls.preflight/'FINAL_HASHES.json') if code == 0 else None

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.tmp.cleanup()

    @classmethod
    def cli(cls, mode, name, *options, config=None):
        argv = [mode, '--data-root', str(cls.root), '--config', str(config or cls.config),
                '--output', str(cls.root/'6.Reproducibility'/name), *map(str, options)]
        return quiet(run.main, argv)

    def stage(self, name):
        return self.root/'6.Reproducibility'/name

    def why(self, name):
        p = self.stage(name)/'failure.txt'
        # TESTED_SOURCE_CHANGED here means a pinned source was edited during the run.
        return p.read_text(encoding='utf-8')[-1200:] if p.is_file() else 'no failure.txt'

    def failure(self, name):
        p = self.stage(name)/'failure.txt'
        self.assertTrue(p.is_file(), 'failure.txt absent')
        self.assertTrue((self.stage(name)/'INCOMPLETE').is_file(), 'failed stage must stay INCOMPLETE')
        return p.read_text(encoding='utf-8')

    def test_R1_missing_required_options_exit_2(self):
        for argv in (['preflight', '--data-root', str(self.root), '--output', str(self.stage('x1'))],
                     ['analyze', '--data-root', str(self.root), '--preflight', 'a', '--output', str(self.stage('x2'))],
                     ['validate', '--data-root', str(self.root), '--report-seal', 'a', '--output', str(self.stage('x3'))],
                     ['preflight', '--engineering', str(self.gate), '--output', str(self.stage('x4'))]):
            with self.subTest(argv=argv[0]), self.assertRaises(SystemExit) as raised:
                quiet(run.main, argv)
            self.assertEqual(raised.exception.code, 2)
        self.assertFalse(any(self.stage(n).exists() for n in ('x1', 'x2', 'x3', 'x4')))

    def test_R2_output_outside_reproducibility_rejected(self):
        argv = ['preflight', '--data-root', str(self.root), '--config', str(self.config),
                '--engineering', str(self.gate), '--output', str(self.root/'elsewhere')]
        with self.assertRaisesRegex(ValueError, 'PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY'):
            quiet(run.main, argv)
        self.assertFalse((self.root/'elsewhere').exists())

    def test_R3_engineering_gate_required(self):
        bad = gate(self.base, 'engineering_fail', status='READY_FOR_SYNTHETIC_INTEGRATION')
        self.assertEqual(self.cli('preflight', 'pre_bad_gate', '--engineering', bad), 2)
        self.assertIn('ENGINEERING_NOT_ACCEPTED', self.failure('pre_bad_gate'))
        unsealed = gate(self.base, 'engineering_unsealed', sealed=False)
        self.assertEqual(self.cli('preflight', 'pre_unsealed_gate', '--engineering', unsealed), 2)
        self.assertIn('INCOMPLETE_ARCHIVE', self.failure('pre_unsealed_gate'))

    def test_R4_preflight_archive_contract_with_real_freeze(self):
        self.patch.stop()
        try:
            code = self.cli('preflight', 'pre_real_freeze', '--engineering', self.gate)
        finally:
            self.patch.start()
        self.assertEqual(code, 0, self.why('pre_real_freeze'))
        out = self.stage('pre_real_freeze')
        verify_archive(out, sha(out/'FINAL_HASHES.json'))
        r = load(out/'run.json')
        self.assertEqual(r['status'], 'PASS_MOTION_TIME_ASSOCIATION_PREFLIGHT')
        self.assertEqual({k: r[k] for k in BOUNDARY}, BOUNDARY)
        self.assertEqual(r['engineering']['seal_sha256'], sha(self.gate/'FINAL_HASHES.json'))
        verify_archive(out/'engineering', r['engineering']['seal_sha256'])
        manifest = load(out/'source_manifest.json')
        for key in ('references', 'score_cells', 'staging_cells', 'identity_mapping', 'pairing_jobs', 'inputs_before'):
            self.assertIn(key, manifest)
        self.assertNotIn('rows', manifest)
        self.assertEqual(len(load(out/'rows.json')), 162)
        self.assertEqual([x['capture_trial'] for x in load(out/'recordings.json')], [2])
        self.assertEqual(load(out/'references.json'), manifest['references'])
        self.assertEqual(load(out/'analysis_config.json'), load(self.config))
        command = (out/'RUN.ps1').read_text(encoding='utf-8')
        self.assertIn(str(out/'code/tools/motion_time_association_run.py'), command)
        self.assertIn(' preflight ', command)
        self.assertTrue((out/'code/tools/motion_time_association_run.py').is_file())
        journal = (out/'EXECUTION_LOG.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(journal), 1)
        self.assertIn('COMPUTATION_COMPLETE_BEFORE_FREEZE', journal[0])

    def test_R5_analyze_rejects_wrong_preflight_seal(self):
        self.assertEqual(self.preflight_code, 0, self.why('shared_preflight'))
        code = self.cli('analyze', 'ana_wrong_seal', '--preflight', '6.Reproducibility/shared_preflight',
                        '--preflight-seal', '0'*64)
        self.assertEqual(code, 2)
        self.assertIn('SEAL_HASH_MISMATCH', self.failure('ana_wrong_seal'))
        # The seal gate precedes all computation (a late re-check is defence in depth only).
        self.assertFalse((self.stage('ana_wrong_seal')/'models.json').exists(), 'models fitted before seal gate')
        self.assertIn('preflight_input', self.failure('ana_wrong_seal'))

    def test_R6_analyze_wiring_with_stub_models_and_report(self):
        self.assertEqual(self.preflight_code, 0)
        seen = {}

        def fake_report(out, models, diagnostics, cohorts, sensitivity, manifest, c):
            seen.update(tables=[(Path(out)/n).is_file() for n in ('models.csv', 'sensitivity.csv', 'models.json')],
                        models=len(models), cells=len(cohorts['cells']), sensitivity=len(sensitivity), config=c)
            return dict(total_models=len(models), method_status='PROVISIONAL')
        with mock.patch.object(run.models, 'fit_models', fake_fit), mock.patch.object(run.report, 'build_report', fake_report):
            code = self.cli('analyze', 'ana_stub', '--preflight', '6.Reproducibility/shared_preflight',
                            '--preflight-seal', self.preflight_seal)
        self.assertEqual(code, 0, self.why('ana_stub'))
        out = self.stage('ana_stub')
        verify_archive(out, sha(out/'FINAL_HASHES.json'))
        self.assertEqual(seen.get('tables'), [True, True, True])
        self.assertEqual((seen['models'], seen['cells'], seen['sensitivity']), (6480, 6480, 6240))
        refs = load(out/'references.json')
        preflight = [r for r in refs if r['role'] == 'preflight']
        self.assertEqual(preflight, [dict(role='preflight', path='6.Reproducibility/shared_preflight',
                                          seal_sha256=self.preflight_seal)])
        self.assertEqual(refs[1:], load(self.preflight/'references.json'))
        cohorts = load(out/'cohorts.json')['cells']
        self.assertEqual(len(cohorts), 6480)
        self.assertTrue(all('rows' not in cell and cell['n_rows'] == len(cell['recording_ids']) for cell in cohorts))
        self.assertEqual(load(out/'rows.json'), load(self.preflight/'rows.json'))
        self.assertFalse((out/'source_manifest.json').exists())
        for name in ('models.json', 'models.csv', 'diagnostics.json', 'sensitivity.json', 'sensitivity.csv', 'cohort_audit.json'):
            self.assertTrue((out/name).is_file(), name)
        r = load(out/'run.json')
        self.assertEqual(r['status'], 'MOTION_TIME_ASSOCIATION_ANALYSIS_COMPLETE')
        self.assertEqual({k: r[k] for k in BOUNDARY}, BOUNDARY)
        self.assertEqual(r['counts']['models'], 6480)
        self.assertEqual(r['preflight'], dict(path='6.Reproducibility/shared_preflight', seal_sha256=self.preflight_seal))
        self.assertIn('--preflight-seal', (out/'RUN.ps1').read_text(encoding='utf-8'))

    def test_R7_analyze_rejects_preflight_from_other_config(self):
        self.assertEqual(self.preflight_code, 0)
        code = self.cli('analyze', 'ana_other_config', '--preflight', '6.Reproducibility/shared_preflight',
                        '--preflight-seal', self.preflight_seal, config=aio.CONFIG)
        self.assertEqual(code, 2)
        self.assertIn('PREFLIGHT_CONFIG_OR_STATUS_CONFLICT', self.failure('ana_other_config'))

    def test_R8_validate_exit_reflects_sealed_status(self):
        for name, status, expected in (('val_fail', 'FAIL_MOTION_TIME_ASSOCIATION_POSTSEAL', 1),
                                       ('val_pass', 'PASS_MOTION_TIME_ASSOCIATION_POSTSEAL', 0)):
            def fake_validate(root, out, args, c, status=status):
                dump(Path(out)/'checks.json', [dict(check='stub', passed=status.startswith('PASS'), error=False)])
                return dict(status=status, report=args.report, report_seal_sha256=args.report_seal,
                            method_status='PROVISIONAL', researcher_status_judge=None)
            with self.subTest(status=status), mock.patch.object(motion_time_association_validate, 'validate', fake_validate):
                code = self.cli('validate', name, '--report', 'r', '--report-seal', 's')
                self.assertEqual(code, expected)
                out = self.stage(name)
                verify_archive(out, sha(out/'FINAL_HASHES.json'))
                self.assertEqual(load(out/'run.json')['status'], status)

    def test_R10_mixed_task_endpoint_missingness_preflight(self):
        # Regression for the former sources defect (entry/WORKLOG.md): pandas
        # turned None into NaN in mixed endpoint columns; fixed in sources 75101b10.
        root = self.base/'mixed_root'
        fixture = ENTRY_FIXTURE.build(root, load(aio.CONFIG), people=2, gridshot=True, missing_score=True)
        config = self.base/'mixed_config.json'
        dump(config, fixture['config'])
        output = root/'6.Reproducibility/mixed_preflight'
        code = quiet(run.main, ['preflight', '--data-root', str(root), '--config', str(config),
                                '--engineering', str(self.gate), '--output', str(output)])
        self.assertEqual(code, 0, (output/'failure.txt').read_text(encoding='utf-8')[-800:] if (output/'failure.txt').exists() else '')
        rows = load(output/'rows.json')
        gridshot = [r for r in rows if r['task'] == 'GridShot']
        self.assertTrue(gridshot and all(r['hittcount'] is None and r['hittcount_status'] == 'NOT_AVAILABLE_COLUMN' for r in gridshot))
        blank = [r for r in rows if r['job_id'] == 'synthetic_lf_1_DA']
        self.assertTrue(blank and all(r['Score'] is None and r['Score_status'] == 'MISSING_OR_NONNUMERIC' for r in blank))


@unittest.skipUnless(os.environ.get('MOTION_TIME_ASSOCIATION_E2E') == '1',
                     'Set MOTION_TIME_ASSOCIATION_E2E=1 (about 4 minutes); engineering smoke always runs it')
class EndToEndSyntheticChain(unittest.TestCase):
    def test_R9_real_cli_chain_preflight_analyze_validate(self):
        import motion_time_association_engineering as engineering
        with tempfile.TemporaryDirectory(prefix='association_e2e_') as tmp:
            result = engineering.synthetic_chain(tmp)
        steps = {s['step']: s for s in result['steps']}
        self.assertEqual(list(steps), ['preflight', 'analyze_wrong_seal', 'analyze', 'validate'])
        for name, step in steps.items():
            self.assertTrue(step['passed'], name)
        self.assertEqual(steps['analyze']['counts']['models'], 6480)
        self.assertGreater(steps['analyze']['counts']['estimated_baseline'], 0)
        self.assertEqual(steps['validate']['status'], 'PASS_MOTION_TIME_ASSOCIATION_POSTSEAL')
        self.assertEqual(steps['validate']['failures'], 0)
        self.assertEqual(result['status'], 'PASS_SYNTHETIC_CHAIN')


if __name__ == '__main__':
    unittest.main()
