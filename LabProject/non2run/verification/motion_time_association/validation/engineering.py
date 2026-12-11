"""Synthetic validator M0/mutations; never changes production or study archives."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import io
import unittest

UNIT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(UNIT/'tools'),str(Path(__file__).parent)]
from validator_checks import check_validator, check_artifacts

# Files whose content this evidence is bound to (validator under test, its
# checks, this harness, the repo test column and the runtime code they import).
BOUND_FILES = [
    'tools/motion_time_association_validate.py',
    'tools/reproduction_io.py',
    'verification/motion_time_association/validation/validator_checks.py',
    'verification/motion_time_association/validation/io_checks.py',
    'verification/motion_time_association/validation/inputs.py',
    'verification/motion_time_association/validation/checks.py',
    'verification/motion_time_association/validation/cohort_checks.py',
    'verification/motion_time_association/validation/engineering.py',
    'tests/test_motion_time_association_validation.py',
    'tools/motion_time_association_models.py',
    'tools/motion_time_association_sources.py',
    'tools/motion_time_association_io.py',
]


def source_sha256():
    return {name:hashlib.sha256((UNIT/name).read_bytes()).hexdigest() for name in BOUND_FILES}


def run(output, evidence=None):
    utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    before = source_sha256()
    source = (UNIT/'tools/motion_time_association_validate.py').read_text(encoding='utf-8-sig')
    mutants = {
        'M0': None,
        'skip_beta_comparison': ("for name in ('beta','partial_r'):","for name in ('partial_r',):"),
        'skip_covariance_comparison': ("np.testing.assert_allclose(model['covariance'], oracle['covariance'], rtol=1e-9, atol=1e-8)","pass"),
        'skip_recording_membership': ("for field in ('pre_model_ids', 'recording_ids'):","for field in ('pre_model_ids',):"),
        'allow_stress_inference': ("assert not FORBIDDEN_INFERENCE.intersection(value), 'INFERENCE_IN_STRESS'","pass"),
        'formula_cache_as_score': ("value = cell['value']\n    if cell['type'] == 'f'", "value = cell['cache'] if cell['type']=='f' else cell['value']\n    if False"),
        'GridShot_uses_capture': ("job['staging_trial'] if job['system'] == 'Cortex' and job['task'] == 'GridShot' else job['capture_trial']","job['capture_trial']"),
        'ignore_normalized_value': ("np.testing.assert_equal(row[metric], expected)","pass"),
        'ignore_source_pointer': ("assert (pointer['source_role'],pointer['file'],pointer['row_index']) == (role,filename,number)","pass"),
        'skip_sensitivity_delta': ("np.testing.assert_equal(row['delta_'+field],delta)","pass"),
        'skip_report_total': ("assert facts['total_models'] == len(models)","pass"),
        'skip_report_links': ("assert source(report,link.split('#')[0]).is_file(), 'BROKEN_REPORT_LINK'","pass"),
    }
    results = []
    with tempfile.TemporaryDirectory(prefix='association-validator-synthetic-') as name:
        for mutant, change in mutants.items():
            code = source
            if change:
                old,new = change
                assert old in code, mutant
                code = code.replace(old,new)
            path = Path(name)/(mutant+'.py')
            path.write_text(code,encoding='utf-8')
            spec = importlib.util.spec_from_file_location('validator_'+mutant,path)
            module = importlib.util.module_from_spec(spec)
            passed, failures, errors = [], [], []
            try:
                spec.loader.exec_module(module)
                passed.extend(check_validator(module))
                passed.extend(check_artifacts(module))
            except AssertionError as exc:
                failures.append(str(exc))
            except Exception as exc:
                errors.append(type(exc).__name__+': '+str(exc))
            sys.modules['motion_time_association_validate'] = module
            test_path = UNIT/'tests/test_motion_time_association_validation.py'
            test_spec = importlib.util.spec_from_file_location('validator_repo_test_'+mutant,test_path)
            test_module = importlib.util.module_from_spec(test_spec)
            test_spec.loader.exec_module(test_module)
            stream = io.StringIO()
            suite = unittest.defaultTestLoader.loadTestsFromModule(test_module)
            repo = unittest.TextTestRunner(stream=stream,verbosity=0).run(suite)
            repo_result = dict(tests=repo.testsRun,assertion_failures=len(repo.failures),errors=len(repo.errors),
                exit_code=int(not repo.wasSuccessful()))
            row = dict(mutant=mutant,pass_count=len(passed),assertion_failures=len(failures),errors=len(errors),
                exit_code=int(bool(failures or errors)),killed_by_assertion=bool(failures) and not errors,
                repo_tests=repo_result,
                detail=dict(passed=passed,assertion_failures=failures,errors=errors))
            results.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='detail'}),flush=True)
    after = source_sha256()
    m0, mutants_rows = results[0], results[1:]
    # Crashes never count as kills; core and repo columns are judged separately.
    summary = dict(
        mutants=len(mutants_rows),
        core_M0_clean=m0['exit_code']==0,
        core_killed_by_assertion=sum(r['killed_by_assertion'] for r in mutants_rows),
        core_errors=sum(r['errors'] for r in results),
        repo_M0_clean=m0['repo_tests']['exit_code']==0,
        repo_killed_by_assertion=sum(r['repo_tests']['assertion_failures']>0 and r['repo_tests']['errors']==0
                                     for r in mutants_rows),
        repo_errors=sum(r['repo_tests']['errors'] for r in results),
        empty_assertion_messages=[r['mutant'] for r in results if '' in r['detail']['assertion_failures']],
        sources_unchanged_during_run=before==after)
    core_ok = summary['core_M0_clean'] and summary['core_killed_by_assertion']==len(mutants_rows)
    if not summary['sources_unchanged_during_run']:
        status = 'INVALID_SOURCES_CHANGED_DURING_RUN'
    elif core_ok and summary['repo_M0_clean'] and summary['repo_errors']==0:
        status = 'PASS'
    else:
        status = 'FAIL'
    document = dict(utc=utc,status=status,data='SYNTHETIC_ONLY',python=sys.version.split()[0],
        source_sha256=before,source_sha256_after=after,summary=summary,results=results)
    # The positional output stays a bare row list: tools/motion_time_association_engineering.py
    # (fresh_validator_mutations) parses it as such. The bound envelope is opt-in.
    Path(output).write_text(json.dumps(results,indent=2),encoding='utf-8')
    if evidence:
        Path(evidence).write_text(json.dumps(document,indent=2),encoding='utf-8')
    print(json.dumps(dict(utc=utc,status=status,summary=summary)),flush=True)
    return document


if __name__ == '__main__':
    # usage: engineering.py ROWS_JSON [--evidence EVIDENCE_JSON]
    args = sys.argv[1:]
    evidence = args[args.index('--evidence')+1] if '--evidence' in args else None
    raise SystemExit(0 if run(args[0],evidence)['status']=='PASS' else 1)
