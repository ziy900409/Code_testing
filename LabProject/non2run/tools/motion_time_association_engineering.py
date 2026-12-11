"""Root engineering aggregation for the exploratory association stage.

Fresh unit checks, evidence/source binding, historical-byte guard and a pure
synthetic CLI chain. Engineering PASS never promotes the method: it stays
PROVISIONAL with researcher judgement null.
"""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from reproduction_io import dump, load, sha, seal, new_archive, verify_archive
import motion_time_association_io as io

UNIT = io.UNIT
HERE = io.HERE
STATUS = 'PASS_MOTION_TIME_ASSOCIATION_ENGINEERING'
PENDING = 'READY_FOR_SYNTHETIC_INTEGRATION'
RUNNER = 'tools/motion_time_association_run.py'
# Each unit's existing independent checks and repository tests. Optional
# tests are bound by the source manifest once present; engineering and run
# end-to-end tests are excluded (recursion; the smoke below covers the chain).
FRESH = {
    'models': dict(tests=['test_motion_time_association_models.py'],
                   checks=[['verification/motion_time_association/validation/checks.py', 'motion_time_association_models']]),
    'sources': dict(tests=['test_motion_time_association_sources.py'],
                    checks=[['verification/motion_time_association/sources/checks.py']]),
    'validation': dict(tests=['test_motion_time_association_validation.py'], checks=[]),
    'io': dict(tests=['test_motion_time_association_io.py'], checks=[], optional=True),
    'report': dict(tests=['test_motion_time_association_report.py'], checks=[], optional=True),
}
ENTRY_BOUND = ('tools/motion_time_association_run.py', 'tools/motion_time_association_engineering.py',
               'tests/test_motion_time_association_run.py', 'tests/test_motion_time_association_engineering.py')


def environment():
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(UNIT/'tools'), str(HERE/'validation')])
    return env


def checked_run(command, cwd, env=None):
    """Run one check process; separate assertions, errors and exit code."""
    p = subprocess.run([sys.executable, '-B', *command], cwd=cwd, env=env or environment(),
                       capture_output=True, text=True)
    log = p.stdout+p.stderr
    found = re.search(r'Ran (\d+) tests?', log)
    if not found:
        # Independent checks scripts end with one JSON summary line.
        for line in reversed(p.stdout.splitlines()):
            if not line.startswith('{'):
                continue
            try:
                summary = json.loads(line)
            except ValueError:
                continue
            if isinstance(summary, dict) and isinstance(summary.get('assertion_failures'), list):
                failures, errors = summary['assertion_failures'], summary.get('errors', [])
                return dict(tests=len(summary.get('passed', []))+len(failures)+len(errors),
                            assertion_failures=len(failures), errors=len(errors), exit_code=p.returncode, log=log)
    # 'expected failures=' (documented known defects) is not an assertion failure.
    failures = re.search(r'(?<!expected )failures=(\d+)', log)
    errors = re.search(r'errors=(\d+)', log)
    return dict(tests=int(found.group(1)) if found else 0,
                assertion_failures=int(failures.group(1)) if failures else 0,
                errors=int(errors.group(1)) if errors else (0 if found else 1),
                exit_code=p.returncode, log=log)


def acceptable(result, mutant=False):
    """A crash, import error or empty run is never a pass and never a kill."""
    return (result['tests'] > 0 and result['errors'] == 0 and
            ((result['exit_code'] == 1 and result['assertion_failures'] > 0) if mutant else
             (result['exit_code'] == 0 and result['assertion_failures'] == 0)))


def fresh_units(unit=UNIT):
    results = {}
    for name, spec in FRESH.items():
        rows = {}
        for pattern in spec['tests']:
            if not (unit/'tests'/pattern).is_file():
                if spec.get('optional'):
                    rows[pattern] = dict(status='ABSENT_OPTIONAL')
                    continue
                raise ValueError('REQUIRED_UNIT_TEST_ABSENT:'+pattern)
            rows[pattern] = checked_run(['-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern], unit)
        for command in spec['checks']:
            rows[' '.join(command)] = checked_run(command, unit)
        ran = {k: v for k, v in rows.items() if 'exit_code' in v}
        if not all(acceptable(v) for v in ran.values()):
            raise ValueError('FRESH_UNIT_CHECK_NOT_PASS:'+name)
        results[name] = dict(status='PASS_FRESH' if ran else 'ABSENT_OPTIONAL', runs=rows)
    return results


def fresh_validator_mutations(unit=UNIT, here=HERE):
    """Re-run the validation unit's own scratch mutants against the current validator."""
    digest = sha(unit/'tools/motion_time_association_validate.py')
    with tempfile.TemporaryDirectory(prefix='association_validator_fresh_') as tmp:
        target = Path(tmp)/'validator_mutations.json'
        p = subprocess.run([sys.executable, '-B', str(here/'validation/engineering.py'), str(target)], cwd=unit,
                           env=environment(), capture_output=True, text=True)
        rows = load(target) if target.is_file() else []
    if p.returncode != 0:
        raise ValueError('FRESH_VALIDATOR_MUTATIONS_NOT_PASS')
    count = _rows_pass(rows, 'validation/fresh')
    if digest != sha(unit/'tools/motion_time_association_validate.py'):
        raise ValueError('UNIT_SOURCE_CHANGED:validation')
    return dict(status='PASS_FRESH_CURRENT_SOURCE', source_sha256=digest, mutants=count,
                killed=[r['mutant'] for r in rows[1:]])


def _mutant_ok(row, mutant):
    """Normalize the three prior evidence formats to one strict criterion."""
    if 'killed_by_assertion_without_error' in row:  # models
        runs = (row['repo_tests'], row['independent_checks'])
        if any(r['errors'] for r in runs):
            return False
        return row['killed_by_assertion_without_error'] if mutant else all(
            r['exit_code'] == 0 and r['assertion_failures'] == 0 for r in runs)
    if 'assertion_killed' in row:  # sources
        if row.get('errors', 1) != 0 or row.get('tests', 0) < 1:
            return False
        return (row['assertion_killed'] and row['exit_code'] == 1) if mutant else (
            row['exit_code'] == 0 and row.get('assertion_failures', 1) == 0)
    if row.get('errors', 1) != 0:  # validation
        return False
    return (row['killed_by_assertion'] and row['exit_code'] == 1 and row['assertion_failures'] > 0) if mutant else (
        row['exit_code'] == 0 and row['assertion_failures'] == 0)


def _rows_pass(rows, label):
    if not rows or (rows[0].get('name') or rows[0].get('mutant')) != 'M0':
        raise ValueError('UNIT_M0_ABSENT:'+label)
    for i, row in enumerate(rows):
        if not _mutant_ok(row, i > 0):
            raise ValueError('UNIT_EVIDENCE_NOT_PASS:'+label+':'+str(row.get('name') or row.get('mutant')))
    return len(rows)-1


def _record(path, unit):
    return dict(path=path.relative_to(unit).as_posix(), sha256=sha(path))


def _numbered(paths, pattern):
    """Newest first by the integer round number in the file or folder name."""
    return sorted(paths, key=lambda p: int(re.search(pattern, p.as_posix()).group(1)), reverse=True)


def sources_evidence(here=HERE, unit=UNIT):
    """Latest sources round that is PASS and hashed against the current file(s)."""
    current = sha(unit/'tools/motion_time_association_sources.py')
    test = sha(unit/'tests/test_motion_time_association_sources.py')
    rounds = _numbered(here.glob('sources/evidence_*/RESULTS.json'), r'evidence_(\d+)/RESULTS')
    for p in rounds:
        r = load(p)
        if (r.get('status') != 'PASS' or r.get('source_sha256') != current
                or r.get('test_sha256', test) != test):
            continue
        return dict(status='PASS_CURRENT_SOURCE_SHA', binding='RESULTS.source_sha256'+('+test_sha256' if 'test_sha256' in r else ''),
            mutants=_rows_pass(r['records'], 'sources'), evidence=[_record(p, unit)],
            historical=[_record(q, unit) for q in rounds if q != p])
    raise ValueError('UNIT_SOURCE_CHANGED:sources')


def validation_evidence(here=HERE, unit=UNIT):
    """Latest SHA-bound validator round gates; rounds without SHAs are history only."""
    bound, history = None, []
    for p in _numbered(here.glob('validation/validator_mutation_round_*.json'), r'round_(\d+)\.json'):
        value = load(p)
        if bound is None and isinstance(value, dict) and value.get('source_sha256'):
            bound = (p, value)
        else:
            history.append(p)
    if bound is None:
        raise ValueError('UNIT_EVIDENCE_ABSENT:validation')
    p, r = bound
    if r.get('status') != 'PASS':
        raise ValueError('UNIT_EVIDENCE_NOT_PASS:validation')
    for name, digest in r['source_sha256'].items():
        if sha(unit/name) != digest:
            raise ValueError('UNIT_SOURCE_CHANGED:validation:'+name)
    rows = r['results']
    count = _rows_pass(rows, 'validation')
    if any(row['repo_tests']['errors'] for row in rows) or rows[0]['repo_tests']['exit_code'] != 0:
        raise ValueError('UNIT_EVIDENCE_NOT_PASS:validation:repo_tests')
    history += [here/'validation'/n for n in ('spec_mutation_results.json', 'cohort_spec_mutation_results.json')]
    return dict(status='PASS_CURRENT_SOURCE_SHA', binding='round.source_sha256', mutants=count,
        bound_files=len(r['source_sha256']), evidence=[_record(p, unit)],
        historical_not_gating=[_record(q, unit) for q in history if q.is_file()])


def unit_evidence(here=HERE, unit=UNIT):
    """Bind prior evidence to current source where the evidence records a SHA."""
    result = {}
    v = load(here/'models/verification_results.json')
    if v.get('status') != 'PASS':
        raise ValueError('UNIT_EVIDENCE_NOT_PASS:models')
    for name, digest in v['hashes'].items():
        if sha(unit/name) != digest:
            raise ValueError('UNIT_SOURCE_CHANGED:models:'+name)
    rows = load(here/'models/mutation_results.json')
    count = _rows_pass(rows, 'models')
    if count != v.get('controlled_mutants'):
        raise ValueError('UNIT_EVIDENCE_COUNT_CONFLICT:models')
    result['models'] = dict(status='PASS_CURRENT_SOURCE_SHA', binding='verification_results.hashes',
        mutants=count, evidence=[_record(here/'models/verification_results.json', unit), _record(here/'models/mutation_results.json', unit)])
    result['sources'] = sources_evidence(here, unit)
    result['validation'] = validation_evidence(here, unit)
    return result


def entry_evidence(here=HERE, unit=UNIT):
    """This unit's own scratch mutation evidence; absent is pending, stale is fatal."""
    # Earlier rounds stay as history; only the latest round binds current code.
    rounds = sorted(here.glob('entry/evidence_*/RESULTS.json'), key=lambda x: int(x.parent.name.split('_')[1]))
    if not rounds:
        return dict(status='PENDING_ENTRY_MUTATION_EVIDENCE'), False
    p = rounds[-1]
    r = load(p)
    for name in ENTRY_BOUND:
        if r['source_sha256'].get(name) != sha(unit/name):
            raise ValueError('UNIT_SOURCE_CHANGED:entry:'+name)
    if r.get('status') != 'PASS':
        raise ValueError('UNIT_EVIDENCE_NOT_PASS:entry')
    rows = r['rows']
    if not rows or rows[0]['mutant'] != 'M0' or not acceptable(rows[0]['tests']):
        raise ValueError('UNIT_M0_ABSENT:entry')
    if not all(acceptable(row['tests'], True) for row in rows[1:]):
        raise ValueError('UNIT_EVIDENCE_NOT_PASS:entry')
    return dict(status='PASS_CURRENT_SOURCE_SHA', mutants=len(rows)-1, **_record(p, unit)), True


def baseline_guard(here=HERE, unit=UNIT):
    b = load(here/'BASELINE.json')
    excluded = io.BASELINE_UNGUARDED_NAVIGATION  # D016: explicit list, reported below
    missing = [name for name in excluded if name not in b['files']]
    if missing:
        raise ValueError('BASELINE_EXCLUSION_NOT_IN_BASELINE:'+','.join(missing))
    conflicts = [name for name, digest in b['files'].items()
                 if name not in excluded and sha(unit.parents[1]/name) != digest]
    if conflicts:
        raise ValueError('HISTORICAL_BASELINE_CHANGED:'+','.join(conflicts))
    navigation = []
    for name in excluded:
        p = unit.parents[1]/name
        current = sha(p) if p.is_file() else None
        navigation.append(dict(path=name, present=current is not None, unchanged_from_base=current == b['files'][name],
                               base_sha256=b['files'][name], current_sha256=current))
    return dict(status='PASS_HISTORICAL_BYTES_UNCHANGED', head=b['head'], files=len(b['files']),
                guarded_files=len(b['files'])-len(excluded), exclusion_decision='D016',
                unguarded_navigation=navigation, manifest_sha256=sha(here/'BASELINE.json'))


def _fixture():
    spec = importlib.util.spec_from_file_location('association_entry_inputs', HERE/'entry/inputs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cli(arguments, cwd=UNIT):
    p = subprocess.run([sys.executable, '-B', str(UNIT/RUNNER), *map(str, arguments)], cwd=cwd,
                       env=environment(), capture_output=True, text=True)
    return dict(exit_code=p.returncode, stdout_tail=p.stdout[-2000:], stderr_tail=p.stderr[-2000:])


def synthetic_chain(base, gridshot=False, missing_score=False, people=6):
    """Real CLI preflight -> wrong-seal analyze -> analyze -> validate on a sealed synthetic DAG."""
    base = Path(base).resolve()
    root = base/'root'
    root.mkdir()
    fixture = _fixture().build(root, load(io.CONFIG), people=people, gridshot=gridshot, missing_score=missing_score)
    config = base/'synthetic_config.json'
    dump(config, fixture['config'])
    gate = new_archive(base, base/'engineering_fixture')
    # Synthetic stand-in for the formal engineering archive; never leaves temp.
    dump(gate/'run.json', dict(status=STATUS, sources=io.source_manifest(), synthetic_fixture_for_smoke_only=True))
    seal(gate)
    common = ['--data-root', root, '--config', config]
    stages = root/'6.Reproducibility'
    steps = []

    def step(name, arguments, archive, expected_exit, expected_status=None, failure_text=None):
        row = dict(step=name, expected_exit=expected_exit, **cli([*arguments, *common, '--output', archive]))
        row['passed'] = row['exit_code'] == expected_exit
        if expected_status is not None:
            try:
                verify_archive(archive)
                run = load(archive/'run.json')
                row.update(status=run['status'], seal_sha256=sha(archive/'FINAL_HASHES.json'),
                           run_ps1=(archive/'RUN.ps1').is_file() and 'code' in (archive/'RUN.ps1').read_text(encoding='utf-8'))
                row['passed'] &= run['status'] == expected_status and row['run_ps1']
            except Exception as exc:
                row.update(passed=False, archive_error=type(exc).__name__+': '+str(exc))
        if failure_text is not None:
            failure = archive/'failure.txt'
            text = failure.read_text(encoding='utf-8') if failure.is_file() else ''
            row['failure_tail'] = text[-600:]
            row['passed'] &= failure_text in text and (archive/'INCOMPLETE').is_file()
        elif (archive/'failure.txt').is_file():
            row['failure_tail'] = (archive/'failure.txt').read_text(encoding='utf-8')[-600:]
        steps.append(row)
        return row

    pre = step('preflight', ['preflight', '--engineering', gate], stages/'preflight', 0, 'PASS_MOTION_TIME_ASSOCIATION_PREFLIGHT')
    if pre['passed']:
        step('analyze_wrong_seal', ['analyze', '--preflight', '6.Reproducibility/preflight', '--preflight-seal', '0'*64],
             stages/'analysis_wrong_seal', 2, failure_text='SEAL_HASH_MISMATCH')
        ana = step('analyze', ['analyze', '--preflight', '6.Reproducibility/preflight', '--preflight-seal', pre['seal_sha256']],
                   stages/'analysis', 0, 'MOTION_TIME_ASSOCIATION_ANALYSIS_COMPLETE')
        if ana['passed']:
            run = load(stages/'analysis/run.json')
            ana['counts'] = run['counts']
            ana['passed'] &= (run['counts']['models'] == 6480 and run['counts']['estimated_baseline'] > 0
                              and run['method_status'] == 'PROVISIONAL' and run['researcher_status_judge'] is None
                              and run['independent_measurement_validated'] is False)
        if ana['passed']:
            val = step('validate', ['validate', '--report', '6.Reproducibility/analysis', '--report-seal', ana['seal_sha256']],
                       stages/'validation', 0, 'PASS_MOTION_TIME_ASSOCIATION_POSTSEAL')
            if val.get('status'):
                v = load(stages/'validation/run.json')
                val.update(checks=v['checks'], failures=v['failures'], errors=v['errors'])
                val['passed'] &= v['failures'] == 0 and v['checks'] > 6480
    names = ['preflight', 'analyze_wrong_seal', 'analyze', 'validate']
    passed = [s['step'] for s in steps] == names and all(s['passed'] for s in steps)
    return dict(status='PASS_SYNTHETIC_CHAIN' if passed else 'FAIL_SYNTHETIC_CHAIN', steps=steps,
                fixture=dict(people=people, gridshot=gridshot, missing_score=missing_score,
                             recordings=len(fixture['recordings'])))


SCENARIOS = {
    'single_task_estimable': dict(gridshot=False, missing_score=False),
    # Realistic multi-task shape: a task without hittcount and one blank Score.
    'mixed_endpoint_missingness': dict(gridshot=True, missing_score=True),
}


def smoke():
    results = {}
    for name, options in SCENARIOS.items():
        with tempfile.TemporaryDirectory(prefix='association_smoke_') as tmp:
            results[name] = synthetic_chain(tmp, **options)
        print('SMOKE', name, results[name]['status'], flush=True)
    return dict(status='PASS_SYNTHETIC_SMOKE' if all(r['status'] == 'PASS_SYNTHETIC_CHAIN' for r in results.values())
                else 'FAIL_SYNTHETIC_SMOKE', scenarios=results)


def engineering(output):
    output = Path(output).absolute()
    out = new_archive(output.parent, output)
    try:
        before = io.source_manifest()
        io.check_sources(before)
        guard = baseline_guard()
        units = fresh_units()
        units['validation']['fresh_mutations'] = fresh_validator_mutations()
        dump(out/'units.json', units)
        evidence = unit_evidence()
        entry, entry_ready = entry_evidence()
        evidence['entry'] = entry
        dump(out/'evidence.json', evidence)
        chain = smoke()
        dump(out/'smoke.json', chain)
        after = io.source_manifest()
        if before != after:
            raise ValueError('ENGINEERING_SOURCES_CHANGED_DURING_RUN')
        blockers = []
        if not entry_ready:
            blockers.append(entry['status'])
        for name, row in chain['scenarios'].items():
            if row['status'] != 'PASS_SYNTHETIC_CHAIN':
                failed = next((s for s in row['steps'] if not s['passed']), {})
                blockers.append('SMOKE_'+name.upper()+':'+str(failed.get('step'))+':'+
                                (failed.get('failure_tail', '').strip().splitlines() or ['NO_FAILURE_TEXT'])[-1])
        run = dict(status=PENDING if blockers else STATUS, blockers=blockers, sources=after,
            units={n: dict(status=u['status']) for n, u in units.items()},
            evidence={n: e['status'] for n, e in evidence.items()}, smoke=chain['status'], baseline_guard=guard,
            method_status='PROVISIONAL', researcher_status_judge=None, retention_final_judgement=None,
            independent_measurement_validated=False, independent_reference_status='NOT_ESTABLISHED',
            score_gate='USER_AUTHORIZED_EXPLORATORY_ONLY')
        version = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=UNIT, capture_output=True, text=True)
        dump(out/'version.json', dict(commit=version.stdout.strip() if version.returncode == 0 else 'NO_GIT',
             python=sys.version, executable=sys.executable))
        def q(value): return "'"+str(value).replace("'", "''")+"'"
        (out/'RUN.ps1').write_text('# Current repository code; new output directory only.\n& '+q(sys.executable)+' -B '+
            q(UNIT/RUNNER)+' engineering --output '+q(out.parent/(out.name+'_REPLAY_NEW_NAME'))+'\n',
            encoding='utf-8', newline='\n')
        dump(out/'run.json', io.jsonable(run))
        digest = seal(out)
        print(json.dumps(dict(status=run['status'], blockers=blockers, output=str(out), seal_sha256=digest)), flush=True)
        return 0 if run['status'] == STATUS else 1
    except Exception as exc:
        dump(out/'error.json', dict(type=type(exc).__name__, reason=str(exc)))
        print('ENGINEERING_INCOMPLETE: '+str(exc), file=sys.stderr)
        return 1
