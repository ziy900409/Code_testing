"""One-time new evidence only; isolated M0/mutants, no old generators."""
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_io import dump, sha

MUTANTS = [
 ('source_hash_ignored', 'reproduction_driver.py', "if item.get('sha256') != observed[item['path']]['sha256']:", 'if False:'),
 ('duplicate_job_ignored', 'reproduction_driver.py', "if job['job_id'] in job_ids:", 'if False:'),
 ('failure_promoted', 'reproduction_driver.py', "status='CALCULATION_FAILED', executed=True", "status='SUCCESS_SYNTHETIC', executed=True"),
 ('archive_members_ignored', 'reproduction_io.py', "if actual != set(records) | {'FINAL_HASHES.json'}:", 'if False:'),
 ('cross_owner_allowed', 'reproduction_synthetic.py', "if denominator['owner'] != owner or not denominator['source_id']:", "if not denominator['source_id']:"),
 ('filter_parameter_not_forwarded', 'reproduction_synthetic.py', "butter_sos(fs, f['order'], f['cutoff'], f['btype'])", "butter_sos(fs, f['order'], f['cutoff'] * .8, f['btype'])"),
 ('trigger_offset_omitted', 'reproduction_synthetic.py', "config['trigger_index'], analog)", '0, analog)'),
 ('positional_denominator', 'reproduction_synthetic.py', "dindex = denominator['channels'].index(channel['name'])", 'dindex = 0'),
 ('hierarchy_leaf_weighted', 'reproduction_records.py', "mean = group_means([[r['value']] for r in members], ['group'] * len(members))['values'][0, 0]", "mean = sum(r['value'] * len(r['leaves']) for r in members) / sum(len(r['leaves']) for r in members)"),
 ('unsafe_group_keys', 'reproduction_records.py', 'not set(STRATA) <= set(fields)', 'False'),
 ('pair_duplicate_ignored', 'reproduction_records.py', 'if nk in used_new or ok in used_old:', 'if False:'),
 ('method_difference_ignored', 'reproduction_records.py', 'if differences:', 'if False:'),
 ('tolerance_relaxed', 'reproduction_records.py', "limit = tol['atol'] + tol['rtol'] * abs(o['value'])", "limit = 10 * (tol['atol'] + tol['rtol'] * abs(o['value']))"),
]


def child(column):
    sys.path.insert(0, str(UNIT / 'tests'))
    measurements = {}
    class Result(unittest.TextTestResult):
        def stopTest(self, test):
            measurements[test.id()] = getattr(test, 'measurement', {})
            super().stopTest(test)
    if column == 'repo':
        suite = unittest.defaultTestLoader.discover(str(UNIT / 'tests'), pattern='test_reproduction.py')
    elif column == 'full':
        suite = unittest.defaultTestLoader.discover(str(UNIT / 'tests'))
    else:
        sys.path.insert(0, str(HERE))
        from checks import KnownAnswers
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(KnownAnswers)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, resultclass=Result).run(suite)
    record = dict(run=result.testsRun, assertions=[t.id() for t, _ in result.failures],
        errors=[t.id() for t, _ in result.errors], skipped=len(result.skipped), measurements=measurements)
    if not result.wasSuccessful(): record['details'] = stream.getvalue().replace(str(UNIT), '<unit>')
    print(json.dumps(record))
    return 0 if result.wasSuccessful() else 1


def run(unit, column):
    p = subprocess.run([sys.executable, '-B', str(unit / 'verification/integration/evidence.py'), '--child', column],
                        cwd=unit, capture_output=True, encoding='utf-8')
    try:
        r = json.loads(p.stdout)
    except ValueError:
        r = dict(run=0, assertions=[], errors=['runner_crash'], stderr=p.stderr)
    r['exit_code'] = p.returncode
    return r


def copy_unit(target):
    target.mkdir(parents=True)
    shutil.copytree(UNIT / 'tools', target / 'tools', ignore=shutil.ignore_patterns('__pycache__'))
    (target / 'tests').mkdir()
    shutil.copy2(UNIT / 'tests/test_reproduction.py', target / 'tests/test_reproduction.py')
    folder = target / 'verification/integration'
    folder.mkdir(parents=True)
    for name in ('evidence.py', 'checks.py'):
        shutil.copy2(HERE / name, folder / name)


def main():
    if (HERE / 'CHECKS.json').exists():
        raise ValueError('New evidence already exists; use a new incremental phase.')
    sources = {p.relative_to(UNIT).as_posix(): sha(p) for p in
        [*(UNIT / 'tools').glob('reproduction_*.py'), UNIT / 'tests/test_reproduction.py',
         HERE / 'checks.py', HERE / 'SPEC.md', UNIT / 'verification/aggregation/SPEC.md',
         UNIT / 'verification/comparison/SPEC.md']}
    baseline, mutants = {}, []
    with tempfile.TemporaryDirectory(prefix='asymmetry_integration_') as t:
        work = Path(t) / 'LabProject/non2run'
        copy_unit(work)
        for column in ('repo', 'checks'):
            baseline[column] = run(work, column)
        dump(HERE / 'M0.json', baseline)
        if any(r['exit_code'] for r in baseline.values()):
            print('FAIL_M0_RETAINED')
            return 1
        for name, file, old, new in MUTANTS:
            path = work / 'tools' / file
            original = path.read_bytes()
            content = original.decode('utf-8')
            assert content.count(old) == 1, name
            path.write_text(content.replace(old, new), encoding='utf-8', newline='\n')
            record = dict(name=name, file=file)
            for column in ('repo', 'checks'):
                r = run(work, column)
                r['new_assertions'] = sorted(set(r['assertions']) - set(baseline[column]['assertions']))
                r['new_errors'] = sorted(set(r['errors']) - set(baseline[column]['errors']))
                record[column] = r
            record['killed_by_assertion'] = bool(record['repo']['new_assertions'] or record['checks']['new_assertions'])
            mutants.append(record)
            path.write_bytes(original)
            print('MUTATION_COMPLETE', name, flush=True)
    result = dict(baseline=baseline, mutants=mutants, sources=sources, m0_reds_subtracted=True,
        all_discriminated=all(r['killed_by_assertion'] and not r['repo']['new_errors'] and not r['checks']['new_errors'] for r in mutants),
        sources_unchanged=all(sha(UNIT / p) == h for p, h in sources.items()),
        scope='Repo column is every repo test importing new modules: test_reproduction.py. Full repo regression separately recorded.',
        implementation_only=True, method_approval='NONE')
    dump(HERE / 'CHECKS.json', result)
    dump(HERE / 'REGRESSION.json', run(UNIT, 'full'))
    print('PASS_NEW_EVIDENCE' if result['all_discriminated'] else 'FAIL_NEW_EVIDENCE')
    return 0 if result['all_discriminated'] else 1


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--child':
        raise SystemExit(child(sys.argv[2]))
    raise SystemExit(main())
