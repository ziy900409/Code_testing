"""M0 then source-loading/alignment mutants in full disposable synthetic copies."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from official_reexport import file_hash


def sources():
    paths = [p for folder in ['tools', 'tests'] for p in (UNIT / folder).glob('*.py')]
    paths += [p for p in HERE.iterdir() if p.suffix == '.py' or p.name == 'SPEC.md']
    return {str(p.relative_to(UNIT)): file_hash(p) for p in sorted(paths)}


def main():
    before = sources()
    mutants = [
        ('ignore_hash', 'if actual != expected_sha256:', 'if False:'),
        ('first_sheet', 'table = book[sheet]', 'table = book.worksheets[0]'),
        ('cache_promoted', 'read_only=False, data_only=False', 'read_only=False, data_only=True'),
        ('positional_alignment', "result['alignment'] = align_reference(loaded['reference'], renamed)",
         "result['alignment'] = align_reference(loaded['reference'], renamed)\n        if result['alignment']['passed']: result['alignment']['denominators'] = list(loaded['reference']['denominators'].values())[:len(renamed)]"),
        ('implicit_identity', 'name = matches[0] if len(matches) == 1 else None\n        if not matches:',
         "name = matches[0] if len(matches) == 1 else (raw if raw in loaded['headers'] else None)\n        if not matches and name is None:"),
        ('collapse_duplicate_rules', 'pairs = list(naming_pairs)', 'pairs = list(dict(naming_pairs).items())'),
        ('collision_ignored', 'if len(set(names)) != len(names):', 'if False:'),
        ('conditional_is_proven', "if evidence.get('processing', {}).get('selected_source_proven') is not True:", 'if False:'),
        ('skip_audit', "result['denominator_candidate'] = result['reference']['passed']",
         "result['reference']['passed'] = True\n        result['denominator_candidate'] = result['reference']['passed']"),
        ('auto_formal_approval', "result['reasons'] = list(dict.fromkeys(reasons))",
         "result['formal_usable'] = result['alignment']['passed']\n    result['reasons'] = list(dict.fromkeys(reasons))"),
    ]
    driver = '''import unittest,json,runpy,sys
if sys.argv[1]=='repo': suite=unittest.defaultTestLoader.discover('tests')
else: suite=unittest.defaultTestLoader.loadTestsFromTestCase(runpy.run_path('verification/mvc_reference_loading/checks.py')['KnownAnswers'])
with open('test_output.txt','w',encoding='utf-8') as stream: r=unittest.TextTestRunner(stream=stream).run(suite)
print(json.dumps(dict(run=r.testsRun,failures=[t.id() for t,_ in r.failures],errors=[t.id() for t,_ in r.errors],skipped=len(r.skipped))))
sys.exit(0 if r.wasSuccessful() else 1)
'''
    results = []
    for name, old, new in [('M0', None, None), *mutants]:
        with tempfile.TemporaryDirectory(prefix='mvc_loading_mutation_') as directory:
            work = Path(directory)
            for folder in ['tools', 'tests', 'verification']:
                shutil.copytree(UNIT / folder, work / folder, ignore=shutil.ignore_patterns('__pycache__'))
            for filename in ['candidate.py', 'repro_audit.py']:
                target = work / 'tools' / filename
                source = target.read_text(encoding='utf-8')
                target.write_text(source.replace('REPO = Path(__file__).resolve().parents[3]',
                                  'REPO = Path(' + repr(str(REPO)) + ')'), encoding='utf-8')
            target = work / 'tools/mvc_reference_loading.py'
            if old:
                source = target.read_text(encoding='utf-8')
                assert source.count(old) == 1, name
                target.write_text(source.replace(old, new), encoding='utf-8')
            result = dict(name=name)
            for column in ['repo', 'known_answers']:
                process = subprocess.run([sys.executable, '-B', '-c', driver, column], cwd=work,
                                         capture_output=True, text=True, encoding='utf-8')
                result[column] = (json.loads(process.stdout) if process.stdout.strip() else
                    dict(run=0, failures=[], errors=['runner_crash'], skipped=0))
                result[column]['exit_code'] = process.returncode
                if process.returncode:
                    result[column]['output'] = ((work / 'test_output.txt').read_text(encoding='utf-8')
                        if (work / 'test_output.txt').exists() else process.stderr)
            results.append(result)
            print(name, 'assertions', *(len(result[c]['failures']) for c in ['repo', 'known_answers']),
                  'errors', *(len(result[c]['errors']) for c in ['repo', 'known_answers']), flush=True)
            if name == 'M0' and any(result[c]['exit_code'] for c in ['repo', 'known_answers']):
                break
    baseline = results[0]
    for result in results[1:]:
        for column in ['repo', 'known_answers']:
            result[column]['new_failures'] = sorted(set(result[column]['failures']) - set(baseline[column]['failures']))
            result[column]['new_errors'] = sorted(set(result[column]['errors']) - set(baseline[column]['errors']))
    passed = (len(results) == 11 and before == sources()
              and all(baseline[c]['exit_code'] == 0 for c in ['repo', 'known_answers'])
              and all(all(r[c]['new_failures'] and not r[c]['new_errors'] and r[c]['exit_code'] != 0
                          for c in ['repo', 'known_answers']) for r in results[1:]))
    record = dict(baseline=baseline, mutants=results[1:], all_discriminated=passed,
                  sources_stable=before == sources(), sources=before, m0_reds_subtracted=True,
                  scope='New formal mvc_reference_loading module only; full repo suite and independent literal known answers.')
    (HERE / 'CHECKS.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8', newline='\n')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
