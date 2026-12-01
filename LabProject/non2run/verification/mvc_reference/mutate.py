"""M0 and six pre-specified mutants of the formal module in disposable copies."""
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
    initial = sources()
    mutants = [
        ('last_row', 'summary_index=summaries[0]', 'summary_index=len(rows)-1'),
        ('shared_denominator', "denominators=[reference['denominators'][channel] for channel in requested]",
         "denominators=[max(reference['denominators'].values()) for channel in requested]"),
        ('positional_mapping', "denominators=[reference['denominators'][channel] for channel in requested]",
         "denominators=list(reference['denominators'].values())[:len(requested)]"),
        ('ignore_mismatch', "errors.append(dict(channel=channel,reason='summary_mismatch'))", 'pass'),
        ('zero_accepted', 'if denominator<=0:', 'if denominator<0:'),
        ('missing_skipped', 'values=[row[column] for _,row in source]\n        bad=[i for i,row in source if not finite_number(row[column])]',
         'values=[row[column] for _,row in source if finite_number(row[column])]\n        bad=[]'),
    ]
    driver = '''import unittest,json,runpy,sys
if sys.argv[1]=='repo': suite=unittest.defaultTestLoader.discover('tests')
else: suite=unittest.defaultTestLoader.loadTestsFromTestCase(runpy.run_path('verification/mvc_reference/checks.py')['KnownAnswers'])
with open('test_output.txt','w',encoding='utf-8') as stream: r=unittest.TextTestRunner(stream=stream).run(suite)
print(json.dumps(dict(run=r.testsRun,failures=[t.id() for t,_ in r.failures],errors=[t.id() for t,_ in r.errors],skipped=len(r.skipped))))
sys.exit(0 if r.wasSuccessful() else 1)
'''
    results = []
    for name, old, new in [('M0', None, None), *mutants]:
        with tempfile.TemporaryDirectory(prefix='mvc_formal_synthetic_') as temporary:
            work = Path(temporary)
            for folder in ['tools', 'tests', 'verification']:
                shutil.copytree(UNIT / folder, work / folder, ignore=shutil.ignore_patterns('__pycache__'))
            # Only read pinned blobs from the actual repository; never execute its driver.
            for filename in ['candidate.py', 'repro_audit.py']:
                path = work / 'tools' / filename
                source = path.read_text(encoding='utf-8')
                assert source.count('REPO = Path(__file__).resolve().parents[3]') == 1
                path.write_text(source.replace('REPO = Path(__file__).resolve().parents[3]',
                                               'REPO = Path(' + repr(str(REPO)) + ')'), encoding='utf-8')
            target = work / 'tools/mvc_reference.py'
            if old:
                source = target.read_text(encoding='utf-8')
                assert source.count(old) == 1, name
                target.write_text(source.replace(old, new), encoding='utf-8')
            result = dict(name=name)
            for column in ['repo', 'known_answers']:
                process = subprocess.run([sys.executable, '-B', '-c', driver, column], cwd=work,
                                         capture_output=True, text=True, encoding='utf-8')
                if process.stdout.strip():
                    result[column] = json.loads(process.stdout)
                else:
                    result[column] = dict(run=0, failures=[], errors=['runner_crash'], skipped=0)
                result[column]['exit_code'] = process.returncode
                if process.returncode != 0:
                    result[column]['output'] = (work / 'test_output.txt').read_text(encoding='utf-8') if (work / 'test_output.txt').exists() else process.stderr
            results.append(result)
            print(name, 'assertions', *(len(result[c]['failures']) for c in ['repo', 'known_answers']),
                  'errors', *(len(result[c]['errors']) for c in ['repo', 'known_answers']), flush=True)
            if name == 'M0' and any(result[c]['exit_code'] != 0 for c in ['repo', 'known_answers']): break
    baseline = results[0]
    for result in results[1:]:
        for column in ['repo', 'known_answers']:
            result[column]['new_failures'] = sorted(set(result[column]['failures']) - set(baseline[column]['failures']))
            result[column]['new_errors'] = sorted(set(result[column]['errors']) - set(baseline[column]['errors']))
    stable = initial == sources()
    passed = stable and len(results) == 7 and all(baseline[c]['exit_code'] == 0 for c in ['repo', 'known_answers']) and all(
        all(r[c]['new_failures'] and not r[c]['new_errors'] and r[c]['exit_code'] != 0 for c in ['repo', 'known_answers']) for r in results[1:])
    report = dict(baseline=baseline, mutants=results[1:], all_discriminated=passed,
                  sources_stable=stable, sources=initial, m0_reds_subtracted=True,
                  scope='Formal mvc_reference module; full repo suite and original independent checks, synthetic only.')
    (HERE / 'CHECKS.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return 0 if passed else 1


if __name__ == '__main__': raise SystemExit(main())
