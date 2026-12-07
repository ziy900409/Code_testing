"""M0 and synthetic mutations in fresh copies; never overwrite existing evidence."""
import argparse
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
UNITS = ('performance_motion', 'heading_duration', 'performance_contrasts', 'performance_repeatability')
MUTANTS = {
    'yaw_sign': ('heading_duration', 'xy = to_heading_frame(relative[:, :2], theta)', 'xy = to_heading_frame(relative[:, :2], -theta)'),
    'short_150_window': ('heading_duration', 'start/fs + seconds)', 'start/fs + 20)'),
    'length_not_squared': ('heading_duration', '* length_to_mm', '* np.sqrt(length_to_mm)'),
    'reverse_contrast': ('performance_motion', 'pairs.value_B - pairs.value_C', 'pairs.value_C - pairs.value_B'),
    'condition_sum': ('performance_motion', "value=(metric, 'mean')", "value=(metric, 'sum')"),
    'wrong_repeat_ddof': ('performance_repeatability', 'np.std(values, ddof=1)', 'np.std(values, ddof=0)'),
    'single_trial_zero': ('performance_repeatability', "if n >= 2 and task != 'GridShot' else None", "if n >= 2 and task != 'GridShot' else 0."),
    'omit_centering': ('angle_emg_score', "f[c+'_W'] = f[c] - f[c+'_mean']", "f[c+'_W'] = f[c]"),
    'omit_CR1_correction': ('performance_motion', 'correction = len(levels)/(len(levels)-1) * (n-1)/(n-k)', 'correction = 1.'),
    'omit_cluster_sums': ('performance_motion', 'scores = np.stack([np.bincount(group_index, weights=column) for column in (X*residual[:, None]).T], axis=1)', 'scores = X * residual[:, None]'),
    'inconsistent_lstsq_residuals': ('performance_motion', 'beta = inverse @ y', 'beta = np.linalg.lstsq(X, y, rcond=None)[0]')}


def imported_tests():
    modules = {'heading_duration', 'performance_motion', 'performance_repeatability', 'angle_emg_score'}
    selected = []
    for path in (UNIT/'tests').glob('test_*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        names = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        names.update(alias.name.split('.')[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
        if names & modules or path.name.startswith('test_performance'): selected.append(path.name)
    return sorted(selected)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='+', choices=list(MUTANTS))
    args = parser.parse_args(argv)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    worker = '''import io,json,sys,unittest
suite=unittest.TestSuite()
for name in sys.argv[1:]: suite.addTests(unittest.defaultTestLoader.discover('tests',pattern=name))
buffer=io.StringIO()
result=unittest.TextTestRunner(stream=buffer,verbosity=1).run(suite)
print(json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),output=buffer.getvalue())))
sys.exit(0 if result.wasSuccessful() else 1)
'''
    tests = imported_tests()
    # Freeze once: edits in the working tree cannot change later mutants' baselines.
    frozen_temp = tempfile.TemporaryDirectory(prefix='performance-frozen-')
    frozen = Path(frozen_temp.name)/'unit'; frozen.mkdir()
    for directory in ('tools', 'tests'):
        shutil.copytree(UNIT/directory, frozen/directory, ignore=shutil.ignore_patterns('__pycache__'))
    for unit in UNITS:
        shutil.copytree(UNIT/'verification'/unit, frozen/'verification'/unit,
                        ignore=shutil.ignore_patterns('evidence_*', 'EVIDENCE*', 'trace*.json', 'TRACE*'))
    rows = []
    selected_mutants = {name:MUTANTS[name] for name in args.only} if args.only else MUTANTS
    for label, change in [('M0', None), *selected_mutants.items()]:
        with tempfile.TemporaryDirectory(prefix='performance-synthetic-') as name:
            copy = Path(name)/'unit'; copy.mkdir()
            for directory in ('tools', 'tests'):
                shutil.copytree(frozen/directory, copy/directory)
            for unit in UNITS:
                shutil.copytree(frozen/'verification'/unit, copy/'verification'/unit)
            if change:
                module, before, after = change
                target = copy/'tools'/(module+'.py')
                text = target.read_text(encoding='utf-8')
                assert text.count(before) == 1, (label, 'MUTATION_ANCHOR_NOT_UNIQUE')
                target.write_text(text.replace(before, after, 1), encoding='utf-8')
            run = subprocess.run([sys.executable, '-B', '-c', worker, *tests], cwd=copy, capture_output=True, text=True)
            try: repo = json.loads(run.stdout)
            except json.JSONDecodeError: repo = dict(errors=1, failures=0, output=run.stdout+run.stderr)
            repo['exit_code'] = run.returncode
            independent = []
            for unit in UNITS:
                result = subprocess.run([sys.executable, '-B', str(copy/'verification'/unit/'checks.py')],
                                        cwd=copy, capture_output=True, text=True)
                independent.append(dict(unit=unit, exit_code=result.returncode, output=result.stdout,
                    stderr=result.stderr, failures=sum(line.startswith('FAIL ') for line in result.stdout.splitlines()),
                    errors=int(result.returncode != 0 and not any(line.startswith('FAIL ') for line in result.stdout.splitlines()))))
            row = dict(case=label, repo=repo, checks=independent)
            if label == 'M0':
                baseline_failures = repo['failures']; baseline_errors = repo['errors']
            row.update(new_repo_failures=repo['failures']-baseline_failures,
                       new_repo_errors=repo['errors']-baseline_errors,
                       independent_failures=sum(c['failures'] for c in independent),
                       independent_errors=sum(c['errors'] for c in independent))
            row['killed_by_assertion'] = change is not None and row['new_repo_failures'] > 0 and row['independent_failures'] > 0
            rows.append(row)
            print('SYNTHETIC_EVIDENCE_CASE '+label, flush=True)
    record = dict(tests=tests, cases=rows, m0_reds_subtracted=True,
        source_hashes={p.relative_to(frozen).as_posix():__import__('hashlib').sha256(p.read_bytes()).hexdigest()
            for p in (frozen/'tools').glob('*.py')},
        repo_errors_are_reported_not_counted_as_kills=True,
        passed=rows[0]['repo']['exit_code'] == 0 and rows[0]['independent_failures'] == 0 and rows[0]['independent_errors'] == 0
            and all(r['killed_by_assertion'] and not r['independent_errors'] for r in rows[1:]))
    (out/'CHECKS.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    frozen_temp.cleanup()
    return 0 if record['passed'] else 1


if __name__ == '__main__': raise SystemExit(main())
