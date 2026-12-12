"""Run production M0 and controlled synthetic mutants in disposable copies."""
from __future__ import annotations

import getpass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VALIDATION = ROOT/'verification/motion_time_association/validation'
SOURCES = ('motion_time_association_models.py', 'performance_motion.py', 'angle_emg_score.py')


MUTANTS = {
    'legacy_family': ('motion_time_association_models.py',
        "legacy_family = model['family']", "legacy_family = model['family']; family = legacy_family"),
    'raw_correlation': ('motion_time_association_models.py',
        "r = float((x/np.linalg.norm(x)) @ (y/np.linalg.norm(y)))",
        "r = float(np.corrcoef(included[metric].to_numpy(float), included[outcome].to_numpy(float))[0, 1])"),
    'no_condition_adjustment': ('motion_time_association_models.py',
        'fit_association(f, outcome, metric, adjust=adjust)', 'fit_association(f, outcome, metric, adjust=False)'),
    'stress_leaks_inference': ('motion_time_association_models.py',
        'model = _without_inference(model)', 'model = model'),
    'allow_nan': ('motion_time_association_models.py',
        "raise ValueError('NONFINITE_VALUE:'+name)", 'return None'),
    'drop_subject_b_gate': ('performance_motion.py',
        "len(cs) >= 2 and 'B' in cs and any(c != 'B' for c in cs)", 'len(cs) >= 2'),
    'no_CR1_correction': ('performance_motion.py',
        'correction = len(levels)/(len(levels)-1) * (n-1)/(n-k)', 'correction = 1.'),
    'normal_instead_of_cluster_t': ('performance_motion.py',
        "p = float(2*stats.t.sf(abs(b/s), len(levels)-1)) if s > 0 else None",
        "p = float(2*stats.norm.sf(abs(b/s))) if s > 0 else None"),
    'row_scores_not_subject_scores': ('performance_motion.py',
        'scores = np.stack([np.bincount(group_index, weights=column) for column in (X*residual[:, None]).T], axis=1)',
        'scores = X*residual[:, None]'),
    'common_uses_available': ('motion_time_association_models.py',
        "((common_name, common), ('AVAILABLE', available))", "((common_name, available), ('AVAILABLE', available))"),
    'common_only_first_scenario': ('motion_time_association_models.py',
        "for scenario, threshold in domain)]", "for scenario, threshold in domain if scenario == scenarios[axis][0])]"),
    'cohort_no_b_gate': ('motion_time_association_models.py',
        "and any(jobs[job]['condition'] == 'B' for job in ids)", "and True"),
}


# D018 rerun onward: logs are path-scrubbed and privacy-checked (same approach as entry/ and io/mutation.py).
USER_PREFIX = re.compile(r'[A-Za-z]:(?:\\\\|\\|/)+Users(?:\\\\|\\|/)+[^\\/\[\]\'"\s]*', re.IGNORECASE)
USER_DIR = re.compile(r'users(?:\\|/)', re.IGNORECASE)


def path_forms(value):
    """Long and 8.3 short forms of a path, each as written, repr-escaped and with forward slashes."""
    value = str(value)
    forms = {value, os.path.abspath(value), os.path.realpath(value)}
    if os.name == 'nt':
        import ctypes
        for call in (ctypes.windll.kernel32.GetShortPathNameW, ctypes.windll.kernel32.GetLongPathNameW):
            for v in list(forms):
                buf = ctypes.create_unicode_buffer(32768)
                if call(v, buf, len(buf)):
                    forms.add(buf.value)
    out = set()
    for v in forms:
        v = v.rstrip('\\/')
        out |= {v, v.replace('\\', '\\\\'), v.replace('\\', '/')}
    return {v for v in out if len(v) > 3}


def scrub(text, temp=None):
    pairs = [(str(temp) if temp else '', '<TMP>'), (str(ROOT), '<UNIT>'), (tempfile.gettempdir(), '<TEMP>'),
             (os.path.expandvars('%TEMP%'), '<TEMP>'), (str(Path.home()), '<HOME>')]
    found = {}
    for value, label in pairs:
        if value and '%' not in value:
            for form in path_forms(value):
                found.setdefault(form.casefold(), (form, label))
    for value, label in sorted(found.values(), key=lambda x: -len(x[0])):
        text = re.sub(re.escape(value), lambda m, label=label: label, text, flags=re.IGNORECASE)
    return USER_PREFIX.sub('<HOME>', text)


def privacy_leaks(text):
    """Home/temp path forms, the user name, its 8.3 stem, or any users\\ users/ segment."""
    tokens = {form for value in (str(Path.home()), tempfile.gettempdir()) for form in path_forms(value)}
    tokens |= {getpass.getuser(), Path.home().name}
    for form in path_forms(Path.home()):
        name = re.split(r'[\\/]', form)[-1]
        tokens |= {name, name.split('~')[0]}
    folded = text.casefold()
    return sorted({t.casefold() for t in tokens if len(t) > 2 and t.casefold() in folded} | set(USER_DIR.findall(folded)))


def run_process(command, cwd, environment):
    run = subprocess.run(command, cwd=cwd, env=environment, text=True, capture_output=True)
    failures = re.search(r'failures=(\d+)', run.stderr)
    errors = re.search(r'errors=(\d+)', run.stderr)
    assertions = int(failures[1]) if failures else 0
    error_count = int(errors[1]) if errors else 0
    if 'checks.py' in str(command):
        for line in reversed(run.stdout.splitlines()):
            if line.startswith('{'):
                result = json.loads(line)
                assertions = len(result['assertion_failures'])
                error_count = len(result['errors'])
                break
    return dict(assertion_failures=assertions, errors=error_count, exit_code=run.returncode,
                stdout=scrub(run.stdout, cwd), stderr=scrub(run.stderr, cwd))


def main():
    results = []
    for name in ('M0', *MUTANTS):
        with tempfile.TemporaryDirectory(prefix='motion_association_model_') as temporary:
            copy = Path(temporary)
            (copy/'tools').mkdir()
            (copy/'tests').mkdir()
            (copy/'verification/motion_time_association/validation').mkdir(parents=True)
            for source in SOURCES:
                shutil.copyfile(ROOT/'tools'/source, copy/'tools'/source)
            shutil.copyfile(ROOT/'tests/test_motion_time_association_models.py',
                            copy/'tests/test_motion_time_association_models.py')
            for source in ('checks.py', 'inputs.py'):
                shutil.copyfile(VALIDATION/source, copy/'verification/motion_time_association/validation'/source)
            shutil.copyfile(VALIDATION.parent/'analysis_config.json', copy/'verification/motion_time_association/analysis_config.json')
            if name != 'M0':
                source, before, after = MUTANTS[name]
                path = copy/'tools'/source
                text = path.read_text(encoding='utf-8')
                if text.count(before) != 1:
                    raise ValueError('MUTATION_ANCHOR_NOT_UNIQUE:'+name)
                path.write_text(text.replace(before, after), encoding='utf-8')
            environment = dict(os.environ, PYTHONPATH=str(copy/'tools'))
            tests = run_process([sys.executable, '-m', 'unittest', 'discover', '-s', str(copy/'tests'),
                                 '-p', 'test_motion_time_association_models.py'], copy, environment)
            checks = run_process([sys.executable, str(copy/'verification/motion_time_association/validation/checks.py'),
                                  'motion_time_association_models'], copy, environment)
            killed = (name != 'M0' and (tests['assertion_failures'] or checks['assertion_failures'])
                      and not (tests['errors'] or checks['errors']))
            results.append(dict(name=name, repo_tests=tests, independent_checks=checks,
                                killed_by_assertion_without_error=bool(killed)))
            print(name, 'repo_assertions', tests['assertion_failures'], 'repo_errors', tests['errors'],
                  'repo_exit', tests['exit_code'], 'checks_assertions', checks['assertion_failures'],
                  'checks_errors', checks['errors'], 'checks_exit', checks['exit_code'], 'kill', bool(killed), flush=True)
    text = json.dumps(results, ensure_ascii=False, indent=2)
    if privacy_leaks(text):  # never write leaked text
        raise SystemExit('PRIVACY_CHECK_FAILED')
    (HERE/'mutation_results.json').write_text(text, encoding='utf-8')
    return 0 if all(r['killed_by_assertion_without_error'] for r in results[1:]) and all(
        r['exit_code'] == 0 for r in (results[0]['repo_tests'], results[0]['independent_checks'])) else 1


if __name__ == '__main__':
    raise SystemExit(main())
