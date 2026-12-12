"""Scratch mutants of the root entry/engineering modules; production files are never edited.

Each mutant is written to a temporary file and loaded under the canonical module
name in a fresh subprocess, then the unit's fast tests run against it. Only
errors=0, assertion_failures>0 and exit 1 is an assertion kill.
Usage: python -B mutation.py <output RESULTS.json>
"""
from datetime import datetime, timezone
import hashlib
import json
import getpass
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

UNIT = Path(__file__).resolve().parents[3]
HERE = UNIT/'verification/motion_time_association'
TESTS = ['test_motion_time_association_run', 'test_motion_time_association_engineering']
BOUND = ('tools/motion_time_association_run.py', 'tools/motion_time_association_engineering.py',
         'tests/test_motion_time_association_run.py', 'tests/test_motion_time_association_engineering.py')
RUN = ('motion_time_association_run', 'tools/motion_time_association_run.py')
ENG = ('motion_time_association_engineering', 'tools/motion_time_association_engineering.py')
MUTANTS = {
    'skip_engineering_gate': (RUN, "    verify_archive(engineering)  # explicit INCOMPLETE_ARCHIVE before any hashing\n    check_engineering(engineering)\n", ''),
    'analyze_ignores_preflight_seal': (RUN, "    verify_archive(pre, a.preflight_seal)\n    run = load(pre/'run.json')", "    verify_archive(pre)\n    run = load(pre/'run.json')"),
    'analyze_accepts_other_config': (RUN, " or load(pre/'analysis_config.json') != c:", ':'),
    'references_drop_preflight': (RUN, "refs = [dict(role='preflight', path=a.preflight, seal_sha256=a.preflight_seal), *manifest['references']]",
                                  "refs = [*manifest['references']]"),
    'analysis_promotes_method': (RUN, "association_role='EXPLORATORY_ONLY', **BOUNDARY)",
                                 "association_role='EXPLORATORY_ONLY', **dict(BOUNDARY, method_status='VALIDATED'))"),
    'failure_not_recorded': (RUN, "write(out/'failure.txt', traceback.format_exc())", 'pass'),
    'validate_fail_exit_zero': (RUN, "return 1 if a.mode == 'validate' and run['status'] != 'PASS_MOTION_TIME_ASSOCIATION_POSTSEAL' else 0", 'return 0'),
    'cohorts_store_rows': (RUN, "cells.append(dict({k: v for k, v in cell.items() if k != 'rows'}, n_rows=len(cell['rows'])))",
                           "cells.append(dict(cell, n_rows=len(cell['rows'])))"),
    'manifest_keeps_rows': (RUN, "MANIFEST_OMIT = ('rows', 'recordings')", "MANIFEST_OMIT = ('recordings',)"),
    'acceptable_counts_crash': (ENG, "return (result['tests'] > 0 and result['errors'] == 0 and", "return (result['tests'] > 0 and"),
    'expected_failures_counted': (ENG, "r'(?<!expected )failures=(\\d+)'", "r'failures=(\\d+)'"),
    'sources_evidence_ignores_sha': (ENG, "if (r.get('status') != 'PASS' or r.get('source_sha256') != current", "if (r.get('status') != 'PASS'"),
    'evidence_rounds_oldest_first': (ENG, 'reverse=True)', 'reverse=False)'),
    'validation_sha_ignored': (ENG, "        if sha(unit/name) != digest:\n            raise ValueError('UNIT_SOURCE_CHANGED:validation:'+name)",
                               "        if False:\n            raise ValueError('UNIT_SOURCE_CHANGED:validation:'+name)"),
    'validation_status_ignored': (ENG, "if r.get('status') != 'PASS':\n        raise ValueError('UNIT_EVIDENCE_NOT_PASS:validation')",
                                  "if False:\n        raise ValueError('UNIT_EVIDENCE_NOT_PASS:validation')"),
    'validation_repo_errors_ignored': (ENG, "if any(row['repo_tests']['errors'] for row in rows) or rows[0]['repo_tests']['exit_code'] != 0:", 'if False:'),
    'models_hash_ignored': (ENG, "        if sha(unit/name) != digest:\n            raise ValueError('UNIT_SOURCE_CHANGED:models:'+name)",
                            "        if False:\n            raise ValueError('UNIT_SOURCE_CHANGED:models:'+name)"),
    'validation_crash_counts_as_kill': (ENG, "if row.get('errors', 1) != 0:  # validation", 'if False:  # validation'),
    'entry_stale_tolerated': (ENG, "if r['source_sha256'].get(name) != sha(unit/name):", 'if False:'),
    'required_test_absence_silent': (ENG, "if spec.get('optional'):", 'if True:'),
    'entry_uses_first_round': (ENG, 'p = rounds[-1]', 'p = rounds[0]'),
    'smoke_failure_passes': (ENG, 'status=PENDING if blockers else STATUS', 'status=STATUS'),
    'source_change_ignored': (ENG, "        if before != after:\n            raise ValueError('ENGINEERING_SOURCES_CHANGED_DURING_RUN')",
                              "        if False:\n            raise ValueError('ENGINEERING_SOURCES_CHANGED_DURING_RUN')"),
    # D016 (evidence_06 onward): five navigation docs reported, all else byte-guarded.
    'baseline_navigation_always_unchanged': (ENG, "unchanged_from_base=current == b['files'][name]", 'unchanged_from_base=True'),
    'baseline_navigation_report_dropped': (ENG, 'unguarded_navigation=navigation, ', ''),
    'baseline_exclusion_dropped': (ENG, 'if name not in excluded and sha(unit.parents[1]/name) != digest]',
                                   'if sha(unit.parents[1]/name) != digest]'),
    'baseline_exclusion_widened_top_level_md': (ENG, 'if name not in excluded and sha(',
                                                "if not (name.count('/') == 2 and name.endswith('.md')) and sha("),
    'baseline_exclusion_presence_unchecked': (ENG, "    if missing:\n        raise ValueError('BASELINE_EXCLUSION_NOT_IN_BASELINE:'+','.join(missing))\n", ''),
}
RUNNER = r"""import importlib.util,json,sys,unittest
unit,name,path=sys.argv[1:4]
sys.path[:0]=[unit+'/tools',unit+'/tests']
if name!='-':
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module)
suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(t) for t in sys.argv[4:])
r=unittest.TextTestRunner(verbosity=1).run(suite)
print('RESULT_JSON='+json.dumps(dict(tests=r.testsRun,assertion_failures=len(r.failures),errors=len(r.errors),
    expected_failures=len(r.expectedFailures),unexpected_successes=len(r.unexpectedSuccesses),skipped=len(r.skipped))))
sys.exit(0 if r.wasSuccessful() else 1)
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def roots(temp):
    """Scrubbed roots, longest first; every short/long/escaped form of each."""
    pairs = [(str(temp), '<TMP>'), (str(UNIT), '<UNIT>'), (tempfile.gettempdir(), '<TEMP>'),
             (os.path.expandvars('%TEMP%'), '<TEMP>'), (str(Path.home()), '<HOME>')]
    found = {}
    for value, label in pairs:
        if value and '%' not in value:
            for form in path_forms(value):
                found.setdefault(form.casefold(), (form, label))
    return sorted(found.values(), key=lambda x: -len(x[0]))


def scrub(text, temp):
    for value, label in roots(temp):
        text = re.sub(re.escape(value), lambda m, label=label: label, text, flags=re.IGNORECASE)
    return text


def private_tokens(temp):
    """Strings that must never appear in written evidence: HOME/TMP forms and the user name."""
    tokens = {form for value in (str(Path.home()), tempfile.gettempdir(), str(temp)) for form in path_forms(value)}
    user = getpass.getuser()
    tokens |= {user, Path.home().name}
    for form in path_forms(Path.home()):
        tokens.add(re.split(r'[\\/]', form)[-1])
    return {t.casefold() for t in tokens if len(t) > 2}


def privacy_leaks(text, temp):
    folded = text.casefold()
    return sorted(t for t in private_tokens(temp) if t in folded)


def execute(name, path, temp, e2e=False):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(UNIT/'tools'), str(HERE/'validation')]))
    env.pop('MOTION_TIME_ASSOCIATION_E2E', None)
    if e2e:
        env['MOTION_TIME_ASSOCIATION_E2E'] = '1'
    p = subprocess.run([sys.executable, '-B', '-c', RUNNER, str(UNIT), name, str(path), *TESTS],
                       cwd=UNIT, env=env, capture_output=True, text=True)
    payload = next((json.loads(x.split('=', 1)[1]) for x in p.stdout.splitlines() if x.startswith('RESULT_JSON=')),
                   dict(tests=0, assertion_failures=0, errors=1))
    return dict(payload, exit_code=p.returncode, log_tail=scrub((p.stdout+p.stderr)[-1500:], temp))


def accepted(r, mutant):
    return (r['tests'] > 0 and r['errors'] == 0 and
            ((r['exit_code'] == 1 and r['assertion_failures'] > 0) if mutant else
             (r['exit_code'] == 0 and r['assertion_failures'] == 0)))


def main(output):
    output = Path(output)
    if output.exists():
        raise SystemExit('OUTPUT_ALREADY_EXISTS')
    before = {n: sha(UNIT/n) for n in BOUND}
    rows = []
    with tempfile.TemporaryDirectory(prefix='association_entry_mutation_') as tmp:
        temp = Path(tmp)
        rows.append(dict(mutant='M0', target=None, tests=execute('-', '-', temp)))
        print('M0', json.dumps({k: v for k, v in rows[0]['tests'].items() if k != 'log_tail'}), flush=True)
        for mutant, ((module, relative), old, new) in MUTANTS.items():
            text = (UNIT/relative).read_text(encoding='utf-8')
            if text.count(old) != 1:
                raise ValueError('MUTATION_ANCHOR_NOT_UNIQUE:'+mutant)
            path = temp/(mutant+'.py')
            path.write_text(text.replace(old, new), encoding='utf-8')
            result = execute(module, path, temp)
            rows.append(dict(mutant=mutant, target=relative, tests=result))
            print(mutant, 'kill' if accepted(result, True) else 'NOT_KILLED',
                  json.dumps({k: v for k, v in result.items() if k != 'log_tail'}), flush=True)
        e2e = execute('-', '-', temp, e2e=True)
        print('M0_with_e2e', json.dumps({k: v for k, v in e2e.items() if k != 'log_tail'}), flush=True)
    after = {n: sha(UNIT/n) for n in BOUND}
    if before != after:
        raise SystemExit('SOURCES_CHANGED_DURING_MUTATION_RUN')
    for row in rows:
        row['classification'] = ('baseline' if row['mutant'] == 'M0' and accepted(row['tests'], False) else
                                 'assertion_killed' if row['mutant'] != 'M0' and accepted(row['tests'], True) else
                                 'NOT_ACCEPTED')
    status = 'PASS' if all(r['classification'] != 'NOT_ACCEPTED' for r in rows) and accepted(e2e, False) else 'NEEDS_REVIEW'
    result = dict(utc=datetime.now(timezone.utc).isoformat(), status=status, scope='PURE_SYNTHETIC_ENTRY_TESTS',
        source_sha256=before, tests=TESTS, rows=rows, m0_with_e2e=e2e,
        kills=sum(r['classification'] == 'assertion_killed' for r in rows),
        mutants=len(rows)-1, errors_in_mutants=sum(r['tests']['errors'] > 0 for r in rows[1:]),
        criterion='errors==0 and assertion_failures>0 and exit_code==1; crash/import error is never a kill',
        method_status='PROVISIONAL', researcher_status_judge=None)
    text = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    leaks = privacy_leaks(text, temp)
    result['privacy_check'] = 'FAILED' if leaks else 'PASS'
    if leaks:  # never write the leaked text; the round is not PASS
        print('PRIVACY_CHECK_FAILED', len(leaks), 'token(s)', flush=True)
        for r in [*(row['tests'] for row in rows), e2e]:
            r['log_tail'] = '<REDACTED_PRIVACY_CHECK_FAILED>'
        result['status'] = status = 'NEEDS_REVIEW'
    text = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    if privacy_leaks(text, temp):
        raise SystemExit('PRIVACY_CHECK_FAILED_UNREDACTABLE')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding='utf-8')
    return 0 if status == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
