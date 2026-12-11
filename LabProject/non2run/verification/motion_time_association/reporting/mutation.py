"""Scratch-copy mutants of the report module; pure synthetic engineering evidence.

Usage: .venv-analysis/Scripts/python.exe verification/motion_time_association/reporting/mutation.py <new evidence folder>

The production file is never modified: tools/, the report test, the synthetic
input module, the frozen config and reporting/checks.py are copied into a
temporary unit, and each mutant edits only the scratch report.py. Two
independent columns are recorded per mutant: the repo unittest module and the
hand-computed checks.py. A column kills a mutant only by assertion failures
with zero errors; crashes/errors and nonzero exits alone are never kills.
Producer outputs (models module, unchanged by report mutants) are pickled once
by M0 through MTA_REPORT_TEST_CACHE and reused read-only by the mutants.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

UNIT = Path(__file__).resolve().parents[3]
SOURCE = 'tools/motion_time_association_report.py'
TEST = 'tests/test_motion_time_association_report.py'

MUTANTS = {
    'ci_95_instead_of_simultaneous': (
        "lo, hi = coefficient.get('simultaneous_ci_low'), coefficient.get('simultaneous_ci_high')",
        "lo, hi = coefficient.get('ci_low'), coefficient.get('ci_high')"),
    'none_effect_plotted_as_zero': (
        "y = np.array([row[field] if row[field] is not None else np.nan for row in values], float)",
        "y = np.array([row[field] if row[field] is not None else 0. for row in values], float)"),
    'partial_r_gets_interval': (
        "                        if field == 'beta':\n                            for point, row in zip(xx, values):",
        "                        if True:\n                            for point, row in zip(xx, values):"),
    'common_available_swapped': (
        "                            for kind in (COMMON, 'AVAILABLE')]",
        "                            for kind in ('AVAILABLE', COMMON)]"),
    'stress_none_counted_as_zero_r': (
        "finite = [row['partial_r'] for row in values if row['partial_r'] is not None]",
        "finite = [row['partial_r'] or 0. for row in values]"),
    'stress_range_uses_beta': (
        "finite = [row['partial_r'] for row in values if row['partial_r'] is not None]",
        "finite = [row['beta'] for row in values if row['beta'] is not None]"),
    'stress_wrong_rule_grid_baseline': (
        "baseline_id = 'min_0.1_gap_0.05' if axis == 'rule_grid' else 'baseline'",
        "baseline_id = scenario_ids[0]"),
    'facts_count_only_estimated': (
        "for row in models)\n    counts =",
        "for row in models if row['status'] == 'ESTIMATED')\n    counts ="),
    'report_facts_diverges': (
        "_dump(out/'report_facts.json', facts)",
        "_dump(out/'report_facts.json', dict(facts, stress_models=facts['stress_models']-1))"),
    'n_and_G_swapped_in_table': (
        "f\"{row['n_observations']}/{row['n_subjects']}\"",
        "f\"{row['n_subjects']}/{row['n_observations']}\""),
    'nonestimable_effect_guard_removed': (
        "if row['status'] != 'ESTIMATED' and (row.get('beta') is not None",
        "if False and (row.get('beta') is not None"),
    'links_not_filtered_to_existing': (
        "links = [name for name in candidates if (out/name).is_file()]",
        "links = candidates"),
    'stress_source_table_misnamed': (
        "save(fig, 'stress_'+axis+'_'+outcome, title, 'sensitivity.csv')",
        "save(fig, 'stress_'+axis+'_'+outcome, title, 'sensitivity_table.csv')"),
    'last_threshold_dropped': (
        "ts = c['thresholds_mm_s']",
        "ts = c['thresholds_mm_s'][:-1]"),
    'count_table_layout_regression': (
        "bbox=[0, -.52, 1, .27]",
        "bbox=[0, -.43, 1, .27]"),
    'reason_codes_omitted_from_cells': (
        "if row['status'] != 'ESTIMATED' else '') for row in values] for values in panel_rows]",
        "if False else '') for row in values] for values in panel_rows]"),
}

TEST_RUNNER = """import json,sys,unittest
sys.path[:0]=['tests','tools','verification/motion_time_association/validation']
import test_motion_time_association_report as t
r=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(t))
print('RESULT_JSON='+json.dumps(dict(tests=r.testsRun,assertion_failures=len(r.failures),errors=len(r.errors))))
sys.exit(0 if r.wasSuccessful() else 1)
"""


def copy_unit(target):
    shutil.copytree(UNIT/'tools', target/'tools', ignore=shutil.ignore_patterns('__pycache__'))
    (target/'tests').mkdir()
    shutil.copyfile(UNIT/TEST, target/TEST)
    folder = target/'verification/motion_time_association'
    (folder/'validation').mkdir(parents=True)
    (folder/'reporting').mkdir()
    shutil.copyfile(UNIT/'verification/motion_time_association/validation/inputs.py', folder/'validation/inputs.py')
    shutil.copyfile(UNIT/'verification/motion_time_association/analysis_config.json', folder/'analysis_config.json')
    shutil.copyfile(UNIT/'verification/motion_time_association/reporting/checks.py', folder/'reporting/checks.py')


def run_column(command, cwd, environment):
    p = subprocess.run(command, cwd=cwd, env=environment, capture_output=True, text=True, encoding='utf-8', errors='replace')
    return p.returncode, p.stdout+p.stderr


def run_mutant(name, change, base, cache, logs):
    unit = base/name
    copy_unit(unit)
    if change:
        before, after = change
        text = (unit/SOURCE).read_text(encoding='utf-8')
        if text.count(before) != 1:
            raise AssertionError(('MUTANT_ANCHOR_NOT_UNIQUE', name, text.count(before)))
        (unit/SOURCE).write_text(text.replace(before, after), encoding='utf-8')
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(['tools', 'verification/motion_time_association/validation']),
                       MTA_REPORT_TEST_CACHE=str(cache), PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
    exit_tests, log_tests = run_column([sys.executable, '-B', '-c', TEST_RUNNER], unit, environment)
    exit_checks, log_checks = run_column([sys.executable, '-B', 'verification/motion_time_association/reporting/checks.py'], unit, environment)
    (logs/(name+'.txt')).write_text('== unittest ==\n'+log_tests+'\n== checks.py ==\n'+log_checks, encoding='utf-8')
    tests = next((json.loads(x.split('=', 1)[1]) for x in log_tests.splitlines() if x.startswith('RESULT_JSON=')), {})
    checks = next((json.loads(x) for x in reversed(log_checks.splitlines()) if x.startswith('{"checks"')), {})
    row = dict(name=name,
        unittest=dict(exit_code=exit_tests, **tests),
        checks=dict(exit_code=exit_checks, checks=checks.get('checks'), passed=checks.get('passed'),
                    assertion_failures=len(checks.get('assertion_failures', [])) if checks else None,
                    errors=len(checks.get('errors', [])) if checks else None,
                    failed=checks.get('assertion_failures', []), errored=checks.get('errors', [])))
    u, k = row['unittest'], row['checks']
    row['killed_by_unittest_assertions'] = bool(u.get('assertion_failures', 0) > 0 and u.get('errors', -1) == 0)
    row['killed_by_checks_assertions'] = bool((k['assertion_failures'] or 0) > 0 and k['errors'] == 0)
    row['assertion_killed'] = bool(name != 'M0' and (row['killed_by_unittest_assertions'] or row['killed_by_checks_assertions']))
    row['had_errors'] = bool(u.get('errors', 1) or (k['errors'] if k['errors'] is not None else 1))
    shutil.rmtree(unit, ignore_errors=True)
    print(json.dumps(row), flush=True)
    return row


def main(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    logs = out/'logs'
    logs.mkdir()
    source = (UNIT/SOURCE).read_bytes()
    with tempfile.TemporaryDirectory(prefix='association_report_mutation_') as temp:
        base = Path(temp)
        cache = base/'producer_cache'
        records = [run_mutant('M0', None, base, cache, logs)]
        with ThreadPoolExecutor(max_workers=int(os.environ.get('MTA_MUTATION_WORKERS', '6'))) as pool:
            futures = [pool.submit(run_mutant, name, change, base, cache, logs) for name, change in MUTANTS.items()]
            records += [f.result() for f in futures]
    m0 = records[0]
    m0_clean = (m0['unittest'].get('exit_code') == 0 and m0['unittest'].get('errors') == 0
                and m0['unittest'].get('assertion_failures') == 0 and m0['checks']['exit_code'] == 0
                and m0['checks']['errors'] == 0 and m0['checks']['assertion_failures'] == 0)
    kills = sum(r['assertion_killed'] for r in records[1:])
    status = 'PASS' if m0_clean and kills == len(records)-1 else 'NEEDS_REVIEW'
    result = dict(utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), status=status,
        scope='PURE_SYNTHETIC_REPORT_PRESENTATION_ENGINEERING', method_status='PROVISIONAL', researcher_status_judge=None,
        source=SOURCE, source_sha256=hashlib.sha256(source).hexdigest(),
        test_sha256=hashlib.sha256((UNIT/TEST).read_bytes()).hexdigest(),
        checks_sha256=hashlib.sha256((UNIT/'verification/motion_time_association/reporting/checks.py').read_bytes()).hexdigest(),
        mutants=len(records)-1, assertion_kills=kills,
        mutants_with_errors=[r['name'] for r in records[1:] if r['had_errors']],
        survivors=[r['name'] for r in records[1:] if not r['assertion_killed']],
        kill_rule='A column kills only with assertion_failures>0 and errors==0; exit codes and crashes are not kills.',
        records=records)
    (out/'RESULTS.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print('STATUS', status, 'kills', kills, '/', len(records)-1)
    return 0 if status == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
