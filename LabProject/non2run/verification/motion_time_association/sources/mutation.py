"""Scratch-copy source mutants; append-only pure synthetic engineering evidence."""
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

UNIT = Path(__file__).resolve().parents[3]
SOURCE = 'tools/motion_time_association_sources.py'
FAULTS = {
    'skip_seal_and_incomplete_gate': ('verify_archive(p, digest)', 'pass  # mutant skipped archive gate'),
    'ignore_validator_report_pointer': ("v.get('report') != target['path']", 'False'),
    'allow_false_checks': ("c.get('passed') is not True", 'False'),
    'allow_empty_checks': ("not isinstance(checks, list) or not checks", 'not isinstance(checks, list)'),
    'ignore_legacy_audit_summary_flag': ("any(checks.get(k) is not True for k in required)", 'False'),
    'ignore_cells_value_type_cache_location': (
        "if fresh != manifest['score_cells'] or fresh != load(angles / 'score_cells.json') or fresh != load(paths['legacy_reference'] / 'score_cells.json'):",
        'if False:'),
    'gridshot_score_trial_overwrites_motion_capture': ("row['score_grain'] = 'recording_trial'", "row['score_grain'] = 'recording_trial'\n        row['capture_trial'] = score['capture_trial'] if score else row['capture_trial']"),
    'allow_duplicate_reference_role': ('if len(hits) != 1:', 'if not hits:'),
    'skip_final_source_unchanged_gate': ("if after != manifest['inputs_before']:", 'if False:'),
    'median_none_becomes_zero': ("out[metric] = value", "out[metric] = 0. if value is None and metric == 'moving_speed_median' else value"),
    'drop_original_unavailable_mother': ("for r in recordings:\n        original_ok", "for r in [x for x in recordings if x['status'] == 'COMPUTED_PROVISIONAL']:\n        original_ok"),
    'marker_baseline_final_value_contaminated': ('return result\n', "return [dict(z, low_speed_fraction=0.) if z['scenario_axis'] == 'marker_subset' and z['scenario_id'] == 'baseline' else z for z in result]\n"),
    # Reintroduces the pandas round-trip that turned legal None endpoints into NaN.
    'score_pandas_roundtrip_none_becomes_nan': ('unique_scores = [deepcopy(scores[i]) for i in positions]', "unique_scores = sf.to_dict('records')"),
    # Restores the old gate that rejected a sealed PASS check recording errors=[].
    'empty_error_list_rejected_again': ('or not no_errors(c) or', "or c.get('errors', 0) != 0 or"),
    # Any error list passes, so recorded upstream errors are silently accepted.
    'nonempty_error_list_accepted': ('(type(e) is list and not e)', 'type(e) is list'),
    # Loose equality lets bool False and float 0.0 count as "no errors".
    'bool_or_float_zero_errors_accepted': ('(type(e) is int and e == 0)', 'e == 0'),
}
TEST = 'tests/test_motion_time_association_sources.py'


def main(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    with tempfile.TemporaryDirectory(prefix='association_sources_mutation_') as temp:
        scratch = Path(temp) / 'unit'; scratch.mkdir()
        shutil.copytree(UNIT / 'tools', scratch / 'tools', ignore=shutil.ignore_patterns('__pycache__'))
        (scratch / 'tests').mkdir()
        shutil.copyfile(UNIT / 'tests/test_motion_time_association_sources.py', scratch / 'tests/test_motion_time_association_sources.py')
        for folder in ('sources', 'validation'):
            shutil.copytree(UNIT / 'verification/motion_time_association' / folder,
                scratch / 'verification/motion_time_association' / folder,
                ignore=shutil.ignore_patterns('__pycache__', 'evidence_*'))
        shutil.copyfile(UNIT / 'verification/motion_time_association/analysis_config.json', scratch / 'verification/motion_time_association/analysis_config.json')
        original = (scratch / SOURCE).read_text(encoding='utf-8')
        runner = """import json,sys,unittest
sys.path.insert(0,'tests')
import test_motion_time_association_sources as t
r=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(t))
print('RESULT_JSON='+json.dumps(dict(tests=r.testsRun,assertion_failures=len(r.failures),errors=len(r.errors))))
sys.exit(0 if r.wasSuccessful() else 1)
"""
        for name, changes in [('M0', None), *FAULTS.items()]:
            changed = original
            if changes:
                before, after = changes
                if original.count(before) != 1: raise AssertionError((name, original.count(before)))
                changed = original.replace(before, after)
            (scratch / SOURCE).write_text(changed, encoding='utf-8')
            p = subprocess.run([sys.executable, '-B', '-c', runner], cwd=scratch, capture_output=True, text=True)
            log = p.stdout + p.stderr
            (out / (name + '.txt')).write_text(log, encoding='utf-8')
            payload = next((json.loads(x.split('=', 1)[1]) for x in p.stdout.splitlines() if x.startswith('RESULT_JSON=')), {})
            row = dict(name=name, exit_code=p.returncode, **payload)
            row['assertion_killed'] = bool(name != 'M0' and row.get('assertion_failures', 0) > 0 and row.get('errors', -1) == 0)
            records.append(row)
            print(json.dumps(row), flush=True)
    status = ('PASS' if records[0].get('exit_code') == 0 and records[0].get('errors') == 0
              and all(r['assertion_killed'] for r in records[1:]) else 'NEEDS_REVIEW')
    result = dict(utc=datetime.now(timezone.utc).isoformat(), status=status, scope='PURE_SYNTHETIC_SOURCE_TESTS',
        source_sha256=hashlib.sha256(original.encode('utf-8')).hexdigest(),
        test_sha256=hashlib.sha256((UNIT / TEST).read_bytes()).hexdigest(),
        mutation_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), records=records)
    (out / 'RESULTS.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return 0 if status == 'PASS' else 1


if __name__ == '__main__': raise SystemExit(main(sys.argv[1]))
