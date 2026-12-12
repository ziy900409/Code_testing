"""Scratch-copy IO mutants; pure synthetic engineering evidence, production never edited.

Usage: python -B mutation.py <new evidence dir>
Only assertion failures with zero errors and non-zero exit count as a kill.
"""
from datetime import datetime, timezone
import getpass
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
HERE_REL = Path('verification/motion_time_association')
SOURCE = 'tools/motion_time_association_io.py'
TEST = 'tests/test_motion_time_association_io.py'
FAULTS = {
    'entry_exemption_removed': ("    projected['input']['entry']=expected['input']['entry']\n", ''),
    'whole_input_exempted': ("projected['input']['entry']=expected['input']['entry']", "projected['input']=expected['input']"),
    'policy_equality_skipped': ("if projected!=expected:raise", 'if False:raise'),
    'promotion_guard_dropped': ("if (c['judgement']['score_gate']!=", "if False and (c['judgement']['score_gate']!="),
    'measurement_flag_unchecked': ("            or c['authorization']['independent_measurement_validated']):", '            ):'),
    'frozen_spec_sha_skipped': ("if sha(CONFIG)!=FROZEN_CONFIG_SHA256 or expected['spec_sha256']!=sha(HERE/'SPEC.md'):", 'if sha(CONFIG)!=FROZEN_CONFIG_SHA256:'),
    'nonfinite_allowed': ("raise ValueError('NONFINITE_OUTPUT_NOT_A_NULL_REASON')", 'return None'),
    'ndarray_passthrough': ('if isinstance(value,np.ndarray):return jsonable(value.tolist())', 'if isinstance(value,np.ndarray):return value'),
    'numpy_scalar_passthrough': ('if isinstance(value,np.generic):return jsonable(value.item())', 'if isinstance(value,np.generic):return value'),
    'path_native_separator': ('return value.as_posix()', 'return str(value)'),
    'audit_digest_unchecked': ("if digest!=actual or row['previous_event_sha256']!=previous", "if row['previous_event_sha256']!=previous"),
    'audit_previous_unchecked': ("or row['previous_event_sha256']!=previous or row['seq']!=i+1", "or row['seq']!=i+1"),
    'audit_seq_unchecked': (" or row['seq']!=i+1:", ':'),
    'audit_hash_unsorted': ("row['event_sha256']=hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False)", "row['event_sha256']=hashlib.sha256(json.dumps(row,ensure_ascii=False)"),
    'audit_previous_not_linked': ('previous=digest;seq=i+2', 'previous=None;seq=i+2'),
    'private_id_guard_removed': ("if p.resolve().is_relative_to(HERE.resolve()) and re.search(r'job_[0-9a-f]{20}',encoded):", 'if False:'),
    'private_id_guard_any_path': ("if p.resolve().is_relative_to(HERE.resolve()) and re.search", 'if re.search'),
    'private_id_guard_after_write': (
        "    if p.resolve().is_relative_to(HERE.resolve()) and re.search(r'job_[0-9a-f]{20}',encoded):\n        raise ValueError('PRIVATE_RECORDING_IN_PUBLIC_JOURNAL')\n    with p.open('a',encoding='utf-8',newline='\\n') as f:f.write(encoded);f.flush()\n",
        "    with p.open('a',encoding='utf-8',newline='\\n') as f:f.write(encoded);f.flush()\n    if p.resolve().is_relative_to(HERE.resolve()) and re.search(r'job_[0-9a-f]{20}',encoded):\n        raise ValueError('PRIVATE_RECORDING_IN_PUBLIC_JOURNAL')\n"),
    'manifest_keeps_scratch_pipeline_py': ("if not any(x.startswith(('evidence_','pipeline_','scratch_'))", "if not any(x.startswith(('evidence_',))"),
    'manifest_keeps_evidence_py': ("if not any(x.startswith(('evidence_','pipeline_','scratch_'))", "if not any(x.startswith(('pipeline_','scratch_'))"),
    'manifest_drops_shared_dep': ("'reproduction_io.py',", ''),
    'manifest_drops_baseline_json': ("files.update([CONFIG,HERE/'BASELINE.json'])", 'files.update([CONFIG])'),
    'check_sources_skips_baseline': ("    for name,digest in b['files'].items():", '    for name,digest in {}.items():'),
    'check_sources_skips_tested': ("if sha(source(UNIT,name))!=digest:raise ValueError('TESTED_SOURCE_CHANGED:'+name)", 'pass'),
    'unchanged_sha_only': ('if after!=before:raise', "if {k:v['sha256'] for k,v in after.items()}!={k:v['sha256'] for k,v in before.items()}:raise"),
    'unchanged_size_mtime_only': ('if after!=before:raise', "if {k:(v['size'],v['mtime_ns']) for k,v in after.items()}!={k:(v['size'],v['mtime_ns']) for k,v in before.items()}:raise"),
    'replay_no_quote_escape': ('.replace("\'","\'\'")', ''),
    'replay_output_into_out': ("q(out.parent/(out.name+'_REPLAY_NEW_NAME'))", 'q(out)'),
    'replay_none_option_written': ('if v is not None:command+=', 'if True:command+='),
    'engineering_accepts_any_status': ("if r['status']!='PASS_MOTION_TIME_ASSOCIATION_ENGINEERING' or not r.get('sources'):", "if not r.get('sources'):"),
    'engineering_accepts_empty_sources': ("if r['status']!='PASS_MOTION_TIME_ASSOCIATION_ENGINEERING' or not r.get('sources'):", "if r['status']!='PASS_MOTION_TIME_ASSOCIATION_ENGINEERING' or 'sources' not in r:"),
    'engineering_skips_source_check': ("check_sources(r['sources']);return r", 'return r'),
    'engineering_skips_archive_verify': ("verify_archive(path,sha(path/'FINAL_HASHES.json'));", ''),
    # D016 (evidence_02 onward): explicit five-file navigation exclusion.
    'd016_exclusion_dropped': ("        if name in BASELINE_UNGUARDED_NAVIGATION:continue\n", ''),
    'd016_exclusion_widened_top_level_md': ('if name in BASELINE_UNGUARDED_NAVIGATION:continue',
                                            "if name.count('/')==2 and name.endswith('.md'):continue"),
    'd016_exclusion_by_basename': ('if name in BASELINE_UNGUARDED_NAVIGATION:continue',
                                   "if name.rsplit('/',1)[-1] in {n.rsplit('/',1)[-1] for n in BASELINE_UNGUARDED_NAVIGATION}:continue"),
    'd016_constant_widened': ("'LabProject/non2run/ARCHIVE_NAVIGATION.md')",
                              "'LabProject/non2run/ARCHIVE_NAVIGATION.md','LabProject/non2run/CORTEX_TIMING_DECISIONS.md')"),
    'd016_constant_narrowed': (",'LabProject/non2run/ARCHIVE_NAVIGATION.md')", ')'),
    # evidence_02 deleted the whole line and left an empty loop body (IndentationError, not a kill).
    'd016_presence_unchecked': ("if name not in b['files']:raise ValueError('BASELINE_EXCLUSION_NOT_IN_BASELINE:'+name)", "if name not in b['files']:pass"),
    'd016_report_always_unchanged': ("unchanged_from_base=present and sha(p)==b['files'][name]", 'unchanged_from_base=present'),
    'd016_report_absent': ('    return report\n', '    return None\n'),
}


# evidence_04 onward: logs are path-scrubbed (same approach as entry/mutation.py scrub()).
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
    pairs = [(str(Path(temp) / 'unit'), '<SCRATCH_UNIT>'), (str(temp), '<TMP>'), (str(UNIT), '<UNIT>'),
             (tempfile.gettempdir(), '<TEMP>'), (os.path.expandvars('%TEMP%'), '<TEMP>'), (str(Path.home()), '<HOME>')]
    found = {}
    for value, label in pairs:
        if value and '%' not in value:
            for form in path_forms(value):
                found.setdefault(form.casefold(), (form, label))
    return sorted(found.values(), key=lambda x: -len(x[0]))


# evidence_05 onward: unittest diff truncation ("C:\\Users\\NAME~1.[89 chars]") defeats full-form matching,
# so any remaining drive:/Users/<segment> prefix is replaced generically and also counts as a leak.
USER_PREFIX = re.compile(r'[A-Za-z]:(?:\\\\|\\|/)+Users(?:\\\\|\\|/)+[^\\/\[\]\'"\s]*', re.IGNORECASE)
USER_DIR = re.compile(r'users(?:\\|/)', re.IGNORECASE)


def scrub(text, temp):
    for value, label in roots(temp):
        text = re.sub(re.escape(value), lambda m, label=label: label, text, flags=re.IGNORECASE)
    return USER_PREFIX.sub('<HOME>', text)


def private_tokens(temp):
    """Strings that must never appear in written evidence: HOME/TMP forms and the user name."""
    tokens = {form for value in (str(Path.home()), tempfile.gettempdir(), str(temp)) for form in path_forms(value)}
    tokens |= {getpass.getuser(), Path.home().name}
    for form in path_forms(Path.home()):
        name = re.split(r'[\\/]', form)[-1]
        tokens |= {name, name.split('~')[0]}  # 8.3 stem survives diff truncation
    return {t.casefold() for t in tokens if len(t) > 2}


def privacy_leaks(text, temp):
    folded = text.casefold()
    return sorted({t for t in private_tokens(temp) if t in folded} | set(USER_DIR.findall(folded)))


RUNNER = """import json,sys,unittest
sys.path.insert(0,'tests')
import test_motion_time_association_io as t
r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(t))
print('RESULT_JSON='+json.dumps(dict(tests=r.testsRun,assertion_failures=len(r.failures),errors=len(r.errors),
    expected_failures=len(r.expectedFailures),unexpected_successes=len(r.unexpectedSuccesses),
    failed=sorted(x[0].id().split('.',1)[1] for x in r.failures),errored=sorted(x[0].id().split('.',1)[1] for x in r.errors),
    module_file=t.io.__file__)))
sys.exit(0 if r.wasSuccessful() else 1)
"""


def main(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    original_bytes = (UNIT / SOURCE).read_bytes()
    original = original_bytes.decode('utf-8')
    environment = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    records = []
    leaked = []
    with tempfile.TemporaryDirectory(prefix='association_io_mutation_') as temp:
        scratch = Path(temp) / 'unit'
        shutil.copytree(UNIT / 'tools', scratch / 'tools', ignore=shutil.ignore_patterns('__pycache__'))
        (scratch / 'tests').mkdir()
        shutil.copyfile(UNIT / TEST, scratch / TEST)
        shutil.copytree(UNIT / HERE_REL, scratch / HERE_REL, ignore=shutil.ignore_patterns('__pycache__', 'evidence_*'))
        for name, change in [('M0', None), *FAULTS.items()]:
            changed = original
            if change:
                before, after = change
                if original.count(before) != 1: raise AssertionError((name, original.count(before)))
                changed = original.replace(before, after)
            (scratch / SOURCE).write_bytes(changed.encode('utf-8'))
            p = subprocess.run([sys.executable, '-B', '-c', RUNNER], cwd=scratch, env=environment,
                               capture_output=True, text=True, encoding='utf-8', errors='replace')
            log = scrub(p.stdout + p.stderr, temp)
            if privacy_leaks(log, temp):  # never write leaked text; the round cannot be PASS
                leaked.append(name)
                log = '<REDACTED_PRIVACY_CHECK_FAILED>\n'
            (out / (name + '.txt')).write_text(log, encoding='utf-8')
            payload = next((json.loads(x.split('=', 1)[1]) for x in p.stdout.splitlines() if x.startswith('RESULT_JSON=')), {})
            loaded = payload.pop('module_file', '')
            if loaded and Path(loaded).resolve() != (scratch / SOURCE).resolve():
                raise AssertionError(('MUTANT_NOT_LOADED_FROM_SCRATCH', name, loaded))
            row = dict(name=name, exit_code=p.returncode, mutant_sha256=hashlib.sha256(changed.encode('utf-8')).hexdigest(), **payload)
            row['assertion_killed'] = bool(name != 'M0' and p.returncode != 0 and row.get('assertion_failures', 0) > 0
                                           and row.get('errors', -1) == 0)
            records.append(row)
            print(json.dumps({k: v for k, v in row.items() if k not in ('failed', 'errored')}), flush=True)
    m0 = records[0]
    status = ('PASS' if m0.get('exit_code') == 0 and m0.get('errors') == 0 and m0.get('assertion_failures') == 0
              and all(r['assertion_killed'] for r in records[1:]) and not leaked else 'NEEDS_REVIEW')
    result = dict(utc=datetime.now(timezone.utc).isoformat(), status=status, scope='PURE_SYNTHETIC_IO_TESTS',
        source=SOURCE, source_sha256=hashlib.sha256(original_bytes).hexdigest(),
        test=TEST, test_sha256=hashlib.sha256((UNIT / TEST).read_bytes()).hexdigest(),
        python=sys.version, privacy_check='FAILED:' + ','.join(leaked) if leaked else 'PASS', kill_rule='assertion_failures>0 AND errors==0 AND exit_code!=0; errors/crashes never count',
        summary=dict(mutants=len(records) - 1, assertion_killed=sum(r['assertion_killed'] for r in records[1:]),
                     with_errors=sum(1 for r in records[1:] if r.get('errors', 0) > 0),
                     survived=sum(1 for r in records[1:] if r.get('exit_code') == 0)),
        records=records)
    (out / 'RESULTS.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return 0 if status == 'PASS' else 1


if __name__ == '__main__': raise SystemExit(main(sys.argv[1]))
