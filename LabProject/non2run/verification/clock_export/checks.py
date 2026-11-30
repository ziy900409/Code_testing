"""Run the complete synthetic suite and changed-unit mutations in code copies."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parents[1]
HERE = Path(__file__).resolve().parent


def manifest():
    paths = [p for directory, pattern in [('tools','*.py'), ('tests','test_*.py')]
             for p in (ROOT/directory).glob(pattern)]
    paths += [HERE/name for name in ['SPEC.md','inputs.py','checks.py']]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    initial = manifest()
    mutations = [
        ('fixed_payload_offset', "offset=base+desc['relative_offset']", 'offset=base+88'),
        ('ignore_data_index', "name, index = channel['Name'], int(channel['DataIndex'])",
         "name, index = channel['Name'], names.index(channel['Name'])"),
        ('ignore_start_index', 'if start != ends[name]:', 'if False:'),
        ('halve_payload_sample_count', "n = desc['byte_length']//4", "n = desc['byte_length']//8"),
        ('equalize_channel_counts', 'arrays = {name: np.concatenate(pieces) for name, pieces in parts.items()}',
         'arrays = {name: np.concatenate(pieces)[:min(sum(len(v) for v in p) for p in parts.values())] for name, pieces in parts.items()}'),
        ('trim_zero_tail', 'arrays = {name: np.concatenate(pieces) for name, pieces in parts.items()}',
         "arrays = {name: np.trim_zeros(np.concatenate(pieces), 'b') for name, pieces in parts.items()}"),
        ('nan_to_zero', 'arrays = {name: np.concatenate(pieces) for name, pieces in parts.items()}',
         'arrays = {name: np.nan_to_num(np.concatenate(pieces)) for name, pieces in parts.items()}'),
        ('shared_nominal_rate', 'nominal = rows/rate', 'nominal = rows/1000'),
        ('compressed_missing_rows', 'nominal = rows/rate', 'nominal = (np.cumsum(np.isfinite(ts[:n]))-1)/rate'),
        ('ignore_nonzero_origin', 'ts, tq, categories, precision = numeric_tokens(time_tokens)',
         'ts, tq, categories, precision = numeric_tokens(time_tokens); ts = ts-ts[np.isfinite(ts)][0]'),
        ('double_signal_rounding_bound', 'yq[:n]/2+signal_eps', 'yq[:n]+signal_eps'),
        ('float32_cast_order', '(rows.astype(np.float32)/np.float32(rate)).astype(float)',
         '(rows/rate).astype(np.float32).astype(float)'),
        ('skip_descriptor_extent_guard', 'if length < 0 or length % 4 or relative < 32+8*count or relative+length > size:', 'if False:'),
    ]
    results = []
    for name, old, new in [('M0',None,None), *mutations]:
        with tempfile.TemporaryDirectory(prefix='asymmetry_export_synthetic_') as temp:
            work = Path(temp); (work/'tools').mkdir(); (work/'tests').mkdir()
            for folder, pattern in [('tools','*.py'), ('tests','test_*.py')]:
                for p in (ROOT/folder).glob(pattern):
                    shutil.copyfile(p, work/folder/p.name)
            for filename in ['candidate.py', 'repro_audit.py']:
                p = work/'tools'/filename
                p.write_text(p.read_text(encoding='utf-8').replace(
                    'REPO = Path(__file__).resolve().parents[3]', 'REPO = Path('+repr(str(REPO))+')'), encoding='utf-8')
            if old is not None:
                p = work/'tools/hpf_export.py'; text = p.read_text(encoding='utf-8')
                if text.count(old) != 1:
                    raise RuntimeError('Nonunique mutation: '+name)
                p.write_text(text.replace(old,new), encoding='utf-8')
            driver = """import unittest,json,sys
s=unittest.defaultTestLoader.discover('tests')
with open('synthetic_tests.txt','w',encoding='utf-8') as f:r=unittest.TextTestRunner(stream=f).run(s)
print(json.dumps({'run':r.testsRun,'failures':[t.id() for t,_ in r.failures],'errors':[t.id() for t,_ in r.errors],'skipped':len(r.skipped)}))
sys.exit(0 if r.wasSuccessful() else 1)
"""
            run = subprocess.run([sys.executable,'-B','-c',driver], cwd=work, capture_output=True, text=True)
            row = json.loads(run.stdout)
            row.update(name=name, exit_code=run.returncode,
                status='pass' if run.returncode == 0 else ('detected_assertion' if row['failures'] else 'error_only'))
            results.append(row)
            print(name, row['status'], 'assertions',len(row['failures']),'errors',len(row['errors']), flush=True)
    final = manifest()
    legacy = subprocess.run(['git','diff','--quiet','dbb7ba8','--',*[str((ROOT/'tools'/name).relative_to(REPO))
        for name in ['timing.py','cortex_timing.py','timing_probe.py','timing_evidence.py']]], cwd=REPO).returncode == 0
    valid = results[0]['exit_code'] == 0 and initial == final and legacy and all(
        r['failures'] and r['run'] == results[0]['run'] and r['exit_code'] != 0 for r in results[1:])
    (HERE/'CHECKS.json').write_text(json.dumps({'baseline': results[0], 'mutants': results[1:],
        'all_discriminated': valid, 'sources_stable_during_checks': initial == final,
        'timing_implementations_unchanged_from_dbb7ba8': legacy, 'sources': final,
        'note': 'Every mutant needs an assertion failure; test errors are separate. Previous 19-mutation evidence retained without rerunning unchanged computations.'}, indent=2)+'\n', encoding='utf-8')
    return 0 if valid else 1


if __name__ == '__main__':
    raise SystemExit(main())
