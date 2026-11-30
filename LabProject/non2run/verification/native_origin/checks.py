"""Synthetic known answers and mutations in isolated source copies."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT/'tools'))
sys.path.insert(0, str(ROOT/'tests'))
from native_origin import locate_sample, scan_storage, token_kind, runs
from test_hpf_export import synthetic_hpf


class KnownAnswerChecks(unittest.TestCase):
    def test_hand_calculated_address(self):
        spans = [dict(start=0,stop=2,payload_offset=96,chunk_offset=0,descriptor_offset=40),
                 dict(start=2,stop=5,payload_offset=512,chunk_offset=400,descriptor_offset=440)]
        self.assertEqual(locate_sample(spans,3), dict(sample_index=3,local_index=1,byte_offset=516,chunk_offset=400,descriptor_offset=440))

    def test_zero_is_finite_and_blank_is_missing(self):
        self.assertEqual(token_kind('0'), 'finite')
        self.assertEqual(token_kind(''), 'blank')
        self.assertEqual(runs([False,True,True,False,True]), [[1,3],[4,5]])

    def test_descriptor_answer(self):
        m = scan_storage(synthetic_hpf())
        a = m['spans']['synthetic_a EMG']
        self.assertEqual(a[0]['payload_offset']-a[0]['chunk_offset'], 144)
        self.assertEqual(a[0]['byte_length'], 8)
        self.assertEqual(a[1]['start'], 2)


def sources():
    paths = [p for folder in ['tools','tests'] for p in (ROOT/folder).iterdir() if p.suffix in {'.py','.ps1','.cs'}]
    paths += [HERE/'SPEC.md',HERE/'checks.py',HERE/'inputs.py']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    initial = sources()
    mutations = [
        ('ignore_DataIndex', "index = int(ch['DataIndex'])", "index = names.index(ch['Name'])"),
        ('fixed_payload_offset', 'payload_offset=base+relative', 'payload_offset=base+96'),
        ('ignore_start_guard', 'if first != expected:', 'if False:'),
        ('compressed_local_index', "local = row-span['start']", 'local = row'),
        ('double_byte_stride', "offset = span['payload_offset']+4*local", "offset = span['payload_offset']+8*local"),
        ('lose_negative_zero', 'native_hex=sample.hex()', "native_hex=('00000000' if value == 0 else sample.hex())"),
        ('trim_native_tail', "values[name] = np.frombuffer(raw, dtype='<f4')", "values[name] = np.trim_zeros(np.frombuffer(raw, dtype='<f4'), 'b')"),
        ('blank_becomes_finite', "return 'blank'", "return 'finite'"),
        ('compress_missing_rows', "missing[name].append(kind != 'finite')", "missing[name].extend([] if kind != 'finite' else [False])"),
        ('wrong_csv_line', 'csv_line=row+2, time_raw=', 'csv_line=row+1, time_raw='),
        ('skip_extent_guard', 'if relative < 32+8*count or length < 0 or length % 4 or relative+length > size:', 'if False:'),
        ('wrong_block_intersection', "rows=[max(a,s['start']), min(b,s['stop'])]", "rows=[max(a,s['start']), min(b,s['stop'])-1]"),
    ]
    results = []
    driver = """import unittest,json,runpy,sys
if sys.argv[1]=='repo': s=unittest.defaultTestLoader.discover('tests')
else: s=unittest.defaultTestLoader.loadTestsFromTestCase(runpy.run_path('verification/native_origin/checks.py')['KnownAnswerChecks'])
with open('test_output.txt','w',encoding='utf-8') as f:r=unittest.TextTestRunner(stream=f).run(s)
print(json.dumps(dict(run=r.testsRun,failures=[t.id() for t,_ in r.failures],errors=[t.id() for t,_ in r.errors],skipped=len(r.skipped))))
sys.exit(0 if r.wasSuccessful() else 1)
"""
    for name,old,new in [('M0',None,None),*mutations]:
        with tempfile.TemporaryDirectory(prefix='native_origin_synthetic_') as temp:
            work = Path(temp)
            for folder in ['tools','tests']:
                (work/folder).mkdir()
                for p in (ROOT/folder).glob('*.py'): shutil.copyfile(p,work/folder/p.name)
            target = work/'verification/native_origin'; target.mkdir(parents=True)
            shutil.copyfile(HERE/'checks.py',target/'checks.py')
            for filename in ['candidate.py','repro_audit.py']:
                p = work/'tools'/filename
                p.write_text(p.read_text(encoding='utf-8').replace('REPO = Path(__file__).resolve().parents[3]', 'REPO = Path('+repr(str(REPO))+')'),encoding='utf-8')
            if old:
                p = work/'tools/native_origin.py'; text = p.read_text(encoding='utf-8')
                if text.count(old) != 1: raise RuntimeError('Nonunique mutant '+name)
                p.write_text(text.replace(old,new),encoding='utf-8')
            row = dict(name=name)
            for column in ['repo','known_answers']:
                run = subprocess.run([sys.executable,'-B','-c',driver,column],cwd=work,capture_output=True,text=True)
                outcome = json.loads(run.stdout)
                outcome['exit_code'] = run.returncode
                row[column] = outcome
            results.append(row)
            print(name, 'repo assertions',len(row['repo']['failures']), 'known-answer assertions',len(row['known_answers']['failures']),
                  'errors',len(row['repo']['errors'])+len(row['known_answers']['errors']),flush=True)
    stable = initial == sources()
    timing_unchanged = subprocess.run(['git','diff','--quiet','766e22c','--',
        'LabProject/non2run/tools/timing.py','LabProject/non2run/tools/cortex_timing.py',
        'LabProject/non2run/tools/timing_probe.py','LabProject/non2run/tools/timing_evidence.py',
        'LabProject/non2run/tools/hpf_export.py','LabProject/non2run/verification/clock_export',
        'LabProject/non2run/verification/timing','LabProject/non2run/verification/timing_cortex'],cwd=REPO).returncode == 0
    good = stable and timing_unchanged and all(results[0][c]['exit_code'] == 0 for c in ['repo','known_answers']) and all(
        r['repo']['failures'] or r['known_answers']['failures'] for r in results[1:])
    dump = dict(baseline=results[0],mutants=results[1:],sources=initial,sources_stable=stable,
                old_units_unchanged=timing_unchanged,all_discriminated=bool(good))
    (HERE/'CHECKS.json').write_text(json.dumps(dump,indent=2)+'\n',encoding='utf-8')
    return 0 if good else 1


if __name__ == '__main__':
    raise SystemExit(main())
