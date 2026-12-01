"""Run M0 and assertion-based mutations in disposable copies; preserve prior evidence."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]; REPO=UNIT.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from official_reexport import file_hash


def sources():
    paths=[p for folder in ['tools','tests'] for p in (UNIT/folder).iterdir() if p.suffix in {'.py','.ps1','.cs'}]
    paths += [p for p in HERE.iterdir() if p.suffix=='.py' or p.name=='SPEC.md']
    return {str(p.relative_to(UNIT)):file_hash(p) for p in paths}


def main():
    initial=sources()
    mutations=[('ignore_hash','elif file_hash(path) != expected:','elif False:'),
        ('ignore_missing',"failures.append(dict(name=name, reason='missing'))",'pass'),
        ('ignore_path_syntax',"if relative.is_absolute() or relative.drive or '..' in relative.parts:",'if False:'),
        ('ignore_symlink','parent.is_symlink()','False'),
        ('nonzero_as_success','if code != 0:','if False:'),
        ('zero_as_failure','if code != 0:','if code is not None:'),
        ('live_as_exited',"if not record.get('has_exited'):",'if False:'),
        ('unlaunched_as_started',"if not record.get('launched'):",'if False:')]
    driver="""import unittest,json,runpy,sys
if sys.argv[1]=='repo': suite=unittest.defaultTestLoader.discover('tests')
else: suite=unittest.defaultTestLoader.loadTestsFromTestCase(runpy.run_path('verification/official_reexport/checks.py')['KnownAnswers'])
with open('test_output.txt','w',encoding='utf-8') as stream: r=unittest.TextTestRunner(stream=stream).run(suite)
print(json.dumps(dict(run=r.testsRun,failures=[t.id() for t,_ in r.failures],errors=[t.id() for t,_ in r.errors],skipped=len(r.skipped))))
sys.exit(0 if r.wasSuccessful() else 1)
"""
    results=[]
    for name,old,new in [('M0',None,None),*mutations]:
        with tempfile.TemporaryDirectory(prefix='official_reexport_synthetic_') as temp:
            work=Path(temp)
            for folder in ['tools','tests']:
                shutil.copytree(UNIT/folder,work/folder,ignore=shutil.ignore_patterns('__pycache__'))
            target=work/'verification/official_reexport'; target.mkdir(parents=True)
            shutil.copyfile(HERE/'checks.py',target/'checks.py')
            for filename in ['candidate.py','repro_audit.py']:
                path=work/'tools'/filename
                path.write_text(path.read_text(encoding='utf-8').replace('REPO = Path(__file__).resolve().parents[3]','REPO = Path('+repr(str(REPO))+')'),encoding='utf-8')
            if old:
                path=work/'tools/official_reexport.py'; text=path.read_text(encoding='utf-8')
                assert text.count(old)==1, name
                path.write_text(text.replace(old,new),encoding='utf-8')
            result=dict(name=name)
            for column in ['repo','known_answers']:
                run=subprocess.run([sys.executable,'-B','-c',driver,column],cwd=work,capture_output=True,text=True)
                result[column]=json.loads(run.stdout); result[column]['exit_code']=run.returncode
            results.append(result)
            print(name,'assertions',len(result['repo']['failures']),len(result['known_answers']['failures']),
                'errors',len(result['repo']['errors']),len(result['known_answers']['errors']),flush=True)
            if name=='M0' and any(result[c]['exit_code'] != 0 for c in ['repo','known_answers']):
                break
    stable=initial==sources()
    legacy=subprocess.run(['git','diff','--quiet','d3fc62b','--','LabProject/non2run/verification/native_origin',
        'LabProject/non2run/verification/clock_export','LabProject/non2run/verification/timing',
        'LabProject/non2run/verification/timing_cortex','LabProject/non2run/tools/timing.py',
        'LabProject/non2run/tools/cortex_timing.py','LabProject/non2run/tools/hpf_export.py'],cwd=REPO).returncode==0
    passed=stable and legacy and all(results[0][c]['exit_code']==0 for c in ['repo','known_answers']) and all(
        r['repo']['failures'] or r['known_answers']['failures'] for r in results[1:])
    (HERE/'CHECKS.json').write_text(json.dumps(dict(baseline=results[0],mutants=results[1:],sources=initial,
        sources_stable=stable,old_units_unchanged=legacy,all_discriminated=bool(passed)),indent=2)+'\n',encoding='utf-8')
    return 0 if passed else 1


if __name__=='__main__': raise SystemExit(main())
