"""Execute synthetic regression suite and mutations in disposable code copies."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT.parents[1]


def main():
    mutations=[
        ('last_frame_linspace','timing.py','return self.t0 + np.arange(self.count) / self.rate',
         'return self.t0 + np.linspace(0, (self.first+self.count-1)/self.rate, self.count)'),
        ('fixed_180_hz','candidate.py',"(rotations, sample_rate, place='joint', unit='rad')",
         "(rotations, 180, place='joint', unit='rad')"),
        ('fixed_ten_ratio','timing.py','fractional = (mapped-emg.t0)*emg.rate',
         'fractional = elo + np.arange(mhi-mlo)*10.0'),
        ('ignore_event_offset','timing.py','offset = emg_event_s - motion_event_s','offset = 0.0'),
        ('include_right_endpoint','timing.py','lo, hi = _ceil_sample(left), _ceil_sample(right)',
         'lo, hi = _ceil_sample(left), min(axis.count, _ceil_sample(right)+1)'),
        ('allow_negative_slice','timing.py','if left < -1e-8 or right > axis.count + 1e-8:',
         'if right > axis.count + 1e-8:'),
        ('resampling_wrong_clock','timing.py','result_axis = SampleAxis(actual, len(output), t0=axis.t0)',
         'result_axis = SampleAxis(axis.rate, len(output), t0=axis.t0)'),
        ('resampling_lost_origin','timing.py','result_axis = SampleAxis(actual, len(output), t0=axis.t0)',
         'result_axis = SampleAxis(actual, len(output), t0=0)'),
        ('floating_stop_time','candidate.py',"ast.parse('np.arange(DataL) / smprate', mode='eval').body",
         "ast.parse('np.arange(0, DataL / smprate, 1 / smprate)', mode='eval').body")]
    results=[]
    for name,filename,old,new in [('M0',None,None,None),*mutations]:
        with tempfile.TemporaryDirectory(prefix='asymmetry_synthetic_') as temp:
            work=Path(temp);(work/'tools').mkdir();(work/'tests').mkdir()
            for source in (ROOT/'tools').glob('*.py'):shutil.copyfile(source,work/'tools'/source.name)
            for source in (ROOT/'tests').glob('test_*.py'):shutil.copyfile(source,work/'tests'/source.name)
            # Keep local read-only Git provenance available in the disposable copy.
            candidate=work/'tools'/'candidate.py'
            text=candidate.read_text(encoding='utf-8').replace('REPO = Path(__file__).resolve().parents[3]',
                                                            'REPO = Path('+repr(str(REPO))+')')
            candidate.write_text(text,encoding='utf-8')
            audit=work/'tools'/'repro_audit.py'
            text=audit.read_text(encoding='utf-8').replace('REPO = Path(__file__).resolve().parents[3]',
                                                        'REPO = Path('+repr(str(REPO))+')')
            audit.write_text(text,encoding='utf-8')
            if filename:
                target=work/'tools'/filename;text=target.read_text(encoding='utf-8')
                if text.count(old)!=1:raise RuntimeError('Mutation target not unique: '+name)
                target.write_text(text.replace(old,new),encoding='utf-8')
            # JSON result prevents treating a crashing test loader as a killed mutant.
            driver="""import unittest,json,sys
s=unittest.defaultTestLoader.discover('tests')
r=unittest.TextTestRunner(stream=open('unittest_synthetic.txt','w',encoding='utf-8')).run(s)
print(json.dumps({'run':r.testsRun,'failures':[t.id() for t,_ in r.failures],'errors':[t.id() for t,_ in r.errors],'skipped':len(r.skipped)}))
sys.exit(0 if r.wasSuccessful() else 1)
"""
            run=subprocess.run([sys.executable,'-B','-c',driver],cwd=work,capture_output=True,text=True)
            if not run.stdout.strip():raise RuntimeError('Mutation runner failed: '+name)
            result=json.loads(run.stdout.strip());result.update(name=name,exit_code=run.returncode)
            result['status']='pass' if run.returncode==0 else ('detected_assertion' if result['failures'] else 'detected_error_only')
            results.append(result)
            print(name,result['status'],'assertions',len(result['failures']),'errors',len(result['errors']))
    baseline=results[0]
    valid=baseline['exit_code']==0 and all(r['exit_code']!=0 and r['run']==baseline['run']
        and r['failures'] and not r['errors'] for r in results[1:])
    result={'baseline':baseline,'mutants':results[1:],'all_discriminated':valid,
            'note':'Failures and test errors are separate. Error-only rejection is not an assertion pass.',
            'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for folder,glob in [('tools','*.py'),('tests','test_*.py')] for p in (ROOT/folder).glob(glob)}}
    (ROOT/'verification/timing/CHECKS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return 0 if valid else 1


if __name__=='__main__':raise SystemExit(main())
