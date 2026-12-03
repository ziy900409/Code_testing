"""M0 and independent analytic tests in scratch copies; only synthetic evidence."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

UNIT=Path(__file__).resolve().parents[2]
MUTANTS={
    'stage_one_based':('(start_1based-1)/motion_rate','start_1based/motion_rate'),
    'trigger_sign':('/motion_rate-trigger_index/analog_rate','/motion_rate+trigger_index/analog_rate'),
    'c3d_offset_sign':('(raw-offset)*scale*general','(raw+offset)*scale*general'),
    'rectified_mean_as_rms':('rms=float(np.sqrt(np.mean(y*y)))','rms=float(np.mean(abs(y)))'),
    'mvc_missing_percent':('return 100*value/denominator','return value/denominator'),
}


def main():
    evidence=[]
    with tempfile.TemporaryDirectory(prefix='emg_synthetic_') as tmp:
        root=Path(tmp); shutil.copytree(UNIT/'tools',root/'tools',ignore=shutil.ignore_patterns('__pycache__'))
        (root/'tests').mkdir(); shutil.copyfile(UNIT/'tests/test_emg_cohort.py',root/'tests/test_emg_cohort.py')
        target=root/'tools/emg_cohort.py'; original=target.read_text(encoding='utf-8')
        for name,replacement in [('M0',None),*MUTANTS.items()]:
            text=original
            if replacement:
                before,after=replacement
                if before not in text: raise RuntimeError('MUTATION_ANCHOR_MISSING')
                text=text.replace(before,after,1)
            target.write_text(text,encoding='utf-8')
            r=subprocess.run([sys.executable,'-u','-B',str(root/'tests/test_emg_cohort.py')],capture_output=True,text=True)
            output=r.stdout+r.stderr
            failure=re.search(r'failures=(\d+)',output); error=re.search(r'errors=(\d+)',output)
            count=re.search(r'Ran (\d+) tests',output)
            row=dict(case=name,tests=int(count[1]) if count else None,exit_code=r.returncode,
                assertion_failures=int(failure[1]) if failure else 0,errors=int(error[1]) if error else 0)
            row['accepted']=r.returncode==0 if name=='M0' else row['assertion_failures']>0 and row['errors']==0
            evidence.append(row); print(json.dumps(row),flush=True)
    p=Path(__file__).with_name('CHECKS.json'); p.write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    return 0 if all(x['accepted'] for x in evidence) else 1


if __name__=='__main__':sys.exit(main())
