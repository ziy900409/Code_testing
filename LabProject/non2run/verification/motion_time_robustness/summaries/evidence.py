"""Scratch M0/mutations of this pure unit; preserve source and prior evidence bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[2]


def run(command, cwd):
    p=subprocess.run([sys.executable,'-B',*command],cwd=cwd,capture_output=True,text=True,encoding='utf-8',errors='replace')
    log=p.stdout+p.stderr;ran=re.search(r'Ran (\d+) tests?',log)
    failure=re.search(r'failures=(\d+)',log);error=re.search(r'errors=(\d+)',log)
    return dict(exit_code=p.returncode,tests=int(ran[1]) if ran else None,
        assertion_failures=int(failure[1]) if failure else 0,
        errors=int(error[1]) if error else 1 if not ran else 0,log=log)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);out=ap.parse_args().output
    out.mkdir(exist_ok=False)
    module=UNIT/'tools/motion_time_robustness_summaries.py';original=module.read_bytes()
    changes=[
        ('open_band','(s >= lower) & (s <= upper)','(s > lower) & (s < upper)'),
        ('near_denominator','near_fraction=count/n if n else None','near_fraction=count/(n+1) if n else None'),
        ('equal_threshold','s == threshold','s >= threshold'),
        ('sd_ddof','np.std(values, ddof=1)','np.std(values, ddof=0)'),
        ('single_sd_zero','sample_sd=float(np.std(values, ddof=1)) if n >= 2 else None','sample_sd=float(np.std(values, ddof=1)) if n >= 2 else 0.'),
        ('mean_to_median','np.mean(values)','np.median(values)'),
        ('common_ids_reporting','recording_ids=list(selected)','recording_ids=list(jobs)'),
        ('missing_value_zero',"value = row.get(metric)","value = row.get(metric) or 0."),
        ('omit_condition',"('subject', 'task', 'condition', 'system')","('subject', 'task', 'system')"),
        ('pairs_independent','pairs_are_independent_samples=False','pairs_are_independent_samples=True'),
        ('pair_count_as_n','n = len(values)','n = len(values)*(len(values)-1)//2'),
        ('hide_reversal',"else:status = 'ORDER_REVERSED'","else:status = 'ORDER_PRESERVED'"),
        ('missing_as_tie',"status = 'NOT_ESTIMABLE'","status = 'TIE_BOTH'"),
        ('ignore_global_mask','local = mask[a:b]','local = np.zeros(b-a, bool)'),
        ('ceil_bins','a = k*n//num_bins;b = (k+1)*n//num_bins','a = math.ceil(k*n/num_bins);b = math.ceil((k+1)*n/num_bins)'),
        ('offset','[offset+a, offset+b]','[a, b]'),
        ('low_time_fs','low_time_s=low/fs','low_time_s=low/(fs*2)'),
        ('bin_median_mean','np.median(selected)','np.mean(selected)'),
        ('empty_bin_zero','low_speed_fraction=low/count if count else None','low_speed_fraction=low/count if count else 0.'),
    ]
    rows=[]
    with tempfile.TemporaryDirectory(prefix='robustness_summary_mutants_') as tmp:
        scratch=Path(tmp)/'unit';(scratch/'tools').mkdir(parents=True);(scratch/'tests').mkdir()
        shutil.copytree(HERE,scratch/'verification/motion_time_robustness/summaries',ignore=shutil.ignore_patterns('evidence_*','__pycache__'))
        shutil.copyfile(UNIT/'tests/test_motion_time_robustness_summaries.py',scratch/'tests/test_motion_time_robustness_summaries.py')
        for label,old,new in [('M0','',''),*changes]:
            text=original.decode('utf-8');assert not old or old in text,label
            (scratch/'tools/motion_time_robustness_summaries.py').write_text(text.replace(old,new) if old else text,encoding='utf-8',newline='\n')
            checks=run(['verification/motion_time_robustness/summaries/checks.py'],scratch)
            repo=run(['-m','unittest','discover','-s','tests','-p','test_motion_time_robustness_summaries.py'],scratch)
            classification='baseline' if label=='M0' else 'assertion_killed' if checks['assertion_failures']>0 and checks['errors']==0 and repo['assertion_failures']>0 and repo['errors']==0 else 'SURVIVED_OR_ERROR'
            rows.append(dict(mutant=label,checks=checks,repository=repo,classification=classification))
            print(label,classification,flush=True)
    assert module.read_bytes()==original
    result=dict(source_sha256=hashlib.sha256(original).hexdigest(),rows=rows,
        shared_repo_acceptance_cases=True,related_repo_files=['test_motion_time_robustness_summaries.py'])
    with (out/'MUTATIONS.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2)
    assert rows[0]['checks']['exit_code']==rows[0]['repository']['exit_code']==0
    assert all(r['classification']=='assertion_killed' for r in rows[1:])
    with (out/'run.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(dict(status='PASS_SUMMARIES_SYNTHETIC_ENGINEERING',checks=rows[0]['checks']['tests'],mutants=len(changes),source_sha256=result['source_sha256'],method_status='PROVISIONAL'),f,indent=2)


if __name__=='__main__':main()
