"""New frozen M0/mutations; old evidence remains read-only. Errors never count as kills."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
MUTANTS={
 'hide_score_missingness':('performance_motion_report',"pd.to_numeric(sf[endpoint],errors='coerce').notna()","pd.Series(True,index=sf.index)"),
 'hide_SmallFlick_hit_coverage':('performance_motion_report',"available=endpoint!='hittcount' or task in ('LargeFlick','SmallFlick')","available=endpoint!='hittcount' or task == 'LargeFlick'"),
 'omit_SmallFlick_source':('performance_motion_sources',"if j['task'] in TASKS]","if j['task'] in TASKS and j['task'] != 'SmallFlick']"),
 'old_A1_family':('performance_motion','dict(A1=8, A2=12, B1=12, B2=18, B3=24)','dict(A1=6, A2=12, B1=12, B2=18, B3=24)'),
 'old_B3_family':('performance_motion','dict(A1=8, A2=12, B1=12, B2=18, B3=24)','dict(A1=8, A2=12, B1=12, B2=18, B3=18)'),
 'SmallFlick_hits_missing':('performance_repeatability',"task not in ('LargeFlick', 'SmallFlick')","task != 'LargeFlick'"),
 'three_task_panels':('performance_motion_report','figure.subplots(1, len(tasks), squeeze=False)','figure.subplots(1, 3, squeeze=False)'),
 'ignore_M4_residual':('performance_occlusion','or (ar < 0).any()','or False'),
 'fill_finger':('performance_occlusion','bad = ~np.isfinite(raw).all(axis=2)',"raw[residual[:,3] < 0,3] = 0.; residual[residual[:,3] < 0,3] = 0.\n    bad = ~np.isfinite(raw).all(axis=2)"),
 'allow_99_valid':('performance_occlusion','mask, minimum_valid=100)','mask, minimum_valid=99)'),
 'M2_zero_fill':('performance_occlusion','raw[:,1] = filled','raw[mask,1] = 0.'),
 'gap_offset_lost':('performance_occlusion','ranges = gap_ranges(mask, lo)','ranges = gap_ranges(mask, 0)'),
 'strict_prior_trial_type':('performance_motion_sources',"positive_trial(prior_angle['capture_trial']) != positive_trial(j['capture_trial'])","prior_angle['capture_trial'] != j['capture_trial']"),
 'wrong_repeat_ddof':('performance_repeatability','np.std(values, ddof=1)','np.std(values, ddof=0)'),
 'omit_CR1':('performance_motion','correction = len(levels)/(len(levels)-1) * (n-1)/(n-k)','correction = 1.')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--only',nargs='+',choices=list(MUTANTS));a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    modules={'performance_motion','performance_motion_run','performance_motion_sources','performance_motion_report',
             'performance_motion_validate','performance_repeatability','performance_occlusion','heading_duration','heading_analysis','angle_emg_score'}
    tests=[]
    for path in (UNIT/'tests').glob('test_*.py'):
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        imports={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}
        if imports & modules or path.name.startswith('test_performance'):tests.append(path.name)
    worker='''import io,json,sys,unittest
suite=unittest.TestSuite()
for name in sys.argv[1:]:suite.addTests(unittest.defaultTestLoader.discover('tests',pattern=name))
b=io.StringIO();r=unittest.TextTestRunner(stream=b,verbosity=1).run(suite)
print(json.dumps(dict(tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),skipped=len(r.skipped),output=b.getvalue())))
sys.exit(0 if r.wasSuccessful() else 1)
'''
    rows=[]
    with tempfile.TemporaryDirectory(prefix='four-tasks-frozen-') as name:
        frozen=Path(name)/'unit';frozen.mkdir()
        for d in ('tools','tests','verification'):
            shutil.copytree(UNIT/d,frozen/d,ignore=shutil.ignore_patterns('__pycache__','evidence_*'))
        hashes={p.relative_to(frozen).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                for d in ('tools','tests') for p in (frozen/d).glob('*.py')}
        selected={k:MUTANTS[k] for k in a.only} if a.only else MUTANTS
        for label,change in [('M0',None),*selected.items()]:
            with tempfile.TemporaryDirectory(prefix='four-tasks-mutant-') as scratch:
                target=Path(scratch)/'unit';shutil.copytree(frozen,target)
                if change:
                    module,before,after=change;path=target/'tools'/(module+'.py');text=path.read_text(encoding='utf-8')
                    assert text.count(before)==1,(label,'ANCHOR_NOT_UNIQUE')
                    path.write_text(text.replace(before,after,1),encoding='utf-8')
                run=subprocess.run([sys.executable,'-B','-c',worker,*sorted(tests)],cwd=target,capture_output=True,text=True)
                try:r=json.loads(run.stdout)
                except ValueError:r=dict(failures=0,errors=1,output=run.stdout+run.stderr)
                check=subprocess.run([sys.executable,'-B',str(target/'verification/performance_four_tasks/checks.py')],cwd=target,capture_output=True,text=True)
                independent=dict(exit_code=check.returncode,output=check.stdout,stderr=check.stderr,
                    failures=sum(x.startswith('FAIL ') for x in check.stdout.splitlines()),
                    errors=sum(x.startswith('ERROR ') for x in check.stdout.splitlines()))
                if check.returncode and not independent['failures'] and not independent['errors']:independent['errors']=1
                if label=='M0':baseline=dict(r)
                rows.append(dict(case=label,repo=dict(r,exit_code=run.returncode),checks=independent,
                    new_failures=r['failures']-baseline['failures'],new_errors=r['errors']-baseline['errors'],
                    killed_by_assertion=bool(change and r['failures']>baseline['failures'])))
                print('FOUR_TASK_SYNTHETIC_CASE '+label,flush=True)
    passed=rows[0]['repo']['exit_code']==0 and rows[0]['checks']['exit_code']==0 and all(r['killed_by_assertion'] for r in rows[1:])
    record=dict(passed=passed,tests=sorted(tests),source_hashes=hashes,cases=rows,
                errors_are_not_kills=True,source_contract_checks_share_synthetic_fixture=True,
                independent_oracles=['Horn quaternion','statsmodels OLS cluster','scipy paired t','hand SD/gaps/families'])
    (a.output/'CHECKS.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return 0 if passed else 1


if __name__=='__main__':raise SystemExit(main())
