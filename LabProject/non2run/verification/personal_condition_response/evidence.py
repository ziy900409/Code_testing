"""Generate synthetic M0/mutation evidence only into a new directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    source=(UNIT/'tools/personal_condition_response.py').read_text(encoding='utf-8')
    mutants={
        'reverse_motion':("b['mean_motion'] - c['mean_motion']","c['mean_motion'] - b['mean_motion']"),
        'reverse_score':("b['mean_Score'] - c['mean_Score']","c['mean_Score'] - b['mean_Score']"),
        'trial_weighted_people':("stats([p['delta_Score'] for p in selected])['mean']","stats([p['delta_Score'] for p in selected for _ in range(p['n_B'])])['mean']"),
        'separate_score_set':("sy = stats([r['Score'] for r in raw])","sy = stats([r['recording']['Score'] for r in part if r['recording']['subject']==person and r['recording']['condition']==condition and finite(r['recording'].get('Score'))])"),
        'global_heading_gate':("why = list(item['source_reasons'])","why = list(item['source_reasons']); why += ['GLOBAL_HEADING_GATE'] if not finite(row.get('heading_area')) else []"),
        'cross_condition_capture_pair':("if not why: valid.append(item)","if not why and any(z['recording']['condition'] != row['condition'] and z['recording']['subject']==row['subject'] and z['recording']['capture_trial']==row['capture_trial'] for z in part): valid.append(item)"),
        'drop_duplicate_gate':("if count[fn(row)] > 1 and", "if False and count[fn(row)] > 1 and"),
        'drop_source_window_gate':("if any(row.get(k) != job.get(k) for k in fields):","if False and any(row.get(k) != job.get(k) for k in fields):"),
        'complete_means_one':("complete=sx['n'] == expected[task]","complete=sx['n'] >= 1"),
        'population_sd':('np.std(values, ddof=1)','np.std(values, ddof=0)'),
        'singleton_sd_zero':("if len(values) >= 2 else None","if len(values) >= 2 else 0."),
    }
    results=[]
    with tempfile.TemporaryDirectory(prefix='personal_response_synthetic_') as tmp:
        scratch=Path(tmp)/'unit'
        for folder in ('tools','tests','verification/personal_condition_response'):(scratch/folder).mkdir(parents=True)
        for relative in ('tools/personal_condition_response.py','tools/personal_condition_oracle.py','tools/reproduction_io.py',
                         'tests/test_personal_condition_response.py','verification/personal_condition_response/inputs.py',
                         'verification/personal_condition_response/checks.py'):
            shutil.copyfile(UNIT/relative,scratch/relative)
        for name,change in [('M0',None),*mutants.items()]:
            code=source
            if change:
                assert change[0] in source, name
                code=source.replace(*change)
            (scratch/'tools/personal_condition_response.py').write_text(code,encoding='utf-8')
            runner="import json,sys,unittest;sys.path.insert(0,'tests');s=unittest.defaultTestLoader.discover('tests');r=unittest.TestResult();s.run(r);print(json.dumps(dict(tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),failed=[t.id() for t,_ in r.failures],error_tests=[t.id() for t,_ in r.errors])));sys.exit(not r.wasSuccessful())"
            run=subprocess.run([sys.executable,'-B','-c',runner],cwd=scratch,capture_output=True,text=True)
            item=json.loads(run.stdout);item.update(name=name,exit=run.returncode)
            item['killed']=name!='M0' and item['failures']>0 and item['errors']==0
            results.append(item)
    record=dict(passed=results[0]['exit']==0 and all(r['killed'] for r in results[1:]),
                scope='New module importers only; no prior test imports this new module',results=results,
                source_hashes={p.relative_to(UNIT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [*(UNIT/'tools').glob('personal_condition*.py'),UNIT/'tests/test_personal_condition_response.py']})
    (a.output/'CHECKS.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record,indent=2))
    return int(not record['passed'])


if __name__=='__main__':raise SystemExit(main())
