"""Scratch M0 and assertion-only mutation accounting; original source stays untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[2]


def run(command,cwd):
    p=subprocess.run([sys.executable,'-B',*command],cwd=cwd,capture_output=True,text=True,encoding='utf-8',errors='replace')
    log=p.stdout+p.stderr;ran=re.search(r'Ran (\d+) tests?',log)
    f=re.search(r'failures=(\d+)',log);e=re.search(r'errors=(\d+)',log)
    return dict(exit_code=p.returncode,tests=int(ran[1]) if ran else None,
        assertion_failures=int(f[1]) if f else 0,errors=int(e[1]) if e else (1 if ran is None else 0),log=log)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    out=a.output.resolve();out.mkdir(exist_ok=False)
    module=UNIT/'tools/motion_time_robustness_masks.py';original=module.read_bytes()
    production=original.decode('utf-8')
    old_pass='''    after_gap = raw.copy()
    for a,b,state in _runs(raw):
        if not state and a > 0 and b < len(s) and (b-a)/fs < gap-1e-12:
            after_gap[a:b] = True
    final = after_gap.copy()
    for a,b,state in _runs(after_gap):
        if state and (b-a)/fs < minimum-1e-12:
            final[a:b] = False'''
    reversed_pass='''    final = raw.copy()
    for a,b,state in _runs(raw):
        if state and (b-a)/fs < minimum-1e-12:
            final[a:b] = False
    after_gap = final.copy()
    for a,b,state in _runs(final):
        if not state and a > 0 and b < len(s) and (b-a)/fs < gap-1e-12:
            after_gap[a:b] = True
    final = after_gap.copy()'''
    mutations=[('threshold_equality','raw = s > threshold','raw = s >= threshold'),
        ('reversed_passes',old_pass,reversed_pass),
        ('minimum_equality','(b-a)/fs < minimum-1e-12','(b-a)/fs <= minimum+1e-12'),
        ('gap_equality','(b-a)/fs < gap-1e-12','(b-a)/fs <= gap+1e-12'),
        ('denominator','float((n-moving)/n)','float((n-moving)/(n+1))'),
        ('offset','raw_interval=[offset+a, offset+b]','raw_interval=[a, b]'),
        ('jaccard_union','union = int(np.count_nonzero(sa | sb))','union = int(np.count_nonzero(sa & sb))'),
        ('empty_jaccard','jaccard=None if union == 0','jaccard=1.0 if union == 0'),
        ('median_to_mean','np.median(speed[mask])','np.mean(speed[mask])'),
        ('merge_edge_gaps','a > 0 and b < len(s)','True'),
        ('split_hard_label',"else 'SPLIT_IN_B' if na == 1","else 'ONE_TO_ONE' if na == 1"),
        ('boundary_sign','(b0-a0)/fs','(a0-b0)/fs'),
        ('duration_sign','((b1-b0)-(a1-a0))/fs','((a1-a0)-(b1-b0))/fs'),
        ('graph_counts','counts[typ] += 1','counts[typ] += 0'),
        ('drop_overlap_edges','edges_by_a[i].append(edges[-1])',"edges_by_a[i] = edges_by_a[i] or [edges[-1]]"),
        ('exposure','exposure_s=n/fs','exposure_s=(n+1)/fs')]
    rows=[]
    with tempfile.TemporaryDirectory(prefix='robustness_masks_mutation_') as tmp:
        scratch=Path(tmp)/'unit'
        shutil.copytree(UNIT/'tools',scratch/'tools',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(HERE,scratch/'verification/motion_time_robustness/masks',ignore=shutil.ignore_patterns('__pycache__','evidence_*'))
        (scratch/'tests').mkdir();shutil.copyfile(UNIT/'tests/test_motion_time_robustness_masks.py',scratch/'tests/test_motion_time_robustness_masks.py')
        target=scratch/'tools/motion_time_robustness_masks.py'
        for label,old,new in [('M0','',''),*mutations]:
            assert not old or old in production,label
            target.write_text(production.replace(old,new) if old else production,encoding='utf-8',newline='\n')
            check=run(['verification/motion_time_robustness/masks/checks.py'],scratch)
            repo=run(['-m','unittest','discover','-s','tests','-p','test_motion_time_robustness_masks.py'],scratch)
            killed=check['assertion_failures']>0 and check['errors']==0 and repo['assertion_failures']>0 and repo['errors']==0
            rows.append(dict(mutant=label,checks=check,repository=repo,classification='baseline' if label=='M0' else 'assertion_killed' if killed else 'SURVIVED_OR_ERROR'))
    assert module.read_bytes()==original
    result=dict(source_sha256=hashlib.sha256(original).hexdigest(),
        checks_sha256=hashlib.sha256((HERE/'checks.py').read_bytes()).hexdigest(),
        wrapper_sha256=hashlib.sha256((UNIT/'tests/test_motion_time_robustness_masks.py').read_bytes()).hexdigest(),rows=rows,
        repository_suite_shares_checks=True,independent_numeric_oracles='scalar runs, statistics median, all-pairs overlap graph',
        mutation_scope='unit checks and direct repository wrapper; root integration tests must also run when available')
    with (out/'MUTATIONS.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False)
    assert rows[0]['checks']['exit_code']==rows[0]['repository']['exit_code']==0
    assert all(r['classification']=='assertion_killed' for r in rows[1:])
    print('PASS_MASKS_MUTATIONS',len(rows)-1)


if __name__=='__main__':main()
