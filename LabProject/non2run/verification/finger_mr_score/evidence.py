"""MR-only M0/mutations; old scientific evidence files never regenerated."""
import ast
from pathlib import Path
import shutil
import sys
import tempfile

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path[:0]=[str(UNIT/'tools'),str(UNIT/'verification/finger_angle_score_execution')]
from evidence import run_child
from reproduction_io import dump,sha,load

MUTANTS=[
 ('finger_mr_angle.py','fourth_ignored','v = filtered[:,3]-filtered[:,2]','v = filtered[:,2]-filtered[:,1]'),
 ('finger_mr_angle.py','wrong_native_ring',"NATIVE = ('RMD1', 'RMD2', 'RRG1', 'RRG2')","NATIVE = ('RMD1', 'RMD2', 'RRD1', 'RRD2')"),
 ('finger_mr_angle.py','old_IM_definition',"ROLES = ('R.M.Finger1', 'R.M.Finger2', 'R.R.Finger1', 'R.R.Finger2')","ROLES = ('R.I.Finger1', 'R.I.Finger2', 'R.M.Finger1', 'R.M.Finger2')"),
 ('finger_mr_angle.py','reverse_segment','u = filtered[:,1]-filtered[:,0]','u = filtered[:,0]-filtered[:,1]'),
 ('finger_mr_angle.py','maximum','np.mean(angles)','np.max(angles)'),
 ('finger_mr_angle.py','no_filter',"zero_phase(raw[:,marker,coordinate], sos, filter_config['padtype'], filter_config['padlen'])",'raw[:,marker,coordinate]'),
 ('finger_mr_angle.py','allow_role_swap','if tuple(roles) != ROLES:','if False:'),
 ('finger_mr_cohort.py','omit_all_missing_people',"people=sorted({r['subject'] for r in selected})","people=sorted({r['subject'] for r in valid})"),
 ('finger_mr_cohort.py','allow_missing_condition','if present[s]==set(CONDITIONS)','if present[s]'),
 ('finger_mr_cohort.py','include_missing_score',"valid=[r for r in metrics if r['score_status']=='VALID']",'valid=list(metrics)'),
 ('finger_mr_plot_stats.py','negative_x_inverted','np.abs(x)','x'),
 ('finger_mr_plot_stats.py','ignore_family','norm.ppf(1-.05/(2*family))','norm.ppf(.975)'),
 ('finger_mr_plot_stats.py','wrong_beta','prediction=beta*x','prediction=beta+x')]


def main():
    with tempfile.TemporaryDirectory(prefix='.mr_evidence_',dir=UNIT) as tmp:
        copy=Path(tmp)/'non2run';copy.mkdir()
        for folder in ('tools','tests'):
            shutil.copytree(UNIT/folder,copy/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(HERE,copy/'verification/finger_mr_score',ignore=shutil.ignore_patterns('*.json','*.md','__pycache__'))
        m0={k:run_child(copy,k,'test_finger_mr*.py' if k=='repo' else 'finger_mr_score') for k in ('repo','checks')}
        results=[]
        for module,name,before,after in MUTANTS:
            target=copy/'tools'/module;original=target.read_text(encoding='utf-8');assert original.count(before)==1,name
            target.write_text(original.replace(before,after),encoding='utf-8',newline='\n')
            outputs={k:run_child(copy,k,'test_finger_mr*.py' if k=='repo' else 'finger_mr_score') for k in ('repo','checks')}
            for k,r in outputs.items():
                r['new_assertions']=sorted(set(r['assertions'])-set(m0[k]['assertions']))
                r['new_errors']=sorted(set(r['errors'])-set(m0[k]['errors']))
            killed=any(r['new_assertions'] and not r['new_errors'] and r['exit_code']==1 for r in outputs.values())
            results.append(dict(module=module,name=name,repo=outputs['repo'],checks=outputs['checks'],assertion_discriminated=bool(killed)))
            target.write_text(original,encoding='utf-8',newline='\n');print('MR_SYNTHETIC_MUTATION_CHECKPOINT',flush=True)
    sources={p.relative_to(UNIT).as_posix():sha(p) for p in (UNIT/'tools').glob('finger_mr*.py')}
    sources.update({p.relative_to(UNIT).as_posix():sha(p) for p in (UNIT/'tests').glob('test_finger_mr*.py')})
    sources['verification/finger_mr_score/SPEC.md']=sha(HERE/'SPEC.md')
    value=dict(M0=m0,mutants=results,sources=sources,M0_reds_subtracted=True,crash_is_kill=False,
       all_discriminated=all(r['exit_code']==0 for r in m0.values()) and all(r['assertion_discriminated'] for r in results))
    dump(HERE/'ACCEPTANCE.json',value)
    regression=run_child(UNIT,'repo','test*.py');dump(HERE/'REGRESSION.json',regression)
    print('MR_ACCEPTANCE_SAVED' if value['all_discriminated'] and regression['exit_code']==0 else 'MR_ACCEPTANCE_FAILED')


if __name__=='__main__':main()
