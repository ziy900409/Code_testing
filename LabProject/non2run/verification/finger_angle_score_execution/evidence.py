"""New synthetic evidence only. Does not execute any old evidence generator."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,sha

ANGLE_MUTANTS=[
 ('fourth_ignored','v = filtered[:,3]-filtered[:,2]','v = filtered[:,2]-filtered[:,1]'),
 ('reverse_one_vector','u = filtered[:,1]-filtered[:,0]','u = filtered[:,0]-filtered[:,1]'),
 ('unfiltered','zero_phase(raw[:,marker,coordinate], sos, filter_config[\'padtype\'], filter_config[\'padlen\'])','raw[:,marker,coordinate]'),
 ('max_instead_mean','np.mean(angles)','np.max(angles)'),
 ('sample_instead_time_sd','np.std(angles,ddof=0)','np.std(angles,ddof=1)'),
 ('allow_role_swap','if tuple(roles) != ROLES:','if False:'),
 ('allow_cross_source','if not expected_source or list(source_ids) != [expected_source]*4:','if False:'),
 ('allow_index_mismatch','if samples.shape != points.shape[:2] or not np.array_equal(samples, np.repeat(np.arange(len(points))[:,None],4,axis=1)):','if False:'),
 ('pair_by_position','m = indexed[k]','m = motions[len(pairs)]'),
 ('ignore_instrument','if s[\'system\'] != m[\'system\'] or s[\'raw_task\'] != \'SamllFlick\':','if False:'),
 ('ignore_stage_conflict','if stage not in (None,\'\') and label(stage) != k[-1]:','if False:')]
STATS_MUTANTS=[
 ('pooled_instead_within','frame[\'theta_W\'] = frame.mean_angle-individual_mean','frame[\'theta_W\'] = frame.mean_angle-frame.mean_angle.mean()'),
 ('wrong_trial_mean','float(np.mean(vals))','float(np.sum(vals))'),
 ('narrow_ci','stats.norm.ppf(.975)','stats.norm.ppf(.95)'),
 ('omit_between','theta_B=frame.theta_B','theta_B=frame.theta_B*0'),
 ('ignore_nonconvergence','if not fit.converged:','if False:'),
 ('wrong_contrast_adjustment','min(1,6*test.pvalue)','min(1,test.pvalue)')]


def run_child(unit,kind,name):
    code = '''import io,json,sys,unittest,contextlib
from pathlib import Path
u=Path(sys.argv[1]);sys.path[:0]=[str(u/'tools'),str(u/'tests')]
log=io.StringIO()
with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
 if sys.argv[2]=='repo':
  suite=unittest.defaultTestLoader.discover(str(u/'tests'),pattern=sys.argv[3])
 else:
  import importlib.util
  path=u/'verification'/sys.argv[3]/'checks.py'
  spec=importlib.util.spec_from_file_location('new_checks',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);suite=m.suite()
 r=unittest.TextTestRunner(stream=log,verbosity=1).run(suite)
result=dict(run=r.testsRun,assertions=[t.id() for t,_ in r.failures],errors=[t.id() for t,_ in r.errors],skipped=[t.id() for t,_ in r.skipped],log=log.getvalue())
print(json.dumps(result));sys.exit(0 if r.wasSuccessful() else 1)
'''
    p=subprocess.run([sys.executable,'-B','-c',code,str(unit),kind,name],capture_output=True,text=True,encoding='utf-8')
    try:r=json.loads(p.stdout)
    except Exception:r=dict(run=0,assertions=[],errors=['HARNESS_CRASH'],log=p.stdout+p.stderr)
    r['exit_code']=p.returncode
    return r


def generate(output):
    scratch_root=UNIT/'.finger_verification_tmp';scratch_root.mkdir(exist_ok=True)
    records={}
    for module,unit_name,pattern,mutants in (
            ('finger_angle_score.py','finger_angle_score_execution','test_finger_angle*.py',ANGLE_MUTANTS),
            ('finger_angle_statistics.py','finger_angle_statistics','test_finger_angle*.py',STATS_MUTANTS)):
        with tempfile.TemporaryDirectory(dir=scratch_root) as tmp:
            copy=Path(tmp)/'non2run';copy.mkdir()
            for name in ('tools','tests'):
                shutil.copytree(UNIT/name,copy/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            for name in ('finger_angle_score_execution','finger_angle_statistics'):
                shutil.copytree(UNIT/'verification'/name,copy/'verification'/name,ignore=shutil.ignore_patterns('__pycache__','*.json','*.md'))
            target=copy/'tools'/module;original=target.read_text(encoding='utf-8')
            m0={kind:run_child(copy,kind,pattern if kind=='repo' else unit_name) for kind in ('repo','checks')}
            results=[]
            for name,before,after in mutants:
                if original.count(before)!=1 and name!='narrow_ci':raise AssertionError('Mutation location not unique: '+name)
                target.write_text(original.replace(before,after),encoding='utf-8',newline='\n')
                outputs={kind:run_child(copy,kind,pattern if kind=='repo' else unit_name) for kind in ('repo','checks')}
                for kind,r in outputs.items():
                    r['new_assertions']=sorted(set(r['assertions'])-set(m0[kind]['assertions']))
                    r['new_errors']=sorted(set(r['errors'])-set(m0[kind]['errors']))
                killed=any(r['new_assertions'] and not r['new_errors'] and r['exit_code']==1 for r in outputs.values())
                results.append(dict(name=name,repo=outputs['repo'],checks=outputs['checks'],assertion_discriminated=bool(killed)))
                target.write_text(original,encoding='utf-8',newline='\n')
                print('SYNTHETIC_MUTATION_CHECKPOINT',flush=True)
            records[unit_name]=dict(M0=m0,mutants=results,all_discriminated=all(r['assertion_discriminated'] for r in results),
                crash_is_kill=False,M0_reds_subtracted=True)
    sources={p.relative_to(UNIT).as_posix():sha(p) for p in (UNIT/'tools').glob('finger_angle*.py')}
    sources.update({p.relative_to(UNIT).as_posix():sha(p) for p in (UNIT/'tests').glob('test_finger_angle*.py')})
    records['sources']=sources
    records['all_discriminated']=all(r['all_discriminated'] and all(not c['assertions'] and not c['errors'] and c['exit_code']==0 for c in r['M0'].values())
                                       for k,r in records.items() if k!='sources')
    records['prior_acceptance_sha256']=sha(HERE/'ACCEPTANCE.json')
    dump(output,records)
    print('NEW_SYNTHETIC_ACCEPTANCE_SAVED')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    generate(p.parse_args().output)
