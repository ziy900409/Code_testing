"""Synthetic engineering aggregation; method validity remains provisional."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from reproduction_io import dump,load,sha,seal,new_archive
from motion_time_robustness_io import UNIT,HERE


def checked_run(command,cwd):
    p=subprocess.run([sys.executable,'-B',*command],cwd=cwd,capture_output=True,text=True)
    log=p.stdout+p.stderr
    found=re.search(r'Ran (\d+) tests?',log)
    failures=re.search(r'failures=(\d+)',log);errors=re.search(r'errors=(\d+)',log)
    return dict(tests=int(found.group(1)) if found else 0,
        assertion_failures=int(failures.group(1)) if failures else 0,
        errors=int(errors.group(1)) if errors else (0 if found else 1),exit_code=p.returncode,log=log)


def acceptable(result,mutant=False):
    return (result['tests']>0 and result['errors']==0 and
        ((result['exit_code']==1 and result['assertion_failures']>0) if mutant else
         (result['exit_code']==0 and result['assertion_failures']==0)))


def unit_evidence(name):
    p=HERE/name/'evidence_02/mutations.json';e=load(p)
    code=UNIT/'tools'/('motion_time_robustness_'+name+'.py')
    if e['source_sha256']!=sha(code):raise ValueError('UNIT_SOURCE_CHANGED:'+name)
    rows=e['rows']
    if not rows or rows[0]['mutant']!='M0':raise ValueError('UNIT_M0_ABSENT:'+name)
    for r in rows:
        for column in ('checks','repository'):
            if not acceptable(r[column],r['mutant']!='M0'):raise ValueError('UNIT_EVIDENCE_NOT_PASS:'+name+':'+r['mutant'])
    fresh={
        'checks':checked_run([str(HERE/name/'checks.py')],UNIT),
        'repository':checked_run(['-m','unittest','discover','-s','tests','-p','test_motion_time_robustness_'+name+'.py'],UNIT)}
    if not all(acceptable(r) for r in fresh.values()):raise ValueError('FRESH_UNIT_CHECK_NOT_PASS:'+name)
    return dict(status='PASS_CURRENT_SOURCE_AND_FRESH_CHECKS',source_sha256=sha(code),
        evidence_path=p.relative_to(UNIT).as_posix(),evidence_sha256=sha(p),
        reused_mutants=len(rows)-1,reuse='IMMUTABLE_PRIOR_MUTATIONS_IDENTICAL_PRODUCTION_SHA',fresh=fresh)


def source_manifest():
    paths=set(UNIT.glob('tools/motion_time_robustness*.py'))
    paths.update(UNIT.glob('tests/test_motion_time_robustness*.py'))
    # Text and executable fixtures only: generated JSON/evidence cannot hash itself.
    for p in HERE.rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.py','.md') and not any(x.startswith(('evidence_','pipeline_')) for x in p.relative_to(HERE).parts):paths.add(p)
    paths.update(HERE/n for n in ('analysis_config.json','PARAMETERS_PROPOSAL.json','BASELINE.json'))
    # Existing shared computational and archive helpers are also frozen dependencies.
    paths.update(UNIT/'tools'/n for n in ('reproduction_io.py','motion_time_structure.py','performance_motion_sources.py'))
    return {p.relative_to(UNIT).as_posix():sha(p) for p in sorted(paths) if p.is_file()}


def root_mutations():
    replacements={
        'seal_gate':[("verify_archive(p,ref['seal_sha256'])","verify_archive(p)")],
        'cached_offset':[("return s,fs,lo","return s,fs,0")],
        'pack_length':[("n=np.array(n),fs=np.array(fs)","n=np.array(len(packed[0])*8),fs=np.array(fs)")],
        'score_gate':[("c['judgement']['score_gate']!='CLOSED_METHOD_ROBUSTNESS_ONLY'","False"),
            ("proposal['input_policy']['source_roles']=c['input_policy']['source_roles']","proposal['input_policy']['source_roles']=c['input_policy']['source_roles']\n    proposal['judgement']['score_gate']=c['judgement']['score_gate']")],
        'freeze_tests_omitted':[("('tools','tests','verification')","('tools','verification')")],
        'consumed_unique':[("if set(roles)!=set(required) or len(roles)!=len(rows):raise ValueError('MISSING_OR_DUPLICATE_CONSUMED_REFERENCE_ROLE')",
            "if set(roles)!=set(required):raise ValueError('MISSING_OR_DUPLICATE_CONSUMED_REFERENCE_ROLE')")],
        'copy_retired_source':[("shutil.ignore_patterns('__pycache__','evidence_*_source')",
            "shutil.ignore_patterns('__pycache__')")],
    }
    rows=[]
    with tempfile.TemporaryDirectory(prefix='robustness_root_mutations_') as tmp:
        scratch=Path(tmp)/'unit';scratch.mkdir()
        shutil.copytree(UNIT/'tools',scratch/'tools',ignore=shutil.ignore_patterns('__pycache__'))
        (scratch/'tests').mkdir();shutil.copyfile(UNIT/'tests/test_motion_time_robustness_io_engineering.py',scratch/'tests/test_motion_time_robustness_io_engineering.py')
        shutil.copyfile(UNIT/'tests/test_motion_time_robustness_io.py',scratch/'tests/test_motion_time_robustness_io.py')
        shutil.copytree(HERE,scratch/'verification/motion_time_robustness',ignore=shutil.ignore_patterns('__pycache__','evidence_*','pipeline_*','smoke.json'))
        retired=scratch/'verification/motion_time_robustness/io_engineering/evidence_synthetic_source'
        new_archive(retired.parent,retired)
        (retired/'retired.txt').write_text('Synthetic retired source; never a runtime dependency.\n',encoding='utf-8')
        dump(retired/'run.json',dict(status='PURE_SYNTHETIC_RETIRED_SOURCE'))
        seal(retired)
        shutil.copyfile(UNIT/'requirements-analysis.lock',scratch/'requirements-analysis.lock')
        target=scratch/'tools/motion_time_robustness_io.py';source_digest=sha(target);original=target.read_text(encoding='utf-8')
        for name,edits in [('M0',[]),*replacements.items()]:
            code=original
            for old,new in edits:
                if code.count(old)!=1:raise ValueError('MUTATION_ANCHOR_CONFLICT:'+name)
                code=code.replace(old,new)
            target.write_text(code,encoding='utf-8',newline='\n')
            row=dict(mutant=name,checks=checked_run(['verification/motion_time_robustness/io_engineering/checks.py'],scratch),
                repository=checked_run(['-m','unittest','discover','-s','tests','-p','test_motion_time_robustness_io*.py'],scratch))
            passed=all(acceptable(row[k],name!='M0') for k in ('checks','repository'))
            row['classification']='baseline' if name=='M0' and passed else 'assertion_killed' if passed else 'NOT_ACCEPTED'
            rows.append(row)
            print('rootIO '+name+' '+row['classification'],flush=True)
    return dict(source_sha256=source_digest,
        acceptance_sha256={p.relative_to(UNIT).as_posix():sha(p) for p in
            (HERE/'io_engineering/checks.py',UNIT/'tests/test_motion_time_robustness_io_engineering.py',UNIT/'tests/test_motion_time_robustness_io.py')},rows=rows,
        passed=all(r['classification'] in ('baseline','assertion_killed') for r in rows),
        reused_numeric_mutations=dict(denominator='masks/denominator and summaries/near_denominator',
            sd_collection='summaries/common_ids_reporting, pairs_independent, sd_ddof'))


def smoke_state(path):
    if not path.is_file():return dict(status='PENDING_EXTERNAL_SYNTHETIC_INTEGRATION'),False
    s=load(path)
    if s.get('synthetic_gate_only'):raise ValueError('TEMPORARY_SYNTHETIC_GATE_NOT_FORMAL_EVIDENCE')
    if s.get('status')!='PASS_MOTION_TIME_ROBUSTNESS_SYNTHETIC_SMOKE':raise ValueError('SMOKE_NOT_PASS')
    if not s.get('sources'):raise ValueError('SMOKE_SOURCE_MANIFEST_ABSENT')
    for name,digest in s['sources'].items():
        if sha(UNIT/name)!=digest:raise ValueError('SMOKE_SOURCE_CHANGED:'+name)
    steps=s.get('steps',[])
    steps=list(steps.values()) if isinstance(steps,dict) else steps
    if not steps or any(r.get('exit_code')!=0 for r in steps):raise ValueError('SMOKE_STEP_FAILED')
    if s.get('frozen_validation') is not True:raise ValueError('SMOKE_FROZEN_VALIDATION_ABSENT')
    # The producer supplies the sealed stage list; every stage needs a fixed seal.
    stages=s.get('sealed_stages',s.get('stages',steps))
    if isinstance(stages,dict):stages=list(stages.values())
    if len(stages)<6 or any(not r.get('seal_sha256') for r in stages):raise ValueError('SMOKE_SEALED_STAGES_ABSENT')
    return dict(status=s['status'],path=path.relative_to(UNIT).as_posix(),sha256=sha(path),sources=s['sources']),True


def baseline_guard():
    p=HERE/'BASELINE.json';b=load(p);repo=UNIT.parents[1]
    conflicts=[name for name,digest in b['files'].items() if sha(repo/name)!=digest]
    if conflicts:raise ValueError('HISTORICAL_BASELINE_CHANGED:'+','.join(conflicts))
    return dict(status='PASS_HISTORICAL_BYTES_UNCHANGED',head=b['head'],files=len(b['files']),manifest_sha256=sha(p))


def engineering(output,smoke_path=None):
    output=Path(output).absolute();out=new_archive(output.parent,output)
    try:
        selected_smoke=(Path(smoke_path) if smoke_path is not None else HERE/'io_engineering/smoke.json').resolve()
        before=source_manifest();guard=baseline_guard();units={n:unit_evidence(n) for n in ('masks','summaries','signals')}
        dump(out/'units.json',units)
        mutations=root_mutations();dump(out/'mutations.json',mutations)
        if not mutations['passed']:raise ValueError('ROOT_MUTATIONS_NOT_PASS')
        smoke,complete=smoke_state(selected_smoke)
        after=source_manifest()
        if before!=after:raise ValueError('ENGINEERING_SOURCES_CHANGED_DURING_RUN')
        run=dict(status='PASS_MOTION_TIME_ROBUSTNESS_ENGINEERING' if complete else 'READY_FOR_SYNTHETIC_INTEGRATION',
            sources=after,units={n:{k:v for k,v in x.items() if k!='fresh'} for n,x in units.items()},smoke=smoke,
            method_status='PROVISIONAL',researcher_status_judge=None,estimated_new_score_associations=False,
            baseline_guard=guard)
        version=subprocess.run(['git','rev-parse','HEAD'],cwd=UNIT,capture_output=True,text=True)
        dump(out/'version.json',dict(commit=version.stdout.strip() if version.returncode==0 else 'NO_GIT',
            python=sys.version,executable=sys.executable))
        def q(value):return "'"+str(value).replace("'","''")+"'"
        (out/'RUN.ps1').write_text('& '+q(sys.executable)+' -B '+q(UNIT/'tools/motion_time_robustness_run.py')+
            ' engineering --engineering-smoke '+q(selected_smoke)+
            ' --output '+q(out.parent/(out.name+'_REPLAY_NEW_NAME'))+'\n',encoding='utf-8',newline='\n')
        dump(out/'run.json',run);digest=seal(out)
        print(json.dumps(dict(status=run['status'],output=str(out),seal_sha256=digest)))
        return 0
    except Exception as exc:
        dump(out/'error.json',dict(type=type(exc).__name__,reason=str(exc)))
        print('ENGINEERING_INCOMPLETE: '+str(exc),file=sys.stderr)
        return 1
