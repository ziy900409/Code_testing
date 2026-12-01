"""Seal this implementation phase; preserve all prior scientific/research evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
REPO=UNIT.parents[1]
BASE='89a4afaac5a20986b9acee53bbafef8f418d7a74'
STUDY=Path('C:/Users/Hsin.YH.Yang/BenQ/01_UR_Lab/2025_02 Asymmetry')
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,sha,verify_archive

SEAL=HERE/'IMPLEMENTATION_HASHES.json'
MODIFIED={'PROGRESS.md','REPRODUCTION_PLAN.md','ANALYSIS_ENVIRONMENT.md','READINESS.md','verification/kb-drafts/KB-WRITES.md'}
HISTORICAL_DOCS=MODIFIED|{'CORTEX_TIMING_DECISIONS.md'}


def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,stderr=subprocess.PIPE)


def byte_check(ref):
    for name,digest in load(SEAL).items():
        assert hashlib.sha256(git('show',ref+':LabProject/non2run/'+name)).hexdigest()==digest,name
    assert git('show',ref+':'+SEAL.relative_to(REPO).as_posix())==SEAL.read_bytes()
    print('PASS_IMPLEMENTATION_'+('COMMIT' if ref else 'INDEX')+'_BYTES')


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--index-only',action='store_true');p.add_argument('--commit-only',action='store_true');a=p.parse_args(argv)
    if a.index_only or a.commit_only:byte_check('HEAD' if a.commit_only else '');return
    if a.verify:
        assert all(sha(UNIT/p)==h for p,h in load(SEAL).items());print('PASS_IMPLEMENTATION_SEAL_READ_ONLY');return
    assert not SEAL.exists()
    assert git('rev-parse','HEAD').decode().strip()==BASE
    checks=load(HERE/'CHECKS.json');increment=load(HERE/'label_mapping_01/CHECKS.json');baseline=load(HERE/'label_mapping_01/BASELINE.json')
    for name,digest in checks['sources'].items():
        target=UNIT/baseline[name]['baseline_copy'] if name in baseline else UNIT/name
        assert sha(target)==digest,name
    assert all(sha(UNIT/p)==h for p,h in increment['sources'].items())
    for c in (checks,increment):
        assert c['all_discriminated'] and c['m0_reds_subtracted']
        for m in c['mutants']:assert m['killed_by_assertion'] and not m['repo']['new_errors'] and not m['checks']['new_errors']
    reg=load(HERE/'label_mapping_01/REGRESSION.json');assert reg['exit_code']==0 and not reg['assertions'] and not reg['errors']
    for seal_path in (UNIT/'verification').glob('*/EVIDENCE_HASHES.json'):
        for name,digest in load(seal_path).items():
            name=name.replace('\\','/');path=UNIT/name if (UNIT/name).is_file() else seal_path.parent/name
            if path.relative_to(UNIT).as_posix() not in HISTORICAL_DOCS:assert sha(path)==digest,'Old evidence changed.'
    # Everything tracked before this implementation remains exact, apart from named progress docs.
    for name in git('ls-tree','-r','--name-only',BASE,'--','LabProject/non2run').decode().splitlines():
        if name.removeprefix('LabProject/non2run/') in MODIFIED:continue
        raw=(REPO/name).read_bytes()
        if raw!=git('show',BASE+':'+name):
            assert git('hash-object','--path='+name,name).strip()==git('rev-parse',BASE+':'+name).strip()
    study_report=STUDY/'6.Reproducibility/dispersion_results_20261201_01'
    verify_archive(study_report)
    run=load(study_report/'run.json')
    verify_archive(study_report/'independent')
    assert load(study_report/'independent/replay_checks.json')['single_batch_same_metric_and_all_intermediates']
    actual_checks={r['task']:r['status'] for r in load(study_report/'independent/statistics_checks.json')}
    assert actual_checks=={'LargeFlick':'PASS','SmallFlick':'NOT_VERIFIABLE_STATISTICS_BLOCKED'}
    assert run['failed_trials_retained'] and run['no_imputation_or_exclusion']
    prior=STUDY/run['prior']['path']
    assert (prior/'INCOMPLETE').exists()
    assert all(sha(prior/name)==digest for name,digest in run['prior']['archive_snapshot'].items())
    assert len(load(study_report/'independent/trial_checks.json'))+len(load(study_report/'independent/retained_failed_jobs.json'))==run['expected_selected_trial_count']
    from official_reexport import check_manifest
    old_seals=0
    for path in (STUDY/'6.Reproducibility').rglob('FINAL_HASHES.json'):
        if path.is_relative_to(study_report):continue
        assert check_manifest(path.parent,load(path))['passed'];old_seals+=1
    official=load(STUDY/'6.Reproducibility/official_reexport_20261201_01/official_reexport/ATTEMPT_RESULT.json')
    assert all(v=='NOT_RUN_NO_OFFICIAL_EXPORT' for v in official['comparisons'].values())
    changed=sorted(set(git('diff','--name-only',BASE).decode().splitlines())|set(git('ls-files','--others','--exclude-standard').decode().splitlines()))
    allowed={'LabProject/non2run/'+p for p in MODIFIED}|{'LabProject/non2run/tests/test_task_dispersion.py'}
    allowed|={'LabProject/non2run/tools/'+n+'.py' for n in ('task_dispersion','task_dispersion_run','dispersion_statistics','dispersion_plotting')}
    prefixes=['LabProject/non2run/verification/task_dispersion/','LabProject/non2run/verification/dispersion_statistics/']
    assert changed and all(p in allowed or any(p.startswith(prefix) for prefix in prefixes) for p in changed)
    assert not git('diff','--name-only','--diff-filter=D',BASE).strip()
    manifest=load(STUDY/'6.Reproducibility/dispersion_preflight_20261201_02/manifest.json')
    forbidden=set()
    for identity in manifest['source_identities']:
        forbidden.update([identity['canonical_id'],identity['directory_id']]);forbidden.update(json.loads(identity['file_aliases']))
    forbidden={s for s in forbidden if len(s)>=2 and not s.isdecimal()}
    for name in changed:
        path=REPO/name;assert path.suffix in {'.py','.md','.json','.png'}
        if path.suffix=='.png':continue
        s=path.read_bytes().decode('utf-8');assert '\ufffd' not in s
        assert not any(re.search(r'(?<!\w)'+re.escape(t)+r'(?!\w)',s) for t in forbidden),'Study identity in repository file.'
        if path.suffix=='.json':
            if path==UNIT/'verification/dispersion_statistics/trace_synthetic.json':
                # Official tracer observes the comprehension's temporary v=NaN before
                # pd.isna converts the undefined ANOVA Error-row cell to JSON null.
                # Preserve raw evidence; scientific result JSON remains strict.
                trace=json.loads(s)
                nonfinite=[]
                def walk(value,trail):
                    if isinstance(value,float) and not math.isfinite(value):nonfinite.append((trail,value))
                    elif isinstance(value,dict):
                        for k,v in value.items():walk(v,trail+[k])
                    elif isinstance(value,list):
                        for k,v in enumerate(value):walk(v,trail+[k])
                walk(trace,[])
                assert nonfinite and all(math.isnan(v) and t[-2:]==['changes','v'] for t,v in nonfinite)
                assert load(UNIT/'verification/dispersion_statistics/TRACE_META.json')['real_inputs'] is False
            else:load(path)
    dump(HERE/'IMPLEMENTATION_GUARDS.json',dict(baseline=BASE,utf8=True,scope_only_non2run=True,
        old_scientific_evidence_preserved=True,old_study_seals_checked=old_seals,old_five_not_run_preserved=True,
        original_and_incremental_sources_match=True,mathematical_units_not_modified_by_label_fix=True,
        source_and_intermediate_oracles=True,statistical_oracles=True,single_batch_replay=True,
        study_seal_sha256=sha(study_report/'FINAL_HASHES.json'),privacy='All subject directory identities and aliases checked; review confirms synthetic-only repo artifacts. Not a universal disclosure proof.',
        method_judge='PROVISIONAL_HISTORICAL_DEFINITION',code_commit_bytes='Run index check then commit check.'))
    changed=sorted(set(changed)|{(HERE/'IMPLEMENTATION_GUARDS.json').relative_to(REPO).as_posix()})
    dump(SEAL,{Path(name).relative_to('LabProject/non2run').as_posix():sha(REPO/name) for name in changed if REPO/name!=SEAL})
    print('PASS_NEW_IMPLEMENTATION_UTF8_PRIVACY_SOURCE_AND_ARCHIVE_GUARDS')


if __name__=='__main__':main()
