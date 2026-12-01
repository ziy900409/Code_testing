"""Read-only old-evidence checks and append-only phase seal, index and commit bytes."""
import argparse,hashlib,json,re,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1];REPO=UNIT.parents[1]
BASE='b2baac34446cdd4b203c9a5019a52ae12d8288cf'
MODIFIED={'PROGRESS.md','REPRODUCTION_PLAN.md','ANALYSIS_ENVIRONMENT.md','READINESS.md','verification/kb-drafts/KB-WRITES.md'}
HISTORICAL_DOCS=MODIFIED|{'CORTEX_TIMING_DECISIONS.md'}
STUDY=Path('C:/Users/Hsin.YH.Yang/BenQ/01_UR_Lab/2025_02 Asymmetry')
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,sha,snapshot,source,verify_archive


def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,stderr=subprocess.PIPE)


def committed_bytes(ref):
    for name,digest in load(HERE/'PHASE_HASHES.json').items():
        assert hashlib.sha256(git('show',ref+':LabProject/non2run/'+name)).hexdigest()==digest,name
    assert git('show',ref+':'+(HERE/'PHASE_HASHES.json').relative_to(REPO).as_posix())==(HERE/'PHASE_HASHES.json').read_bytes()
    print('PASS_PHASE_'+('COMMIT' if ref else 'INDEX')+'_BYTES')


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--index-only',action='store_true');p.add_argument('--commit-only',action='store_true')
    a=p.parse_args(argv)
    if a.index_only or a.commit_only:return committed_bytes('HEAD' if a.commit_only else '')
    assert not (HERE/'PHASE_HASHES.json').exists()
    assert git('rev-parse','HEAD').decode().strip()==BASE
    # Freeze all original tracked bytes; only named general documentation can change.
    for name in git('ls-tree','-r','--name-only',BASE,'--','LabProject/non2run').decode().splitlines():
        if name.removeprefix('LabProject/non2run/') in MODIFIED:continue
        raw=(REPO/name).read_bytes()
        if raw!=git('show',BASE+':'+name):
            assert git('hash-object','--path='+name,name).strip()==git('rev-parse',BASE+':'+name).strip(),name
    for evidence in (UNIT/'verification').rglob('EVIDENCE_HASHES.json'):
        for name,digest in load(evidence).items():
            name=name.replace('\\','/');path=UNIT/name if (UNIT/name).is_file() else evidence.parent/name
            if path.relative_to(UNIT).as_posix() not in HISTORICAL_DOCS:assert sha(path)==digest,'Old evidence changed.'
    old_seal=UNIT/'verification/task_dispersion/IMPLEMENTATION_HASHES.json'
    for name,digest in load(old_seal).items():
        if name not in MODIFIED:assert sha(UNIT/name)==digest,'Prior implementation evidence changed.'
    checks=load(HERE/'CHECKS.json');reg=load(HERE/'REGRESSION.json')
    assert checks['all_discriminated'] and checks['m0_reds_subtracted'] and checks['sources_stable']
    assert all(sha(UNIT/p)==h for p,h in checks['sources'].items())
    for m in checks['mutants']:
        assert m['killed_by_assertion'] and not m['repo']['new_errors'] and not m['checks']['new_errors']
    assert reg['exit_code']==0 and not reg['errors'] and not reg['assertions']
    trace=load(HERE/'TRACE_META.json');assert not trace['real_inputs']
    assert sha(HERE/'trace_synthetic.json')==trace['raw_trace_sha256']
    assert sha(UNIT/'tools/dispersion_diagnostics.py')==trace['source_sha256']
    first=STUDY/'6.Reproducibility/dispersion_diagnosis_20261201_01'
    second=STUDY/'6.Reproducibility/dispersion_diagnosis_20261201_02'
    verify_archive(first);verify_archive(second)
    run=load(first/'run.json');ind=load(second/'run.json')
    assert ind['prior_seal_sha256']==sha(first/'FINAL_HASHES.json')
    assert ind['independent_checks_passed'] and ind['formal_archive_unchanged']
    assert all(sha(UNIT/p)==h for p,h in run['provenance']['tools'].items())
    assert run['source_snapshots']==run['source_snapshots_after']
    assert all(snapshot(source(STUDY,p))==s for p,s in run['source_snapshots'].items())
    batch=STUDY/run['prior_batch']['path'];verify_archive(batch,run['prior_batch']['seal_sha256'])
    requested=load(first/'request.json');people={r['subject'] for r in requested}
    expected={r['trial'] for r in load(batch/'trial_metrics.json') if r['task']=='LargeFlick' and r['subject'] in people}
    actual=load(first/'diagnostics.json');independent=load(second/'CHECKS.json')
    assert len(actual)==len(expected)==len(independent)
    assert {r['trial'] for r in actual}=={r['trial'] for r in independent}==expected
    assert all(r['scalar_area'] and r['all_block_trace_partitions'] and r['raw_vector'] and r['unit_mm'] for r in independent)
    # All prior sealed study artifacts and the original INCOMPLETE parent remain unchanged.
    final=STUDY/'6.Reproducibility/dispersion_results_20261201_01';verify_archive(final)
    prior=load(final/'run.json')['prior'];parent=STUDY/prior['path'];assert (parent/'INCOMPLETE').exists()
    assert all(sha(parent/name)==digest for name,digest in prior['archive_snapshot'].items())
    from official_reexport import check_manifest
    seals=0
    for path in (STUDY/'6.Reproducibility').rglob('FINAL_HASHES.json'):
        assert check_manifest(path.parent,load(path))['passed'];seals+=1
    comparisons=load(STUDY/'6.Reproducibility/official_reexport_20261201_01/official_reexport/ATTEMPT_RESULT.json')['comparisons']
    assert all(v=='NOT_RUN_NO_OFFICIAL_EXPORT' for v in comparisons.values())
    changed=sorted(set(git('diff','--name-only',BASE).decode().splitlines())|set(git('ls-files','--others','--exclude-standard').decode().splitlines()))
    allowed={'LabProject/non2run/'+p for p in MODIFIED}|{'LabProject/non2run/tests/test_dispersion_diagnostics.py'}
    allowed|={'LabProject/non2run/tools/'+p for p in ('dispersion_diagnostics.py','dispersion_diagnosis_run.py')}
    assert changed and all(name in allowed or name.startswith('LabProject/non2run/verification/dispersion_diagnosis/') for name in changed)
    assert not git('diff','--name-only','--diff-filter=D',BASE).strip()
    manifest=load(STUDY/'6.Reproducibility/dispersion_preflight_20261201_02/manifest.json');forbidden=set()
    for person in manifest['source_identities']:
        forbidden.update([person['canonical_id'],person['directory_id']]);forbidden.update(json.loads(person['file_aliases']))
    forbidden={s for s in forbidden if len(s)>=2 and not s.isdecimal()}
    for name in changed:
        path=REPO/name;assert path.suffix in {'.py','.md','.json'}
        content=path.read_bytes().decode('utf-8');assert '\ufffd' not in content
        assert not any(re.search(r'(?<!\w)'+re.escape(s)+r'(?!\w)',content) for s in forbidden),'Study identity in repository.'
        if path.suffix=='.json':load(path)
    dump(HERE/'GUARDS.json',dict(baseline=BASE,utf8=True,scope_only_non2run=True,
        scientific_baselines_preserved=True,prior_implementation_sha256=sha(old_seal),
        all_study_seals_verified=seals,source_snapshots_current=True,formal_statistics_unchanged=True,
        old_incomplete_preserved=True,old_five_not_run_preserved=True,all_scoped_trials_independently_checked=True,
        diagnostic_seal_sha256=sha(first/'FINAL_HASHES.json'),interpretation_seal_sha256=sha(second/'FINAL_HASHES.json'),
        independent_runner_sha256=sha(HERE/'interpret_real.py'),
        privacy='Exact source identities/aliases checked; synthetic evidence reviewed. Not a universal disclosure proof.',
        method_judge='PROVISIONAL_DIAGNOSTIC_ONLY',bytes='Index and commit checks required.'))
    changed=sorted(set(changed)|{(HERE/'GUARDS.json').relative_to(REPO).as_posix()})
    dump(HERE/'PHASE_HASHES.json',{Path(name).relative_to('LabProject/non2run').as_posix():sha(REPO/name) for name in changed})
    print('PASS_DIAGNOSIS_UTF8_PRIVACY_SOURCE_ARCHIVE_AND_BASELINE_GUARDS')


if __name__=='__main__':main()
