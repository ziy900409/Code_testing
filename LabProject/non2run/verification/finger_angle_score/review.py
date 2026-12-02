"""Proposal/source review only, preserving unrelated staged work and old science."""
import argparse,ast,hashlib,json,re,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1];REPO=UNIT.parents[1]
STUDY=Path('C:/Users/Hsin.YH.Yang/BenQ/01_UR_Lab/2025_02 Asymmetry')
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,sha,snapshot,source,verify_archive


def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,stderr=subprocess.PIPE)


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--index-only',action='store_true');p.add_argument('--commit-only',action='store_true');a=p.parse_args(argv)
    if a.index_only or a.commit_only:
        ref='HEAD' if a.commit_only else ''
        for name,digest in load(HERE/'FILE_HASHES.json').items():
            assert hashlib.sha256(git('show',ref+':LabProject/non2run/'+name)).hexdigest()==digest,name
        assert git('show',ref+':'+(HERE/'FILE_HASHES.json').relative_to(REPO).as_posix())==(HERE/'FILE_HASHES.json').read_bytes()
        if a.commit_only:
            for name,r in load(HERE/'PRESERVED_WORKTREE.json').items():
                assert sha(REPO/name)==r['worktree_sha256'],name
                assert git('rev-parse',':'+name).decode().strip()==r['index_oid'],name
        print('PASS_PROPOSAL_'+('COMMIT' if a.commit_only else 'INDEX')+'_BYTES');return
    assert not (HERE/'FILE_HASHES.json').exists()
    evidence=load(HERE/'SOURCE_EVIDENCE.json')
    assert all(sha(UNIT/p)==h for p,h in evidence['unchanged_existing_evidence'].items())
    for path,entry in evidence['candidate_sources'].items():
        assert hashlib.sha256(git('show',entry['commit']+':'+path)).hexdigest()==entry['sha256']
    base=STUDY/'6.Reproducibility';stages={}
    for suffix in ('01','02','03','04','06'):
        stage=base/('finger_angle_score_preflight_20261202_'+suffix);verify_archive(stage);stages[suffix]=stage
    first=load(stages['01']/'run.json');assert first['source_before']==first['source_after']==snapshot(source(STUDY,first['source_relative_path']))
    assert first['inspection_script_sha256']==sha(HERE/'inspect_scores.py')
    assert load(stages['02']/'run.json')['script_sha256']==sha(HERE/'assess_pairing_baseline.py')
    assert load(stages['03']/'run.json')['script_sha256']==sha(HERE/'assess_pairing.py')
    assert load(stages['04']/'run.json')['script_sha256']==sha(HERE/'inspect_motion_mappings.py')
    current=load(stages['06']/'run.json');assert current['script_sha256']==sha(HERE/'apply_instrument_policy.py')
    failed=STUDY/current['prior_attempt']['path'];assert (failed/'INCOMPLETE').exists()
    assert all(sha(failed/name)==h for name,h in current['prior_attempt']['files'].items())
    pairs=load(stages['06']/'candidate_pairs.json');assert len(pairs)==len({r['excel_row'] for r in pairs})
    assert all(len(r['identity_candidates'])==len(r['capture_candidates'])==1 for r in pairs)
    assert all(r['capture_candidates']==r['staging_candidates'] for r in pairs if r['staging_candidates'])
    assert len({r['capture_candidates'][0] for r in pairs})==len(pairs)
    assert load(stages['06']/'SUMMARY.json')['approved_numeric_pairs']==0
    unrelated={}
    for row in git('status','--porcelain','-z').decode().split('\0'):
        if not row:continue
        name=row[3:]
        if name.startswith('LabProject/non2run/verification/finger_angle_score/') or name in ('LabProject/non2run/ANALYSIS_ENVIRONMENT.md','LabProject/non2run/REPRODUCTION_PLAN.md'):continue
        path=REPO/name
        if path.is_file():unrelated[name]=dict(worktree_sha256=sha(path),index_oid=git('rev-parse',':'+name).decode().strip())
    dump(HERE/'PRESERVED_WORKTREE.json',unrelated)
    files=[p for p in HERE.rglob('*') if p.is_file()]
    manifest=load(base/'dispersion_preflight_20261201_02/manifest.json');forbidden=set()
    for r in manifest['source_identities']:
        forbidden.update([r['canonical_id'],r['directory_id'],*json.loads(r['file_aliases'])])
    forbidden={s for s in forbidden if len(s)>=2 and not s.isdecimal()}
    for path in files:
        assert path.suffix in {'.py','.md','.json'}
        content=path.read_bytes().decode('utf-8');assert '\ufffd' not in content
        assert not any(re.search(r'(?<!\w)'+re.escape(s)+r'(?!\w)',content) for s in forbidden),'Identity in repository proposal.'
        if path.suffix=='.py':ast.parse(content)
        if path.suffix=='.json':load(path)
    dump(HERE/'REVIEW.json',dict(scope='SOURCE_INSPECTION_AND_PROPOSAL_ONLY',utf8=True,python_ast_valid=True,
        existing_scientific_evidence_unchanged=True,source_workbook_unchanged=True,formula_cache_separate=True,
        instrument_policy_applied=True,unique_candidate_identity_and_capture_keys=True,capture_staging_agree_when_available=True,
        approved_numeric_pairs=False,new_scientific_computation=False,real_angle_or_model_results=False,
        diagnostic_issues_retained=['integer_string_trial_representation','PowerShell_JSON_argument_failure','CJK_preview_font_limit'],
        study_seals={suffix:sha(stage/'FINAL_HASHES.json') for suffix,stage in stages.items()},
        missing_acceptance=['Four-marker validity/landmark provenance','Formal score-motion pair/window manifest','Scientific adapter and statistical SPEC/verification'],
        method_approval='NONE_ADDED',unrelated_worktree_preserved=True))
    files=[p for p in HERE.rglob('*') if p.is_file()]+[UNIT/'ANALYSIS_ENVIRONMENT.md',UNIT/'REPRODUCTION_PLAN.md']
    dump(HERE/'FILE_HASHES.json',{p.relative_to(UNIT).as_posix():sha(p) for p in sorted(files)})
    print('PASS_PROPOSAL_SOURCE_PRIVACY_ARCHIVE_AND_PRESERVATION_REVIEW')


if __name__=='__main__':main()
