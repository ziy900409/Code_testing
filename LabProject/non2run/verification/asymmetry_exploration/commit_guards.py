"""Scoped byte, encoding, purity and participant-isolation checks; no study writes."""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1];REPO=UNIT.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import load,sha,verify_archive

TOOLS={'asymmetry_emg_semantics.py','asymmetry_exploration.py','asymmetry_exploration_report.py',
       'asymmetry_exploration_run.py','cortex_staging_exploration.py','cortex_staging_exploration_run.py'}
TESTS={'test_asymmetry_emg_semantics.py','test_asymmetry_exploration.py','test_cortex_staging_exploration.py'}
PURE={'asymmetry_emg_semantics.py','asymmetry_exploration.py','cortex_staging_exploration.py'}
HISTORICAL_DOCS={'ANALYSIS_ENVIRONMENT.md','CORTEX_TIMING_DECISIONS.md','PROGRESS.md',
                'REPRODUCTION_PLAN.md','verification/kb-drafts/KB-WRITES.md'}
RECORD=HERE/'COMMIT_GUARDS.json'


def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,stderr=subprocess.PIPE)


def selected(name):
    p=Path(name).relative_to('LabProject/non2run')
    return (p.parts[0]=='tools' and p.name in TOOLS or p.parts[0]=='tests' and p.name in TESTS
            or p.as_posix().startswith('verification/asymmetry_exploration/'))


def recorded_bytes(revision):
    record=load(RECORD)
    for name,digest in record['files'].items():
        assert hashlib.sha256(git('show',revision+':'+name)).hexdigest()==digest,name
    name=RECORD.relative_to(REPO).as_posix()
    assert git('show',revision+':'+name)==RECORD.read_bytes()
    expected=set(record['files'])|{name}
    actual=set((git('diff-tree','--no-commit-id','--name-only','-r','HEAD','-z') if revision else
                git('diff','--cached','--name-only','-z')).decode().strip('\0').split('\0'))
    assert actual==expected,'Unexpected commit/index scope'
    print('PASS_SCOPED_'+('COMMIT' if revision else 'INDEX')+'_BYTES')


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path)
    p.add_argument('--index-only',action='store_true');p.add_argument('--commit-only',action='store_true')
    a=p.parse_args(argv)
    if a.index_only or a.commit_only:return recorded_bytes('HEAD' if a.commit_only else '')
    assert a.data_root and not RECORD.exists(),'Use a new check record; never overwrite evidence'
    assert not git('diff','HEAD','--name-only').strip(),'Pre-existing tracked changes require separate review'
    assert not git('diff','--cached','--name-only').strip(),'Preserve pre-existing staging'
    names=git('ls-files','--others','--exclude-standard','-z').decode().strip('\0').split('\0')
    assert names and all(selected(name) for name in names),'Unrelated untracked paths'
    cohort=load(a.data_root/'6.Reproducibility/integration_20261201_01/cohort_manifest.json')
    forbidden=set()
    for row in cohort['source_identities']:
        forbidden.update((row['canonical_id'],row['directory_id']))
        aliases=row.get('file_aliases',[])
        forbidden.update(json.loads(aliases) if isinstance(aliases,str) else aliases)
    for j in cohort['jobs']:
        forbidden.update(PureWindowsPath(s['path']).name for s in j['sources'])
    forbidden={s for s in forbidden if s and len(s)>=2 and not s.isdecimal()}
    files={}
    for name in names:
        path=REPO/name
        assert path.suffix in {'.py','.md','.json'},'Unexpected export type'
        text=path.read_bytes().decode('utf-8-sig');assert '\ufffd' not in text,'Invalid replacement character'
        assert not any(re.search(r'(?<!\w)'+re.escape(s)+r'(?!\w)',text) for s in forbidden),'Participant/source token in commit'
        assert not re.search(r'job_[0-9a-f]{20}',text),'Real recording job token'
        if path.suffix=='.json':load(path)
        if path.suffix=='.py':
            tree=ast.parse(text)
            if path.name in PURE:
                for node in ast.walk(tree):
                    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
                        assert node.func.id not in {'open','exec','eval','__import__'},'Pure unit performs dynamic IO'
                    if isinstance(node,(ast.Import,ast.ImportFrom)):
                        modules=[x.name for x in node.names] if isinstance(node,ast.Import) else [node.module or '']
                        assert not any(m.split('.')[0] in {'os','subprocess','socket','requests','openpyxl','ezc3d'} for m in modules)
        files[name]=sha(path)
    old=load(UNIT/'verification/computation_inventory/EVIDENCE_HASHES.json');drift=[]
    for name,digest in old.items():
        path=UNIT/name
        if sha(path)==digest:continue
        assert name in HISTORICAL_DOCS,'Unexpected legacy numerical evidence drift'
        assert path.read_bytes().replace(b'\r\n',b'\n')==git('show','HEAD:'+path.relative_to(REPO).as_posix()).replace(b'\r\n',b'\n')
        drift.append(name)
    assert load(HERE/'CHECKS.json')['all_discriminated']
    assert load(HERE/'CORTEX_CHECKS.json')['all_discriminated']
    assert load(HERE/'FINAL_REGRESSION.json')['exit_code']==0
    archive=a.data_root/'6.Reproducibility/asymmetry_mr_emg_report_20261202_02'
    pending=[(archive,None)];seen=set()
    while pending:
        path,pin=pending.pop()
        if path in seen:continue
        verify_archive(path,pin);seen.add(path)
        state=load(path/'run.json')
        refs=state.get('prior_archives',[])+([state['upstream']] if 'upstream' in state else [])
        pending.extend((a.data_root/r['path'],r['seal_sha256']) for r in refs)
    result=dict(baseline_head=git('rev-parse','HEAD').decode().strip(),scope_allowlist=True,
        utf8_ast_json_passed=True,pure_units_no_direct_io=True,participant_source_tokens_absent=True,
        no_tracked_or_preexisting_staged_changes=True,study_archives_read_only_verified=True,
        scientific_unit_baselines_preserved=True,
        legacy_guard_status='PREEXISTING_DOCUMENT_HASH_DRIFT' if drift else 'PASS',
        legacy_document_drift_unchanged_from_HEAD=drift,
        validation='19 current synthetic tests passed; stored baseline and Cortex mutants passed.',
        privacy='Exact cohort identifiers/aliases/source names checked; synthetic evidence reviewed. Not a universal disclosure proof.',
        bytes='Stage with core.autocrlf=false; verify index and commit bytes against these hashes.',files=files)
    RECORD.write_text(json.dumps(result,ensure_ascii=True,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('PASS_CURRENT_SCOPE_ENCODING_PURITY_PRIVACY_ARCHIVE_GUARDS')


if __name__=='__main__':main()
