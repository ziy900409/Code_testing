"""Commit only owned bytes through a separate index; preserve pre-existing staging."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1];REPO=UNIT.parents[1]


def git(*args,env=None,data=None):
    return subprocess.check_output(['git',*args],cwd=REPO,env=env,input=data,stderr=subprocess.PIPE)


def entries():
    result={}
    for row in git('ls-files','--stage','-z').split(b'\0'):
        if row:
            meta,name=row.split(b'\t',1);result[name.decode('utf-8')]=meta.decode()
    return result


def main():
    baseline=json.loads((HERE/'BASELINE.json').read_text(encoding='utf-8'))
    if git('rev-parse','HEAD').decode().strip()!=baseline['head']:raise AssertionError('HEAD changed before scoped commit')
    seals=json.loads((HERE/'EVIDENCE_HASHES.json').read_text(encoding='utf-8'))
    append=json.loads((HERE/'DOC_APPEND.json').read_text(encoding='utf-8'))
    paths={str((UNIT/name).relative_to(REPO)).replace('\\','/') for name in seals}
    paths|={'LabProject/non2run/verification/finger_mr_score/'+name for name in ('EVIDENCE_HASHES.json','GUARDS.json')}
    paths|=set(append)
    for name,digest in seals.items():
        if hashlib.sha256((UNIT/name).read_bytes()).hexdigest()!=digest:raise AssertionError('Owned evidence drift')
    original_entries=entries()
    for name,r in baseline['worktree'].items():
        if r['index_b64'] is not None and git('show',':'+name)!=base64.b64decode(r['index_b64']):
            raise AssertionError('User index differs from baseline')
        raw=(REPO/name).read_bytes()
        expected=base64.b64decode(r['worktree_b64'])
        if name in append:expected+=append[name]['append_utf8'].encode('utf-8')
        if raw!=expected:raise AssertionError('Pre-existing worktree bytes changed')
    commit_bytes={}
    for name in sorted(paths):
        if name in append:
            current=git('show','HEAD:'+name)
            if hashlib.sha256(current).hexdigest()!=append[name]['head_before_sha256']:raise AssertionError('Document HEAD drift')
            commit_bytes[name]=current+append[name]['append_utf8'].encode('utf-8')
        else:commit_bytes[name]=(REPO/name).read_bytes()
    with tempfile.TemporaryDirectory(prefix='.finger_scoped_index_',dir=UNIT) as tmp:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/'index'))
        git('read-tree','HEAD',env=env)
        blobs={}
        for name,raw in commit_bytes.items():
            blob=git('hash-object','-w','--stdin',data=raw).decode().strip();blobs[name]=blob
            git('update-index','--add','--cacheinfo','100644,'+blob+','+name,env=env)
            if git('show',':'+name,env=env)!=raw:raise AssertionError('Isolated index bytes differ')
        changed=set(git('diff','--cached','--name-only','-z',env=env).decode().strip('\0').split('\0'))
        if changed!=paths:raise AssertionError('Isolated index includes unexpected/missing scope')
        # Preserve the already-verified angular source bytes, including its one
        # trailing blank line inherited from extracting the accepted functions.
        # All other files/rules retain normal whitespace checks.
        retained='LabProject/non2run/tools/finger_mr_angle.py'
        git('-c','core.whitespace=cr-at-eol','diff','--cached','--check','--','.',':(exclude)'+retained,env=env)
        git('-c','core.whitespace=cr-at-eol,-blank-at-eof','diff','--cached','--check','--',retained,env=env)
        print('SCOPED_INDEX_BYTES_VERIFIED',flush=True)
        git('commit','-m','Correct M-R finger angle analysis and add internal briefing figures',env=env)
        for name,raw in commit_bytes.items():
            if git('show','HEAD:'+name)!=raw:raise AssertionError('Committed bytes differ')
        # A separate-index commit moves HEAD but leaves the user's real index untouched.
        # Add only our committed paths and append only our new documentation to prior staged bytes.
        for name in sorted(paths):
            if name in append and name in baseline['worktree'] and baseline['worktree'][name]['index_b64'] is not None:
                raw=base64.b64decode(baseline['worktree'][name]['index_b64'])+append[name]['append_utf8'].encode('utf-8')
                blob=git('hash-object','-w','--stdin',data=raw).decode().strip()
            else:blob=blobs[name]
            git('update-index','--add','--cacheinfo','100644,'+blob+','+name)
        after=entries()
        for name,value in original_entries.items():
            if name not in paths and after.get(name)!=value:raise AssertionError('Unrelated index entry changed')
        for name,r in baseline['worktree'].items():
            if r['index_b64'] is not None:
                expected=base64.b64decode(r['index_b64'])+(append[name]['append_utf8'].encode('utf-8') if name in append else b'')
                if git('show',':'+name)!=expected:raise AssertionError('Pre-existing staged bytes not preserved')
        committed=set(git('diff-tree','--no-commit-id','--name-only','-r','HEAD','-z').decode().strip('\0').split('\0'))
        if committed!=paths:raise AssertionError('Commit scope mismatch')
        print('COMMIT_BYTES_AND_PREEXISTING_INDEX_CHANGES_VERIFIED',flush=True)
        print(git('rev-parse','HEAD').decode().strip())


if __name__=='__main__':main()
