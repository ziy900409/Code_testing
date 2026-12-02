"""Retain validated numerical bytes; document a file-scoped EOF-style exception."""
import ast
import json
from pathlib import Path
import shutil
import sys
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,sha


def main():
    old_hashes=load(HERE/'EVIDENCE_HASHES.json');old_guard=load(HERE/'GUARDS.json')
    if sha(HERE/'commit_scope_before_whitespace.py')!=old_hashes['verification/finger_mr_score/commit_scope.py']:
        raise AssertionError('Initial commit helper not retained exactly.')
    for name,value in old_hashes.items():
        if name=='verification/finger_mr_score/commit_scope.py':continue
        if sha(UNIT/name)!=value:raise AssertionError('Verified content changed beyond commit helper.')
    for name in ('EVIDENCE_HASHES','GUARDS'):
        target=HERE/(name+'_PRECOMMIT.json')
        if target.exists():raise FileExistsError('Retain prior precommit evidence.')
        shutil.copyfile(HERE/(name+'.json'),target)
    record=dict(file='tools/finger_mr_angle.py',style='one new blank line at EOF',
        numerical_source_modified=False,accepted_source_sha256=sha(UNIT/'tools/finger_mr_angle.py'),
        treatment='Disable blank-at-eof only for this one file in the commit check; other whitespace rules/files remain checked.',
        initial_commit_was_not_created=True,initial_user_index_not_changed=True,
        previous_guard_sha256=sha(HERE/'GUARDS_PRECOMMIT.json'),previous_manifest_sha256=sha(HERE/'EVIDENCE_HASHES_PRECOMMIT.json'))
    dump(HERE/'COMMIT_WHITESPACE.json',record)
    paths=[*(UNIT/'tools').glob('finger_mr*.py'),*(UNIT/'tests').glob('test_finger_mr*.py'),
        *(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)]
    hashes={}
    for path in sorted(set(paths)):
        if path.name in ('EVIDENCE_HASHES.json','GUARDS.json'):continue
        if path.suffix in ('.py','.md','.json','.txt'):
            text=path.read_bytes().decode('utf-8-sig')
            if path.suffix=='.py':ast.parse(text)
            if path.suffix=='.json':json.loads(text)
        hashes[path.relative_to(UNIT).as_posix()]=sha(path)
    with (HERE/'EVIDENCE_HASHES.json').open('w',encoding='utf-8',newline='\n') as stream:
        json.dump(hashes,stream,ensure_ascii=False,indent=2);stream.write('\n')
    old_guard.update(commit_style_exception=record,numerical_and_plot_source_bytes_unchanged_after_guards=True)
    with (HERE/'GUARDS.json').open('w',encoding='utf-8',newline='\n') as stream:
        json.dump(old_guard,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print('PRECOMMIT_STYLE_CHECK_RECORDED_WITH_NUMERICAL_BYTES_UNCHANGED')


if __name__=='__main__':main()
