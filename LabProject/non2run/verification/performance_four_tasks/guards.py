"""Increment guards: old artifact bytes, export purity, exact tested source and no hidden method change."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import sha,load,source,verify_archive


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--inventory',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();inventory=source(a.data_root,a.inventory);verify_archive(inventory)
    initial=load(inventory/'initial_repo_hashes.json')
    allowed={
        'tools/performance_motion.py','tools/performance_motion_run.py','tools/performance_motion_report.py',
        'tools/performance_motion_validate.py','tools/performance_motion_sources.py','tools/performance_repeatability.py',
        'tests/test_performance_motion.py','tests/test_performance_pipeline.py'}
    changed=[]
    for name,digest in initial.items():
        path=UNIT/name
        assert path.is_file(),'Preexisting file removed'
        if sha(path)!=digest:changed.append(name)
    assert set(changed)<=allowed,'Unexpected preexisting file modification'
    assert not any(name.startswith('verification/') for name in changed),'Archived evidence changed'
    original=load(HERE/'evidence_01/CHECKS.json')
    evidence=load(HERE/'evidence_03/CHECKS.json')
    assert original['passed'] and evidence['passed'] and load(HERE/'evidence_02/CHECKS.json')['passed']
    for name,digest in original['source_hashes'].items():
        if name != 'tools/performance_motion_report.py':
            assert sha(UNIT/name)==digest,'Numerical/source/test baseline changed during presentation increment'
    for name,digest in evidence['source_hashes'].items():
        assert sha(UNIT/name)==digest,'Tested tools/tests changed since frozen M0'
    regression=load(HERE/'REGRESSION_REPORT_02.json')
    assert regression['passed'] and regression['failures']==regression['errors']==0
    assert load(HERE/'report_smoke_03/SMOKE.json')['passed']
    assert (HERE/'VERIFY_REPORT_02.md').read_text(encoding='utf-8').startswith('# 呈現增量02')
    paths=[*HERE.rglob('*'),*UNIT.joinpath('tools').glob('performance*.py'),UNIT/'tests/test_performance_four_tasks.py']
    paths=[p for p in paths if p.is_file() and '__pycache__' not in p.parts]
    for path in paths:
        assert path.suffix in {'.py','.md','.json','.png'},'Unexpected engineering export type'
        if path.suffix=='.png':continue
        text=path.read_text(encoding='utf-8-sig')
        assert '\ufffd' not in text,'Invalid UTF-8'
        assert not any(t in text for t in ('01_'+'UR_Lab','2025_'+'02 Asymmetry','All_Score'+'.xlsx!')),'Private source locator exported'
        if path.suffix=='.json':json.loads(text)
        if path.suffix=='.py':ast.parse(text)
    tracked=subprocess.check_output(['git','diff','--name-only','HEAD','--','LabProject/non2run'],cwd=UNIT.parents[1],stderr=subprocess.PIPE).decode().splitlines()
    assert set(tracked)<={'LabProject/non2run/README.md'}
    record=dict(passed=True,old_evidence_bytes_unchanged=True,all_initial_files_preserved=True,
        exact_frozen_tools_tests=True,synthetic_only_engineering_exports=True,utf8=True,
        intended_preexisting_changes=changed,
        files={p.relative_to(UNIT).as_posix():sha(p) for p in paths})
    with a.output.open('x',encoding='utf-8') as f:json.dump(record,f,ensure_ascii=False,indent=2)
    print('FOUR_TASK_PRESERVATION_PURITY_AND_FROZEN_SOURCE_GUARDS_PASS')


if __name__=='__main__':main()
