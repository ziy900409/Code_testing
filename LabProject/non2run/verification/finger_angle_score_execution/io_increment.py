"""Incremental reversible-JSON fix; numeric functions must remain unchanged."""
import ast
from pathlib import Path
import shutil
import sys
import tempfile

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(UNIT/'tools')]
from evidence import run_child
from reproduction_io import dump,load,sha


def main():
    old=(HERE/'runner_before_io_fix.py').read_text(encoding='utf-8')
    new=(UNIT/'tools/finger_angle_score_run.py').read_text(encoding='utf-8')
    expected=old.replace("dump(out/'emg_quality.json',jsonable(records))","dump_channel_metadata(out/'emg_quality.json',jsonable(records))")
    expected=expected.replace('ACCEPTANCE_ACCEPTED.json','ACCEPTANCE_COMBINED.json')
    actual=ast.parse(new);actual.body=[node for node in actual.body if not isinstance(node,ast.FunctionDef) or node.name!='dump_channel_metadata']
    assert ast.dump(actual)==ast.dump(ast.parse(expected)),'Unexpected numerical/adapter change beyond the documented IO fix.'
    prior=load(HERE/'ACCEPTANCE_ACCEPTED.json')
    assert sha(HERE/'runner_before_io_fix.py')==prior['sources']['tools/finger_angle_score_run.py']
    with tempfile.TemporaryDirectory(prefix='.finger_io_',dir=UNIT) as tmp:
        copy=Path(tmp)/'non2run';copy.mkdir()
        for name in ('tools','tests'):
            shutil.copytree(UNIT/name,copy/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        m0=run_child(copy,'repo','test_finger_angle_io.py')
        target=copy/'tools/finger_angle_score_run.py'
        mutants=[]
        for name,before,after in (
            ('unescaped_surrogate','ensure_ascii=True','ensure_ascii=False'),
            ('stringified_metadata','json.dump(value,stream','json.dump(str(value),stream'),
            ('allow_overwrite',"Path(path).open('x',encoding='utf-8'","Path(path).open('w',encoding='utf-8'")):
            assert new.count(before)==1
            target.write_text(new.replace(before,after),encoding='utf-8')
            r=run_child(copy,'repo','test_finger_angle_io.py')
            r['new_assertions']=sorted(set(r['assertions'])-set(m0['assertions']))
            r['new_errors']=sorted(set(r['errors'])-set(m0['errors']))
            mutants.append(dict(name=name,repo=r,assertion_discriminated=bool(r['new_assertions'] and not r['new_errors'] and r['exit_code']==1)))
        target.write_text(new,encoding='utf-8')
    record=dict(parent_acceptance_sha256=sha(HERE/'ACCEPTANCE_ACCEPTED.json'),M0=m0,mutants=mutants,
        numeric_functions_unchanged_AST=True,scope='Only reversible channel-JSON serialization and acceptance evidence pointer.',
        all_discriminated=m0['exit_code']==0 and all(m['assertion_discriminated'] for m in mutants),
        original_failure='UnicodeEncodeError on a decoder-surrogate in C3D analog label; original analysis stage remains INCOMPLETE.')
    dump(HERE/'IO_INCREMENT.json',record)
    assert record['all_discriminated']
    combined=dict(prior,io_increment_sha256=sha(HERE/'IO_INCREMENT.json'),parent_acceptance_sha256=sha(HERE/'ACCEPTANCE_ACCEPTED.json'))
    combined['sources']={name:sha(UNIT/name) for name in prior['sources']}
    combined['all_discriminated']=prior['all_discriminated'] and record['all_discriminated']
    dump(HERE/'ACCEPTANCE_COMBINED.json',combined)
    regression=run_child(UNIT,'repo','test*.py');dump(HERE/'REGRESSION_IO.json',regression)
    assert regression['exit_code']==0
    print('IO_INCREMENT_AND_REGRESSION_ACCEPTED')


if __name__=='__main__':main()
