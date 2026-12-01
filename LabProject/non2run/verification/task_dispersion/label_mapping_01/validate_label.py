"""Incremental reader evidence; original CHECKS and mathematical trace are immutable."""
from pathlib import Path
import shutil
import sys
import tempfile

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(UNIT/'tools'))
from validate import run
from reproduction_io import dump,sha,load


def main():
    assert not (HERE/'CHECKS.json').exists()
    changes=[('lost_native_mapping',"allowed = {role, VICON_ROLE_NAMES[role]} if case['system']=='Vicon' else {role}","allowed = {role}"),
             ('swapped_roles',"VICON_ROLE_NAMES = {'M2': 'MOS2', 'R.M.Finger1': 'RMD1'}","VICON_ROLE_NAMES = {'M2': 'RMD1', 'R.M.Finger1': 'MOS2'}")]
    with tempfile.TemporaryDirectory(prefix='dispersion_label_') as t:
        work=Path(t)/'LabProject/non2run';work.mkdir(parents=True)
        shutil.copytree(UNIT/'tools',work/'tools',ignore=shutil.ignore_patterns('__pycache__'))
        (work/'tests').mkdir();shutil.copy2(UNIT/'tests/test_task_dispersion.py',work/'tests/test_task_dispersion.py')
        for folder in ('task_dispersion','dispersion_statistics'):
            d=work/'verification'/folder;d.mkdir(parents=True)
            shutil.copy2(UNIT/'verification'/folder/'checks.py',d/'checks.py')
        shutil.copy2(HERE.parent/'validate.py',work/'verification/task_dispersion/validate.py')
        baseline={c:run(work,c) for c in ('repo','checks')};dump(HERE/'M0.json',baseline)
        assert all(r['exit_code']==0 for r in baseline.values())
        mutants=[]
        path=work/'tools/task_dispersion_run.py';original=path.read_bytes()
        for name,old,new in changes:
            s=original.decode('utf-8');assert s.count(old)==1
            path.write_text(s.replace(old,new),encoding='utf-8',newline='\n')
            result=dict(name=name)
            for c in ('repo','checks'):
                r=run(work,c)
                r['new_assertions']=sorted(set(r['assertions'])-set(baseline[c]['assertions']))
                r['new_errors']=sorted(set(r['errors'])-set(baseline[c]['errors']))
                result[c]=r
            result['killed_by_assertion']=bool(result['repo']['new_assertions'] or result['checks']['new_assertions'])
            mutants.append(result);path.write_bytes(original)
    paths=[UNIT/'tools/task_dispersion_run.py',UNIT/'tests/test_task_dispersion.py',HERE/'SPEC.md']
    result=dict(baseline=baseline,mutants=mutants,m0_reds_subtracted=True,
        all_discriminated=all(r['killed_by_assertion'] and not r['repo']['new_errors'] and not r['checks']['new_errors'] for r in mutants),
        sources={p.relative_to(UNIT).as_posix():sha(p) for p in paths},mathematics_changed=False)
    dump(HERE/'CHECKS.json',result)
    dump(HERE/'REGRESSION.json',run(UNIT,'full'))
    assert result['all_discriminated']
    print('PASS_INCREMENTAL_LABEL_MAPPING_M0_AND_MUTATIONS')


if __name__=='__main__':main()
