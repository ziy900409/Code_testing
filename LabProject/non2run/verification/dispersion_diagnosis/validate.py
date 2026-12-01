"""Synthetic-only M0/mutation/regr; never generate or overwrite earlier evidence."""
import io,json,shutil,subprocess,sys,tempfile,unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,sha

MUTANTS=[
 ('population_denominator','len(data) - 1','len(data)'),
 ('missing_centroid_weight','between += len(members) * np.outer(delta, delta)','between += np.outer(delta, delta)'),
 ('wrong_variance_share','np.trace(between) / trace','np.trace(within) / trace'),
 ('steps_l1_not_euclidean','return np.linalg.norm(np.diff(points, axis=0), axis=1)','return np.sum(np.abs(np.diff(points, axis=0)), axis=1)'),
 ('squared_pair_distance','np.linalg.norm(points[:, a] - points[:, b], axis=1)','np.sum((points[:, a] - points[:, b])**2, axis=1)'),
 ('inverse_frame_transform','basis @ (first - tip)','basis.T @ (first - tip)'),
 ('wrong_mouse_anchor','basis @ (first - tip)','basis @ (origin - tip)'),
 ('omit_frame_transform','basis @ (first - tip)','first - tip')]


def child(column):
    measured={}
    class Result(unittest.TextTestResult):
        def stopTest(self,test):measured[test.id()]=getattr(test,'measurement',{});super().stopTest(test)
    if column in ('repo','full'):
        suite=unittest.defaultTestLoader.discover(str(UNIT/'tests'),pattern='test_dispersion_diagnostics.py' if column=='repo' else 'test*.py')
    else:
        sys.path.insert(0,str(HERE));from checks import Checks
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    stream=io.StringIO();r=unittest.TextTestRunner(stream=stream,resultclass=Result).run(suite)
    result=dict(run=r.testsRun,assertions=[t.id() for t,_ in r.failures],errors=[t.id() for t,_ in r.errors],skipped=len(r.skipped),measurements=measured)
    if not r.wasSuccessful():result['detail']=stream.getvalue().replace(str(UNIT),'<unit>')
    print(json.dumps(result));return 0 if r.wasSuccessful() else 1


def run(unit,column):
    p=subprocess.run([sys.executable,'-B',str(unit/'verification/dispersion_diagnosis/validate.py'),'--child',column],cwd=unit,capture_output=True,encoding='utf-8')
    try:r=json.loads(p.stdout)
    except ValueError:r=dict(run=0,assertions=[],errors=['runner_crash'],detail=p.stderr)
    r['exit_code']=p.returncode;return r


def main():
    assert not (HERE/'CHECKS.json').exists()
    paths=[UNIT/'tools/dispersion_diagnostics.py',UNIT/'tests/test_dispersion_diagnostics.py',HERE/'SPEC.md',HERE/'checks.py']
    sources={p.relative_to(UNIT).as_posix():sha(p) for p in paths}
    mutants=[]
    with tempfile.TemporaryDirectory(prefix='dispersion_diagnosis_') as t:
        work=Path(t)/'LabProject/non2run';work.mkdir(parents=True)
        shutil.copytree(UNIT/'tools',work/'tools',ignore=shutil.ignore_patterns('__pycache__'))
        (work/'tests').mkdir();shutil.copy2(UNIT/'tests/test_dispersion_diagnostics.py',work/'tests/test_dispersion_diagnostics.py')
        folder=work/'verification/dispersion_diagnosis';folder.mkdir(parents=True)
        for n in ('checks.py','validate.py'):shutil.copy2(HERE/n,folder/n)
        baseline={c:run(work,c) for c in ('repo','checks')};dump(HERE/'M0.json',baseline)
        assert all(r['exit_code']==0 for r in baseline.values())
        path=work/'tools/dispersion_diagnostics.py';original=path.read_bytes()
        for name,old,new in MUTANTS:
            s=original.decode('utf-8');assert old in s
            path.write_text(s.replace(old,new),encoding='utf-8',newline='\n');record=dict(name=name)
            for c in ('repo','checks'):
                r=run(work,c);r['new_assertions']=sorted(set(r['assertions'])-set(baseline[c]['assertions']));r['new_errors']=sorted(set(r['errors'])-set(baseline[c]['errors']));record[c]=r
            record['killed_by_assertion']=bool(record['repo']['new_assertions'] or record['checks']['new_assertions'])
            mutants.append(record);path.write_bytes(original);print('MUTATION_COMPLETE',name,flush=True)
    result=dict(baseline=baseline,mutants=mutants,sources=sources,m0_reds_subtracted=True,sources_stable=all(sha(UNIT/p)==h for p,h in sources.items()),all_discriminated=all(r['killed_by_assertion'] and not r['repo']['new_errors'] and not r['checks']['new_errors'] for r in mutants))
    dump(HERE/'CHECKS.json',result);dump(HERE/'REGRESSION.json',run(UNIT,'full'))
    assert result['all_discriminated'];print('PASS_NEW_DIAGNOSTIC_M0_AND_MUTATIONS')


if __name__=='__main__':raise SystemExit(child(sys.argv[2]) if len(sys.argv)>1 and sys.argv[1]=='--child' else main())
