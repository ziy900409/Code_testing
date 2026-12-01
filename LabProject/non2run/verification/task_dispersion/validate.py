"""New synthetic evidence only. M0 and every mutant run in disposable copies."""
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,sha

MUTANTS=[
 ('start_off_by_one','task_dispersion.py','start = integer(start_1based) - 1','start = integer(start_1based)'),
 ('invalid_residual_ignored','task_dispersion.py','np.any(residual < 0)','False'),
 ('population_covariance','task_dispersion.py','np.cov(xy, rowvar=False, ddof=1)','np.cov(xy, rowvar=False, ddof=0)'),
 ('inverse_axis_ratio','task_dispersion.py',"float(semiaxes[0] / semiaxes[1])","float(semiaxes[1] / semiaxes[0])"),
 ('filter_cutoff_not_forwarded','task_dispersion.py',"f['cutoff_hz'], 'lowpass'","f['cutoff_hz'] * .8, 'lowpass'"),
 ('relative_addition','task_dispersion.py','filtered[:, 0, :] - filtered[:, 1, :]','filtered[:, 0, :] + filtered[:, 1, :]'),
 ('lost_failed_expected_job','task_dispersion_run.py',"selected=original['system']=='Vicon' or bool(original['staging_links'])","selected=False"),
 ('trial_sum_not_mean','dispersion_statistics.py',"mean = float(np.mean([r['value'] for r in members]))","mean = float(np.sum([r['value'] for r in members]))"),
 ('missing_trial_silently_allowed','dispersion_statistics.py','set(actual_keys) != set(expected_keys)','False'),
 ('subjects_conditions_exchanged','dispersion_statistics.py',"within='condition', subject='subject'","within='subject', subject='condition'"),
 ('paired_test_as_independent','dispersion_statistics.py',"stats.ttest_rel(matrix[:, a], matrix[:, b], alternative='two-sided')","stats.ttest_ind(matrix[:, a], matrix[:, b], alternative='two-sided')"),
 ('bonferroni_omitted','dispersion_statistics.py',"min(family_size * float(result.pvalue), 1.0)","float(result.pvalue)"),
 ('subject_pairing_reversed','dispersion_statistics.py',"stats.ttest_rel(matrix[:, a], matrix[:, b], alternative='two-sided')","stats.ttest_rel(matrix[:, a], matrix[::-1, b], alternative='two-sided')"),
]


def child(column):
    measurements={}
    class Result(unittest.TextTestResult):
        def stopTest(self,test):
            measurements[test.id()]=getattr(test,'measurement',{})
            super().stopTest(test)
    if column in ('repo','full'):
        suite=unittest.defaultTestLoader.discover(str(UNIT/'tests'),pattern='test_task_dispersion.py' if column=='repo' else 'test*.py')
    else:
        suite=unittest.TestSuite()
        for folder in ('task_dispersion','dispersion_statistics'):
            spec=importlib.util.spec_from_file_location('new_'+folder,UNIT/'verification'/folder/'checks.py')
            mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(mod.Checks))
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,resultclass=Result).run(suite)
    record=dict(run=result.testsRun,assertions=[t.id() for t,_ in result.failures],errors=[t.id() for t,_ in result.errors],
                skipped=len(result.skipped),measurements=measurements)
    if not result.wasSuccessful():record['detail']=stream.getvalue().replace(str(UNIT),'<unit>')
    print(json.dumps(record));return 0 if result.wasSuccessful() else 1


def run(unit,column):
    p=subprocess.run([sys.executable,'-B',str(unit/'verification/task_dispersion/validate.py'),'--child',column],cwd=unit,capture_output=True,encoding='utf-8')
    try:r=json.loads(p.stdout)
    except ValueError:r=dict(run=0,assertions=[],errors=['runner_crash'],detail=p.stderr)
    r['exit_code']=p.returncode;return r


def main():
    assert not (HERE/'CHECKS.json').exists(),'Preserve baseline; use new incremental destination.'
    paths=[UNIT/'tools'/n for n in ('task_dispersion.py','task_dispersion_run.py','dispersion_statistics.py','dispersion_plotting.py')]
    paths += [UNIT/'tests/test_task_dispersion.py',HERE/'IMPLEMENTATION_SPEC.md',UNIT/'verification/dispersion_statistics/SPEC.md',
              HERE/'checks.py',UNIT/'verification/dispersion_statistics/checks.py']
    sources={p.relative_to(UNIT).as_posix():sha(p) for p in paths}
    mutants=[]
    with tempfile.TemporaryDirectory(prefix='dispersion_M0_') as t:
        work=Path(t)/'LabProject/non2run';work.mkdir(parents=True)
        shutil.copytree(UNIT/'tools',work/'tools',ignore=shutil.ignore_patterns('__pycache__'))
        (work/'tests').mkdir();shutil.copy2(UNIT/'tests/test_task_dispersion.py',work/'tests/test_task_dispersion.py')
        for folder in ('task_dispersion','dispersion_statistics'):
            dest=work/'verification'/folder;dest.mkdir(parents=True)
            shutil.copy2(UNIT/'verification'/folder/'checks.py',dest/'checks.py')
        shutil.copy2(HERE/'validate.py',work/'verification/task_dispersion/validate.py')
        baseline={c:run(work,c) for c in ('repo','checks')}
        dump(HERE/'M0.json',baseline)
        if any(r['exit_code'] for r in baseline.values()):print('FAIL_M0_RETAINED');return 1
        for name,file,old,new in MUTANTS:
            path=work/'tools'/file;original=path.read_bytes();s=original.decode('utf-8');assert s.count(old)==1,name
            path.write_text(s.replace(old,new),encoding='utf-8',newline='\n')
            r=dict(name=name,file=file)
            for c in ('repo','checks'):
                q=run(work,c)
                q['new_assertions']=sorted(set(q['assertions'])-set(baseline[c]['assertions']))
                q['new_errors']=sorted(set(q['errors'])-set(baseline[c]['errors']))
                r[c]=q
            r['killed_by_assertion']=bool(r['repo']['new_assertions'] or r['checks']['new_assertions'])
            mutants.append(r);path.write_bytes(original)
            print('MUTATION_COMPLETE',name,flush=True)
    result=dict(baseline=baseline,mutants=mutants,sources=sources,m0_reds_subtracted=True,
        sources_stable=all(sha(UNIT/p)==h for p,h in sources.items()),
        all_discriminated=all(r['killed_by_assertion'] and not r['repo']['new_errors'] and not r['checks']['new_errors'] for r in mutants))
    dump(HERE/'CHECKS.json',result)
    dump(HERE/'REGRESSION.json',run(UNIT,'full'))
    print('PASS_NEW_SCIENTIFIC_IMPLEMENTATION' if result['all_discriminated'] else 'FAIL_NEW_SCIENTIFIC_IMPLEMENTATION')
    return 0 if result['all_discriminated'] else 1


if __name__=='__main__':
    raise SystemExit(child(sys.argv[2]) if len(sys.argv)>1 and sys.argv[1]=='--child' else main())
