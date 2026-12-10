"""Synthetic checks and scratch-only mutants; no real source data or file edits."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[2]


def suite(argv, cwd):
    p = subprocess.run([sys.executable,'-B',*argv],cwd=cwd,capture_output=True,text=True,encoding='utf-8',errors='replace')
    log = p.stdout+p.stderr
    ran = re.search(r'Ran (\d+) tests?',log)
    failures = re.search(r'failures=(\d+)',log);errors = re.search(r'errors=(\d+)',log)
    return dict(tests=int(ran[1]) if ran else None,
        assertion_failures=int(failures[1]) if failures else 0,
        errors=int(errors[1]) if errors else (0 if ran else 1),exit_code=p.returncode,log=log)


def main():
    ap = argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    out = ap.parse_args().output.resolve();out.mkdir(exist_ok=False)
    production = UNIT/'tools/motion_time_robustness_signals.py';original = production.read_text(encoding='utf-8')
    source_sha = hashlib.sha256(production.read_bytes()).hexdigest()
    changes = [
        ('unit_scale','raw*length_to_mm','raw'),
        ('centroid_sum','.mean(axis=1)','.sum(axis=1)'),
        ('z_as_horizontal','xy = filtered[:, :, :2]','xy = filtered[:, :, 1:]'),
        ('fs_division','axis=1)*fs','axis=1)/fs'),
        ('interval_origin','interval_indices=[lo, hi-1]','interval_indices=[0, hi-lo-1]'),
        ('exposure','exposure_s=len(speed)/fs','exposure_s=(len(speed)+1)/fs'),
        ('pair_ignored','xy = filtered[:, indices, :2].mean(axis=1)','xy = filtered[:, :, :2].mean(axis=1)'),
        ('residual_gate','or (residual < 0).any()','or False'),
        ('duplicate_subset','len(set(indices)) != len(indices)','False'),
        ('single_point_window','hi-lo < 2','hi-lo < 1'),
        ('force_odd_padding',"padtype=settings['padtype']","padtype='odd'"),
        ('double_filter','    # This full-set expression',"    filtered = signal.sosfiltfilt(sos, filtered, axis=0, padtype=f['padtype'], padlen=f['padlen'])\n    # This full-set expression"),
        ('adapt_nyquist',"        raise UnsupportedFilterError('FILTER_NOT_SUPPORTED_BY_NATIVE_FS')","        f['cutoff_hz'] = fs/3"),
        ('adapt_length',"        raise UnsupportedFilterError('FILTER_NOT_SUPPORTED_BY_WINDOW_LENGTH')","        f['padlen'] = frames-1"),
        ('numeric_failure_hidden','except UnsupportedFilterError as exc:','except ValueError as exc:'),
        ('branch_identity',"dict(id=branch['id'], status=","dict(id='baseline', status="),
        ('output_finite_gate',"if not np.isfinite(filtered).all() or not np.isfinite(speed).all():","if False:"),
    ]
    test_names = ['test_motion_time_robustness_signals.py']
    for path in sorted((UNIT/'tests').glob('test_*.py')):
        if path.name not in test_names and 'motion_time_robustness_signals' in path.read_text(encoding='utf-8-sig'):
            test_names.append(path.name)
    rows = []
    with tempfile.TemporaryDirectory(prefix='robustness_signal_mutants_') as temp:
        scratch = Path(temp)/'unit'
        shutil.copytree(UNIT/'tools',scratch/'tools',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(HERE,scratch/'verification/motion_time_robustness/signals',ignore=shutil.ignore_patterns('__pycache__','evidence_*'))
        shutil.copyfile(HERE.parent/'PARAMETERS_PROPOSAL.json',scratch/'verification/motion_time_robustness/PARAMETERS_PROPOSAL.json')
        shutil.copytree(UNIT/'tests',scratch/'tests',ignore=shutil.ignore_patterns('__pycache__'))
        module = scratch/'tools/motion_time_robustness_signals.py'
        command = "import unittest;loader=unittest.TestLoader();suite=unittest.TestSuite();"+''.join(
            f"suite.addTests(loader.discover('tests',pattern={name!r}));" for name in test_names)+"result=unittest.TextTestRunner(verbosity=2).run(suite);raise SystemExit(0 if result.wasSuccessful() else 1)"
        for label,old,new in [('M0','',''),*changes]:
            assert not old or old in original,label
            module.write_text(original.replace(old,new) if old else original,encoding='utf-8',newline='\n')
            check = suite(['verification/motion_time_robustness/signals/checks.py'],scratch)
            repo = suite(['-c',command],scratch)
            killed = check['assertion_failures']>0 and check['errors']==0 and repo['assertion_failures']>0 and repo['errors']==0
            rows.append(dict(mutant=label,checks=check,repository=repo,
                classification='baseline' if label=='M0' else 'assertion_killed' if killed else 'SURVIVED_OR_ERROR'))
            print(label,rows[-1]['classification'],flush=True)
    assert hashlib.sha256(production.read_bytes()).hexdigest()==source_sha
    result = dict(source_sha256=source_sha,related_test_files=test_names,shared_acceptance_cases=True,
        independent_oracles='BA filtering; analytic translation/rotation; scalar axis/exposure',rows=rows)
    with (out/'mutations.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False)
    assert rows[0]['checks']['exit_code']==rows[0]['repository']['exit_code']==0
    assert all(r['classification']=='assertion_killed' for r in rows[1:])
    print('PASS_SIGNALS_ENGINEERING',len(rows)-1,flush=True)


if __name__ == '__main__':main()
