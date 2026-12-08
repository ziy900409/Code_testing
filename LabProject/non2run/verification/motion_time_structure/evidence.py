"""Run M0, related repository tests and assertion-only mutations in scratch copies."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import sha


def run(cmd, cwd):
    p = subprocess.run([sys.executable, '-B', *cmd], cwd=cwd, capture_output=True, text=True)
    import re
    log = p.stdout+p.stderr
    match = re.search(r'Ran (\d+) tests?', log)
    failure = re.search(r'failures=(\d+)', log)
    error = re.search(r'errors=(\d+)', log)
    return dict(exit=p.returncode, tests=int(match[1]) if match else None,
        failures=int(failure[1]) if failure else 0, errors=int(error[1]) if error else 0, log=log)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', type=Path, required=True)
    out = ap.parse_args().output
    out.mkdir(exist_ok=False)
    mutations = [
        ('speed_fs', 'axis=1)*fs', 'axis=1)/fs'),
        ('unit_scale', 'raw*length_to_mm', 'raw'),
        ('centroid_sum', 'filtered[:, :, :2].mean(axis=1)', 'filtered[:, :, :2].sum(axis=1)'),
        ('z_as_horizontal', 'filtered[:, :, :2]', 'filtered[:, :, 1:]'),
        ('fraction_complement', 'float((~moving).mean())', 'float(moving.mean())'),
        ('threshold_equality', 'moving = s > threshold', 'moving = s >= threshold'),
        ('minimum_move', '(b-a)/fs < minimum-1e-12', '(b-a)/fs > minimum+1e-12'),
        ('gap_rule', '(b-a)/fs < gap-1e-12', '(b-a)/fs > gap+1e-12'),
        ('offset', '[offset+a, offset+b]', '[a, b]'),
        ('exposure', 'exposure_s=len(s)/fs', 'exposure_s=(len(s)+1)/fs'),
        ('median_to_mean', 'np.median(s[moving])', 'np.mean(s[moving])'),
        ('residual_gate', 'np.any(residual < 0)', 'False'),
        ('score_gate', "(config['score_gate'] != 'OPEN_VALIDATED_AND_FIXED'\n            or not config.get('independent_threshold_validation'))", 'False'),
    ]
    rows = []
    with tempfile.TemporaryDirectory(prefix='motion_time_mutation_') as temp:
        scratch = Path(temp)/'unit'
        shutil.copytree(UNIT/'tools', scratch/'tools', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(HERE, scratch/'verification/motion_time_structure', ignore=shutil.ignore_patterns('__pycache__', 'evidence_*'))
        shutil.copytree(UNIT/'tests', scratch/'tests', ignore=shutil.ignore_patterns('__pycache__'))
        module = scratch/'tools/motion_time_structure.py'
        original = module.read_text(encoding='utf-8')
        for label, old, new in [('M0', '', ''), *mutations]:
            assert not old or old in original, label
            module.write_text(original.replace(old, new) if old else original, encoding='utf-8')
            check = run(['verification/motion_time_structure/checks.py'], scratch)
            repo = run(['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_motion_time_structure.py'], scratch)
            rows.append(dict(mutant=label, checks=check, repository=repo))
        module.write_text(original, encoding='utf-8')
        dependency = scratch/'tools/performance_motion.py'
        baseline = dependency.read_text(encoding='utf-8')
        for label, old, new in [
            ('CR1_correction', 'len(levels)/(len(levels)-1) * (n-1)/(n-k)', '1.'),
            ('family_8', 'dict(A1=8,', 'dict(A1=6,'),
        ]:
            assert old in baseline
            dependency.write_text(baseline.replace(old, new), encoding='utf-8')
            check = run(['verification/motion_time_structure/checks.py'], scratch)
            repo = run(['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_motion_time_structure.py'], scratch)
            rows.append(dict(mutant=label, checks=check, repository=repo))
        dependency.write_text(baseline, encoding='utf-8')
        module.write_text(original, encoding='utf-8')
    for row in rows:
        row['assertion_killed'] = row['checks']['failures'] > 0 and row['checks']['errors'] == 0
        row['classification'] = 'baseline' if row['mutant'] == 'M0' else 'killed' if row['assertion_killed'] else 'survived'
    result = dict(rows=rows, source_sha256=sha(UNIT/'tools/motion_time_structure.py'),
        suites_share_acceptance_cases=True, references_are_independent_ba_run_scan_and_statsmodels=True)
    (out/'MUTATIONS.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    regression = run(['-m', 'unittest', 'discover', '-s', 'tests'], UNIT)
    (out/'REGRESSION.json').write_text(json.dumps(regression, indent=2), encoding='utf-8')
    print('ENGINEERING_EVIDENCE_WRITTEN')


if __name__ == '__main__':
    main()
