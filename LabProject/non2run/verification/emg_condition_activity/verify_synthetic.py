"""Synthetic M0/mutations; no participant-bearing inputs or outputs."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

UNIT = Path(__file__).resolve().parents[2]
MUTANTS = {
    'trial_sum_instead_of_mean': ('float(good[value_col].mean())', 'float(good[value_col].sum())'),
    'ratio_inversion': ('np.log2(c)-np.log2(b)', 'np.log2(b)-np.log2(c)'),
    'zero_baseline_gate_removed': ('b <= 0 or c <= 0', 'b < 0 or c < 0'),
    'multiplicity_family_wrong': ('FAMILY = 96', 'FAMILY = 24'),
}


def main():
    results = []
    with tempfile.TemporaryDirectory(prefix='condition_activity_synthetic_') as tmp:
        root = Path(tmp)
        (root/'tools').mkdir()
        (root/'tests').mkdir()
        for name in ('emg_condition_activity.py','emg_cohort.py'):
            shutil.copyfile(UNIT/'tools'/name, root/'tools'/name)
        shutil.copyfile(UNIT/'tests/test_emg_condition_activity.py', root/'tests/test_emg_condition_activity.py')
        target = root/'tools/emg_condition_activity.py'
        original = target.read_text(encoding='utf-8')
        for name, mutation in [('M0', None), *MUTANTS.items()]:
            text = original
            if mutation:
                before, after = mutation
                if text.count(before) != 1:
                    raise ValueError('MUTATION_ANCHOR_NOT_UNIQUE')
                text = text.replace(before, after)
            target.write_text(text, encoding='utf-8')
            r = subprocess.run([sys.executable, '-B', str(root/'tests/test_emg_condition_activity.py')], capture_output=True, text=True)
            output = r.stdout+r.stderr
            failures = re.search(r'failures=(\d+)', output)
            errors = re.search(r'errors=(\d+)', output)
            count = re.search(r'Ran (\d+) tests', output)
            row = dict(case=name, tests=int(count[1]) if count else 0, exit_code=r.returncode,
                       assertion_failures=int(failures[1]) if failures else 0,
                       errors=int(errors[1]) if errors else 0)
            # A crash is disclosed, never called a successfully killed mutant.
            row['accepted'] = (r.returncode == 0 and row['tests'] > 0) if name == 'M0' else (row['assertion_failures'] > 0 and row['errors'] == 0)
            results.append(row)
            print(json.dumps(row), flush=True)
    Path(__file__).with_name('CHECKS.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
    return 0 if all(row['accepted'] for row in results) else 1


if __name__ == '__main__':
    sys.exit(main())
