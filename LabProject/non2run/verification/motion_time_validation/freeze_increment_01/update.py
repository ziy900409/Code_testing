"""Reuse unchanged numeric evidence; retest a strictly scoped packaging-only change."""
import ast
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parents[1]
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'));sys.path.insert(0, str(HERE))
from reproduction_io import load, dump, sha
from engineering import suite


def main():
    prior = HERE/'evidence_04';out = HERE/'evidence_05'
    run = load(prior/'run.json')
    changed = {n for n,h in run['sources'].items() if sha(UNIT/n) != h}
    expected = {'tools/motion_time_validation_run.py', 'verification/motion_time_validation/pipeline_smoke.py'}
    assert changed == expected, changed
    before_path = HERE/'freeze_increment_01/motion_time_validation_run.py'
    assert sha(before_path) == run['sources']['tools/motion_time_validation_run.py']
    old = ast.parse(before_path.read_text(encoding='utf-8'));new = ast.parse((UNIT/'tools/motion_time_validation_run.py').read_text(encoding='utf-8'))
    old_functions = {n.name:ast.dump(n, include_attributes=False) for n in old.body if isinstance(n, ast.FunctionDef)}
    new_functions = {n.name:ast.dump(n, include_attributes=False) for n in new.body if isinstance(n, ast.FunctionDef)}
    changed_functions = [n for n in old_functions if old_functions[n] != new_functions[n]]
    assert changed_functions == ['freeze'], changed_functions
    smoke = load(HERE/'cli_smoke_04/checks.json')
    assert smoke['status'] == 'PASS_SYNTHETIC_C3D_CLI_SMOKE'
    assert any(r['case'] == 'execute_frozen_reference_entry' and r['passed'] for r in smoke['rows'])
    shutil.copytree(prior, out, ignore=shutil.ignore_patterns('run.json', 'regression.json'))
    regression = suite(['-m', 'unittest', 'discover', '-s', 'tests'], UNIT)
    dump(out/'regression.json', regression);assert regression['exit_code'] == 0
    numeric_files = {p.name:sha(p) for p in prior.glob('*.json') if p.name not in ('run.json', 'regression.json')}
    for name,digest in numeric_files.items():assert sha(out/name) == digest
    for name,digest in load(out/'mutations.json')['baseline_sources_sha256'].items():
        assert sha(UNIT/'tools'/name) == digest
    dump(out/'packaging_increment.json', dict(prior_run_sha256=sha(prior/'run.json'),
        changed_sources=sorted(changed), changed_production_functions=changed_functions,
        numeric_kernels_unchanged=True, numeric_evidence_files_reused_byte_exact=numeric_files,
        mutation_results_reused_on_identical_kernel_bytes=True,
        frozen_cli_smoke_sha256=sha(HERE/'cli_smoke_04/checks.json'),
        current_full_regression_passed=True))
    run['sources'] = {name:sha(UNIT/name) for name in run['sources']}
    run['regression_tests'] = regression['tests'];run['packaging_increment'] = 'packaging_increment.json'
    run['numeric_evidence_reuse'] = 'BYTE_EXACT_FROM_EVIDENCE_04_IDENTICAL_NUMERIC_KERNELS'
    dump(out/'run.json', run)
    print('PASS_PACKAGING_INCREMENT_IDENTICAL_NUMERIC_EVIDENCE')


if __name__ == '__main__':main()
