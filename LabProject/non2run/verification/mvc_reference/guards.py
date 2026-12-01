"""Read-only real seals plus repository scope/UTF-8/privacy/source acceptance gates."""
import argparse
from decimal import Decimal
import json
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from official_reexport import file_hash, check_manifest
from inspect_baseline import load, verify


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO, text=True, encoding='utf-8').splitlines()


def main():
    parser = argparse.ArgumentParser()
    for name in ['data-root', 'baseline', 'report']: parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    root, baseline, report = args.data_root.resolve(), args.baseline.resolve(), args.report.resolve()
    assert baseline.is_relative_to(root / '6.Reproducibility')
    assert report.is_relative_to(root / '6.Reproducibility') and not report.is_relative_to(REPO)
    assert git('rev-parse', 'HEAD') == ['3e86dd6cc0dce62d72a11921422858e485000097']
    verify(root, baseline)
    assert not (report / 'INCOMPLETE').exists()
    assert check_manifest(report, load(report / 'FINAL_HASHES.json'))['passed']
    assert check_manifest(UNIT, load(report / 'run.json')['source_hashes'])['passed']
    assert file_hash(baseline / 'FINAL_HASHES.json') == load(report / 'run.json')['baseline_seal_sha256']
    assert load(report / 'sources_before.json') == load(report / 'sources_after.json')
    for name, state in load(report / 'sources_before.json').items():
        path = root / name
        assert file_hash(path) == state['sha256']
        assert path.stat().st_size == state['size'] and path.stat().st_mtime_ns == state['mtime_ns']
    independent = load(report / 'independent_verification.json')
    assert independent['old_manifest'] == load(baseline / 'FINAL_HASHES.json')
    assert independent['candidate_ast_equal'] and not independent['real_imvc_computed']
    assert independent['method_approval'] == 'NONE'
    for result in independent['tables']:
        assert result['original_cells_equal'] and result['original_bytes_equal']
        for channel in result['channels']:
            assert channel['cache_finite_positive'] and channel['cache_equals_decimal_max']
            assert channel['all_source_tokens_numeric'] and channel['pandas_equals_decimal'] and channel['pandas_equals_cache']
            if channel['formula'] is not None:
                assert channel['formula_supported'] and channel['range_exact'] and channel['strict_formula_rejected']
        if not result['strict_audit']['passed']:
            assert result['strict_alignment']['reason'] == 'invalid_reference'
    # Artifact seals only; historical external-source failures are not silently upgraded.
    seals = 0
    for stage in (root / '6.Reproducibility').iterdir():
        if not stage.is_dir(): continue
        for filename in ['FINAL_HASHES.json', 'output_hashes.json']:
            if (stage / filename).is_file():
                manifest = load(stage / filename)
                if isinstance(manifest, list):
                    manifest = {entry['path']: entry['sha256'] for entry in manifest}
                assert check_manifest(stage, manifest)['passed']
                seals += 1
    changed = sorted(set(git('diff', '--name-only', 'HEAD')) | set(git('ls-files', '--others', '--exclude-standard')))
    assert changed and all(p.startswith('LabProject/non2run/') for p in changed)
    assert all(Path(p).suffix in {'.py', '.md', '.json'} for p in changed)
    assert not git('diff', '--name-only', '--diff-filter=D', 'HEAD')
    tracked = git('diff', '--name-only', '--diff-filter=M', 'HEAD')
    allowed = {'PROGRESS.md', 'REPRODUCTION_PLAN.md', 'CORTEX_TIMING_DECISIONS.md', 'ANALYSIS_ENVIRONMENT.md'}
    assert all(p.removeprefix('LabProject/non2run/') in allowed for p in tracked)
    forbidden = set()
    numbers = set()
    for trial in load(baseline / 'selection.json'):
        forbidden.add(trial['identity'])
        forbidden.update(PureWindowsPath(v).name for v in trial['sources'].values())
    for table in load(baseline / 'mvc_tables.json'):
        forbidden.update(table['audit']['channels'])
        forbidden.update(table['requested_channels'])
        for cell in table['cells']:
            value = cell['cached_value']
            if isinstance(value, float) and not value.is_integer(): numbers.add(Decimal(str(value)))
            if isinstance(value, str) and value.endswith('.xlsx'): forbidden.add(PureWindowsPath(value).name)
    for name in changed:
        content = (REPO / name).read_bytes().decode('utf-8-sig', errors='strict')
        assert '\ufffd' not in content
        assert not any(token in content for token in forbidden if token), name
        numeric_tokens = re.findall(r'(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])', content)
        assert not any(Decimal(t) in numbers for t in numeric_tokens), name
        if Path(name).suffix == '.json': json.loads(content)
    checks = load(HERE / 'CHECKS.json')
    assert checks['all_discriminated'] and checks['sources_stable']
    assert check_manifest(UNIT, checks['sources'])['passed']
    regression = load(HERE / 'REGRESSION.json')
    assert not regression['failures'] and not regression['errors'] and regression['exit_code'] == 0
    official = root / '6.Reproducibility/official_reexport_20261201_01/official_reexport/ATTEMPT_RESULT.json'
    comparisons = load(official)['comparisons']
    assert len(comparisons) == 5 and all(v == 'NOT_RUN_NO_OFFICIAL_EXPORT' for v in comparisons.values())
    result = dict(utf8_strict=True, changes_under_non2run=True, allowed_extensions_only=True,
                  selected_identifiers_and_exact_numeric_tokens_absent=True,
                  legacy_tracked_code_and_evidence_unchanged=True, current_source_hashes=True,
                  study_seals_checked=seals, source_hash_size_mtime_unchanged=True,
                  strict_reference_rejection_preserved=True, no_method_approval=True,
                  official_five_comparisons_still_not_run=True,
                  privacy_scope='Selected names and exact saved numeric tokens plus manual review; not a universal proof against disclosure.',
                  seal_scope='Stored artifact manifests only; known historical external-document source failure remains unresolved.')
    (HERE / 'GUARDS.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    evidence = {p.name: file_hash(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.name != 'EVIDENCE_HASHES.json'}
    (HERE / 'EVIDENCE_HASHES.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    print('PASS UTF-8, isolation, source hashes, old/new artifact seals, strict rejection and NOT_RUN.')


if __name__ == '__main__': main()
