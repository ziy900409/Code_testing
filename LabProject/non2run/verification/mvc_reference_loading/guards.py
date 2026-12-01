"""New baseline gates only; old fixed-HEAD guards and seals are never rewritten."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
BASE = 'e5ed1807872a3646436b3f1b133f33e598a034b9'
sys.path.insert(0, str(UNIT / 'tools'))
from official_reexport import file_hash, check_manifest


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO)


def recorded_bytes(revision):
    manifests = [load(HERE / 'EVIDENCE_HASHES.json'), load(HERE / 'CHECKS.json')['sources']]
    for manifest in manifests:
        for name, digest in manifest.items():
            path = 'LabProject/non2run/' + name.replace('\\', '/')
            assert hashlib.sha256(git('show', revision + ':' + path)).hexdigest() == digest, path
    # Also compare the seal's own bytes (self-hashing is intentionally excluded).
    path = 'LabProject/non2run/verification/mvc_reference_loading/EVIDENCE_HASHES.json'
    assert git('show', revision + ':' + path) == (HERE / 'EVIDENCE_HASHES.json').read_bytes()
    print('PASS recorded evidence and source hashes equal ' + (revision or 'index') + ' bytes.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--index-only', action='store_true')
    parser.add_argument('--commit-only', action='store_true')
    args = parser.parse_args()
    if args.index_only or args.commit_only:
        recorded_bytes('HEAD' if args.commit_only else '')
        return
    assert args.data_root and args.report
    root, report = args.data_root.resolve(), args.report.resolve()
    assert report.parent == root / '6.Reproducibility' and not report.is_relative_to(REPO)
    assert git('rev-parse', 'HEAD').decode().strip() == BASE
    assert not (report / 'INCOMPLETE').exists()
    assert check_manifest(report, load(report / 'FINAL_HASHES.json'))['passed']
    assert check_manifest(UNIT, load(report / 'run.json')['source_hashes'])['passed']
    assert load(report / 'sources_before.json') == load(report / 'sources_after.json')
    for name, original in load(report / 'sources_before.json').items():
        path = root / name
        assert path.stat().st_size == original['size'] and path.stat().st_mtime_ns == original['mtime_ns']
        assert file_hash(path) == original['sha256']
    old = UNIT / 'verification/mvc_reference'
    assert check_manifest(old, load(old / 'EVIDENCE_HASHES.json'))['passed']
    assert check_manifest(UNIT, load(old / 'CHECKS.json')['sources'])['passed']
    # Evidence is checked above as raw bytes. Existing code may have Git's CRLF filter.
    docs = {'PROGRESS.md', 'REPRODUCTION_PLAN.md', 'CORTEX_TIMING_DECISIONS.md', 'ANALYSIS_ENVIRONMENT.md'}
    prior = git('ls-tree', '-r', '--name-only', BASE, 'LabProject/non2run').decode().splitlines()
    for name in prior:
        if name.removeprefix('LabProject/non2run/') not in docs:
            if (REPO / name).read_bytes() != git('show', BASE + ':' + name):
                filtered = git('hash-object', '--path=' + name, name).strip()
                assert filtered == git('rev-parse', BASE + ':' + name).strip(), name
    modified = set(git('diff', '--name-only', BASE).decode().splitlines())
    untracked = set(git('ls-files', '--others', '--exclude-standard').decode().splitlines())
    changed = sorted(modified | untracked)
    permitted = {f'LabProject/non2run/{d}' for d in docs} | {
        'LabProject/non2run/tools/mvc_reference_loading.py',
        'LabProject/non2run/tests/test_mvc_reference_loading.py'}
    assert all(p in permitted or p.startswith('LabProject/non2run/verification/mvc_reference_loading/') for p in changed)
    assert not git('diff', '--name-only', '--diff-filter=D', BASE).strip()
    baseline = root / '6.Reproducibility/mvc_reference_20261201_01'
    forbidden, numbers = set(), set()
    for trial in load(baseline / 'selection.json'):
        forbidden.add(trial['identity'])
        forbidden.update(PureWindowsPath(v).name for v in trial['sources'].values())
    for table in load(baseline / 'mvc_tables.json'):
        forbidden.update(table['requested_channels'])
        forbidden.update(table['audit']['channels'])
        for cell in table['cells']:
            value = cell['cached_value']
            if isinstance(value, float) and not value.is_integer():
                numbers.add(Decimal(str(value)))
            if isinstance(value, str) and value.endswith('.xlsx'):
                forbidden.add(PureWindowsPath(value).name)
    for name in changed:
        assert Path(name).suffix in {'.py', '.md', '.json'}
        content = (REPO / name).read_bytes().decode('utf-8', errors='strict')
        assert '\ufffd' not in content
        assert not any(token and token in content for token in forbidden), name
        tokens = re.findall(r'(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])', content)
        assert not any(Decimal(t) in numbers for t in tokens), name
        if Path(name).suffix == '.json':
            json.loads(content)
    checks = load(HERE / 'CHECKS.json')
    assert checks['all_discriminated'] and checks['sources_stable']
    assert check_manifest(UNIT, checks['sources'])['passed']
    regression = load(HERE / 'REGRESSION.json')
    assert regression['exit_code'] == 0 and not regression['failures'] and not regression['errors']
    independent = load(report / 'independent_verification.json')
    assert independent['passed'] and independent['method_approval'] == 'NONE'
    assert not independent['real_imvc_computed']
    for table in load(report / 'source_chains.json'):
        assert not table['chain']['formal_usable'] and table['chain']['code_status'] == 'unresolved'
        expected_reason = 'mapping_unresolved' if table['loaded']['denominator_candidate'] else 'invalid_reference'
        assert table['chain']['alignment']['reason'] == expected_reason
        assert table['diagnostic_only']['diagnostic_passed'] and not table['diagnostic_only']['formal_usable']
    official = root / '6.Reproducibility/official_reexport_20261201_01/official_reexport/ATTEMPT_RESULT.json'
    comparisons = load(official)['comparisons']
    assert len(comparisons) == 5 and all(v == 'NOT_RUN_NO_OFFICIAL_EXPORT' for v in comparisons.values())
    result = dict(baseline_head=BASE, utf8_strict=True, changes_under_non2run=True,
        selected_identifiers_and_saved_numeric_tokens_absent=True,
        legacy_git_objects_and_raw_mvc_evidence_unchanged=True, current_source_hashes=True,
        legacy_eol_scope='Existing Git filters only; no worktree rewrites. Old evidence raw bytes and new index/commit bytes checked separately.',
        old_study_files_including_incomplete_unchanged=True,
        old_study_files_checked=len([p for p in load(report / 'sources_before.json') if p.startswith('6.Reproducibility')]),
        old_seals_checked=len(load(report / 'old_seals.json')),
        source_hash_size_mtime_unchanged=True, independent_verification_passed=True,
        formula_rejection_and_unresolved_provenance_preserved=True,
        no_method_approval_or_real_normalization=True, official_five_not_run_unchanged=True,
        byte_gate='Run --index-only after staging and --commit-only after committing; both read-only.',
        privacy_scope='Selected identifiers/exact numeric tokens plus manual source review, not universal disclosure proof.',
        seal_scope='Stored artifacts only; pre-existing external-document source drift remains unresolved.')
    (HERE / 'GUARDS.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8', newline='\n')
    paths = [p for p in HERE.iterdir() if p.is_file() and p.name != 'EVIDENCE_HASHES.json']
    paths += [UNIT / d for d in docs]
    paths += [UNIT / 'tools/mvc_reference_loading.py', UNIT / 'tests/test_mvc_reference_loading.py']
    manifest = {str(p.relative_to(UNIT)): file_hash(p) for p in sorted(paths)}
    (HERE / 'EVIDENCE_HASHES.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('PASS new baseline guards, old/new seals, source states, UTF-8 and data isolation.')


if __name__ == '__main__':
    main()
