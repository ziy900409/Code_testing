"""Read-only seals/bytes/privacy gates plus one-time synthetic evidence sealing."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parents[1]
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(UNIT / 'tools'))
from preflight import BASE, STUDY, archive_state, sha
from history import read
from scaffold import TARGETS
from official_reexport import check_manifest

DOCS = {'PROGRESS.md', 'REPRODUCTION_PLAN.md', 'ANALYSIS_ENVIRONMENT.md', 'CORTEX_TIMING_DECISIONS.md'}
MODIFIED = DOCS | {'verification/kb-drafts/KB-WRITES.md'}
SEAL = HERE / 'EVIDENCE_HASHES.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO)


def recorded_bytes(revision):
    manifest = load(SEAL)
    for name, digest in manifest.items():
        path = 'LabProject/non2run/' + name
        assert hashlib.sha256(git('show', revision + ':' + path)).hexdigest() == digest, name
    name = SEAL.relative_to(REPO).as_posix()
    assert git('show', revision + ':' + name) == SEAL.read_bytes()
    print('PASS all recorded hashes match', 'HEAD' if revision else 'index', 'bytes.')


def verify():
    manifest = load(SEAL)
    assert all(sha(UNIT / p) == h for p, h in manifest.items())
    freeze = load(HERE / 'SPEC_FREEZE.json')
    for name in TARGETS:
        folder = UNIT / 'verification' / name
        assert sha(folder / 'SPEC.md') == freeze[name]
        checks = load(folder / 'CHECKS.json')
        assert checks['all_discriminated'] and checks['sources_stable']
        assert all(sha(UNIT / p) == h for p, h in checks['sources'].items())
    print('PASS sealed synthetic evidence and frozen SPEC/source hashes; no files written.')


def changes():
    modified = set(git('diff', '--name-only', BASE).decode().splitlines())
    untracked = set(git('ls-files', '--others', '--exclude-standard').decode().splitlines())
    return sorted(modified | untracked)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--index-only', action='store_true')
    parser.add_argument('--commit-only', action='store_true')
    args = parser.parse_args()
    if args.index_only or args.commit_only:
        recorded_bytes('HEAD' if args.commit_only else '')
        return
    if args.verify:
        verify()
        return
    assert not SEAL.exists(), 'Already sealed; do not overwrite baseline.'
    assert git('rev-parse', 'HEAD').decode().strip() == BASE
    summary = load(HERE / 'SUMMARY.json')
    assert summary['repo']['exit_code'] == 0 and not summary['repo']['failures'] and not summary['repo']['errors']
    assert not summary['real_imvc_computed'] and not summary['full_trial_reproduced']
    freeze = load(HERE / 'SPEC_FREEZE.json')
    for name in TARGETS:
        folder = UNIT / 'verification' / name
        assert sha(folder / 'SPEC.md') == freeze[name]
        checks = load(folder / 'CHECKS.json')
        assert checks['all_discriminated'] and checks['sources_stable'] and checks['m0_reds_subtracted']
        assert all(sha(UNIT / p) == h for p, h in checks['sources'].items())
        assert load(folder / 'SPEC_CHECKS.json')['all_discriminated']
        for r in checks['mutants']:
            assert r['killed_by_assertion'] and all(not r[c]['new_errors'] for c in ['repo', 'checks'])
    for path in [HERE / 'SOURCES.json', HERE / 'SUPPLEMENTAL_SOURCES.json']:
        for s in load(path)['sources']:
            raw, oid = read(s['path'])
            assert hashlib.sha256(raw).hexdigest() == s['sha256'] and oid == s['blob_hash']
    for s in load(HERE / 'CANDIDATE_CHECKS.json')['sources']:
        raw, oid = read(s['path'])
        assert hashlib.sha256(raw).hexdigest() == s['sha256'] and oid == s['blob_hash']
    # Existing source objects may have Git's historical CRLF filter. Never rewrite them.
    prior = git('ls-tree', '-r', '--name-only', BASE, 'LabProject/non2run').decode().splitlines()
    for name in prior:
        if name.removeprefix('LabProject/non2run/') in MODIFIED:
            continue
        assert (REPO / name).is_file(), name
        if (REPO / name).read_bytes() != git('show', BASE + ':' + name):
            assert git('hash-object', '--path=' + name, name).strip() == git('rev-parse', BASE + ':' + name).strip(), name
    old_seals = 0
    for manifest_path in (UNIT / 'verification').glob('*/EVIDENCE_HASHES.json'):
        if manifest_path == SEAL or manifest_path.parent.name in TARGETS:
            continue
        for name, digest in load(manifest_path).items():
            part = name.replace('\\', '/')
            target = UNIT / part if (UNIT / part).is_file() else manifest_path.parent / part
            target = target.resolve()
            assert target.is_relative_to(UNIT)
            if target.relative_to(UNIT).as_posix() not in MODIFIED:
                assert sha(target) == digest, 'Legacy immutable evidence hash mismatch.'
        old_seals += 1
    after = archive_state()
    assert after == load(HERE / 'PREFLIGHT.json')['archive_before'], 'Existing study archives changed.'
    archive_seals = 0
    for p in STUDY.rglob('FINAL_HASHES.json'):
        assert check_manifest(p.parent, load(p))['passed']
        archive_seals += 1
    official = STUDY / 'official_reexport_20261201_01/official_reexport/ATTEMPT_RESULT.json'
    comparisons = load(official)['comparisons']
    assert len(comparisons) == 5 and all(v == 'NOT_RUN_NO_OFFICIAL_EXPORT' for v in comparisons.values())
    baseline = STUDY / 'mvc_reference_20261201_01'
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
    changed = changes()
    allowed = {'LabProject/non2run/' + p for p in MODIFIED | {'COMPUTATION_INVENTORY.md', 'tests/test_scientific_units.py'}}
    allowed |= {'LabProject/non2run/tools/' + n + '.py' for n in [*TARGETS, 'scientific_contracts']}
    new_dirs = [f'LabProject/non2run/verification/{n}/' for n in [*TARGETS, 'computation_inventory']]
    assert changed and all(p in allowed or any(p.startswith(d) for d in new_dirs) for p in changed)
    assert not git('diff', '--name-only', '--diff-filter=D', BASE).strip()
    for name in changed:
        path = REPO / name
        assert path.suffix in {'.py', '.md', '.json'}
        content = path.read_bytes().decode('utf-8', errors='strict')
        assert '\ufffd' not in content
        assert not any(token and token in content for token in forbidden), 'Selected source token in new file: ' + name
        tokens = re.findall(r'(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])', content)
        assert not any(Decimal(t) in numbers for t in tokens), 'Selected numeric token in new file: ' + name
        if path.suffix == '.json':
            json.loads(content)
    result = dict(baseline=BASE, utf8_strict=True, changes_only_authorized_non2run=True,
        sources_and_specs_hashes=True, old_git_objects_preserved=True, old_evidence_raw_seals_checked=old_seals,
        old_study_archive_state_identical=True, archive_file_count=after['count'], archive_final_seals_checked=archive_seals,
        privacy='Selected source identifiers/channel labels/file names and saved numeric tokens absent; synthetic-only source review. Not universal disclosure proof.',
        new_study_outputs=0, real_imvc_computed=False, old_five_not_run_preserved=True,
        encoding='New files LF UTF-8; old files left under original Git filters. Index/HEAD bytes must separately match EVIDENCE_HASHES.',
        limitations='Existing external-document source drift remains unresolved; archive integrity is not full original-source or method approval.',
        method_approval='NONE')
    (HERE / 'GUARDS.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8', newline='\n')
    changed = changes()
    manifest = {Path(p).relative_to('LabProject/non2run').as_posix(): sha(REPO / p) for p in changed
                if REPO / p != SEAL}
    SEAL.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('PASS UTF-8, isolation, source hashes, old/new evidence and unchanged study archives; sealed new synthetic evidence.')


if __name__ == '__main__':
    main()
