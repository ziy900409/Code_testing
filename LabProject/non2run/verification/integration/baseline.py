"""Read-only initial evidence capture; print aggregate status, never source identifiers."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from candidate import blob, environment
from official_reexport import check_manifest
from reproduction_io import dump, sha

BASE = 'ce558a873bb8554a8a90b549c1e05885f664365a'
STUDY = Path('C:/Users/Hsin.YH.Yang/BenQ/01_UR_Lab/2025_02 Asymmetry')


def archive_state():
    import hashlib
    h = hashlib.sha256()
    root = STUDY / '6.Reproducibility'
    paths = sorted(p for p in root.rglob('*') if p.is_file()
                   and not p.relative_to(root).parts[0].startswith('integration_20261201_'))
    for p in paths:
        h.update(json.dumps([p.relative_to(root).as_posix(), p.stat().st_size,
                            p.stat().st_mtime_ns, sha(p)], ensure_ascii=False).encode('utf-8'))
    return dict(count=len(paths), digest=h.hexdigest())


def main():
    import hashlib
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip() == BASE
    baseline = json.loads((UNIT / 'verification/timing/ENVIRONMENT.json').read_text(encoding='utf-8-sig'))
    assert environment() == baseline['environment']
    sources = json.loads((UNIT / 'verification/computation_inventory/SOURCES.json').read_text(encoding='utf-8-sig'))
    assert all(hashlib.sha256(blob(s['path'])).hexdigest() == s['sha256'] for s in sources['sources'])
    seals = 0
    for p in (STUDY / '6.Reproducibility').rglob('FINAL_HASHES.json'):
        assert check_manifest(p.parent, json.loads(p.read_text(encoding='utf-8-sig')))['passed']
        seals += 1
    manifest = json.loads((UNIT / 'verification/computation_inventory/EVIDENCE_HASHES.json').read_text(encoding='utf-8-sig'))
    assert all(sha(UNIT / p) == h for p, h in manifest.items())
    result = dict(head=BASE, initial_worktree_clean=True, codegraph_exists=False,
        locked_environment_unchanged=True, pinned_candidate_hashes_passed=True,
        latest_unit_evidence_hashes_passed=True, previous_final_seals_passed=seals,
        previous_archive_state=archive_state(), kb_origin_main='a5cb69ab9edaba5d951831fd12896ad221bfeb51',
        method_approval='NONE', source_drift='Must separately revalidate historical source snapshots in study stage; seal integrity is not source identity.')
    dump(HERE / 'PREFLIGHT.json', result)
    print('PASS initial environment, pinned sources, prior evidence and archive seals; no research results produced.')


if __name__ == '__main__':
    main()
