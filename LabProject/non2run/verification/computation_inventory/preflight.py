"""Read-only baseline capture; aggregate study hashes never disclose file names."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
BASE = 'adc7dcae0318eecbeca934d5cb1c5f8c1029ea51'
STUDY = Path('C:/Users/Hsin.YH.Yang/BenQ/01_UR_Lab/2025_02 Asymmetry/6.Reproducibility')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def archive_state():
    h = hashlib.sha256()
    files = sorted(p for p in STUDY.rglob('*') if p.is_file())
    for p in files:
        h.update(json.dumps([p.relative_to(STUDY).as_posix(), p.stat().st_size,
                            p.stat().st_mtime_ns, sha(p)], ensure_ascii=False).encode('utf-8'))
    return dict(count=len(files), digest=h.hexdigest(), scope='All existing study-stage files, including INCOMPLETE; raw-source seals checked separately in prior stages.')


def main():
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO).decode().strip() == BASE
    checks = json.loads((UNIT / 'verification/mvc_reference_loading/CHECKS.json').read_text(encoding='utf-8-sig'))
    assert all(sha(UNIT / p) == d for p, d in checks['sources'].items())
    seal = json.loads((UNIT / 'verification/mvc_reference_loading/EVIDENCE_HASHES.json').read_text(encoding='utf-8-sig'))
    assert all(sha(UNIT / p) == d for p, d in seal.items())
    baseline = json.loads((UNIT / 'verification/timing/ENVIRONMENT.json').read_text(encoding='utf-8-sig'))
    sys.path.insert(0, str(UNIT / 'tools'))
    from candidate import environment, blob
    assert environment() == baseline['environment']
    assert all(hashlib.sha256(blob(s['path'])).hexdigest() == s['sha256'] for s in baseline['candidate']['sources'])
    result = dict(head=BASE, initial_worktree_clean=True, latest_evidence_hashes=True,
                  pinned_timing_sources=True, locked_environment_unchanged=True,
                  archive_before=archive_state())
    (HERE / 'PREFLIGHT.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('PASS baseline, environment, tool/evidence hashes and aggregate archive snapshot.')


if __name__ == '__main__':
    main()
