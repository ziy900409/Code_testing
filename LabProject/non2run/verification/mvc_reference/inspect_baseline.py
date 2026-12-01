"""Read-only initial seal/source verification; emit no study identifiers or values."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from official_reexport import check_manifest, file_hash


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify(root, stage):
    assert not (stage / 'INCOMPLETE').exists()
    assert check_manifest(stage, load(stage / 'FINAL_HASHES.json'))['passed']
    assert check_manifest(UNIT, load(stage / 'run.json')['source_hashes'])['passed']
    before = load(stage / 'sources_before.json')
    assert before == load(stage / 'sources_after.json')
    for name, record in before.items():
        path = root / name
        assert file_hash(path) == record['sha256']
        assert path.stat().st_size == record['size']
        assert path.stat().st_mtime_ns == record['mtime_ns']
    return True


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--baseline', required=True, type=Path)
    a = p.parse_args()
    verify(a.data_root.resolve(), a.baseline.resolve())
    print('PASS initial seal, tool hashes, source hash/size/mtime; no source writes.')
