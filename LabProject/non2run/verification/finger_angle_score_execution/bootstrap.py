"""Capture pre-existing repository bytes without touching the index."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO, stderr=subprocess.PIPE)


def main():
    records = {}
    for line in git('status', '--porcelain=v1', '-z').split(b'\0'):
        if not line:
            continue
        name = line[3:].decode('utf-8')
        if 'finger_angle_score_execution' in name:
            continue
        p = REPO / name
        if not p.is_file():
            continue
        raw = p.read_bytes()
        try:
            indexed = git('show', ':' + name)
        except subprocess.CalledProcessError:
            indexed = None
        records[name] = dict(status=line[:2].decode(), worktree_b64=base64.b64encode(raw).decode(),
            sha256=hashlib.sha256(raw).hexdigest(),
            index_b64=None if indexed is None else base64.b64encode(indexed).decode())
    hashes = {p.relative_to(UNIT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for directory in ('tools', 'verification') for p in (UNIT / directory).rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and HERE not in p.parents}
    value = dict(head=git('rev-parse', 'HEAD').decode().strip(), worktree=records, existing_hashes=hashes)
    with (HERE / 'BASELINE.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print('REPOSITORY_BASELINE_CAPTURED')


if __name__ == '__main__':
    main()
