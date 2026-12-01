"""Append-free research archives. No scientific imports or participant console output."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path, PureWindowsPath
import stat
import subprocess
import sys

UNIT = Path(__file__).resolve().parents[1]
REPO = UNIT.parents[1]
CANDIDATE = '2ec841e6373529f807b6a1c1b56a57ead5189eef'


class ReproductionError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ReproductionError('DUPLICATE_JSON_KEY')
            result[k] = v
        return result
    def invalid(_):
        raise ReproductionError('NONFINITE_JSON')
    return json.loads(Path(path).read_text(encoding='utf-8-sig'),
                      object_pairs_hook=pairs, parse_constant=invalid)


def dump(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def no_links(path, root):
    path, root = Path(path).absolute(), Path(root).absolute()
    if not path.is_relative_to(root):
        raise ReproductionError('PATH_OUTSIDE_ROOT')
    for p in (path, *path.parents):
        if p.exists() or p.is_symlink():
            st = p.lstat()
            if p.is_symlink() or getattr(st, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ReproductionError('LINK_PATH_REJECTED')
        if p == root:
            break


def source(root, name):
    relative = PureWindowsPath(name)
    if not name or relative.is_absolute() or relative.drive or '..' in relative.parts:
        raise ReproductionError('UNSAFE_RELATIVE_PATH')
    p = Path(root).joinpath(*relative.parts)
    no_links(p, root)
    if not p.resolve().is_relative_to(Path(root).resolve()):
        raise ReproductionError('PATH_OUTSIDE_ROOT')
    return p


def snapshot(path):
    p = Path(path)
    before = p.stat()
    digest = sha(p)
    after = p.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ReproductionError('SOURCE_CHANGED_DURING_HASH')
    return dict(sha256=digest, size=after.st_size, mtime_ns=after.st_mtime_ns)


def provenance():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=REPO, stderr=subprocess.PIPE)
    paths = sorted(p for p in (UNIT / 'tools').glob('*.py'))
    return dict(commit=git('rev-parse', 'HEAD').decode().strip(), candidate=CANDIDATE,
                tracked_diff_sha256=hashlib.sha256(git('diff', 'HEAD', '--', 'LabProject/non2run')).hexdigest(),
                tools={p.relative_to(UNIT).as_posix(): sha(p) for p in paths},
                python=sys.version, platform=sys.platform,
                packages=dict(sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions())),
                lock_sha256=sha(UNIT / 'requirements-analysis.lock'))


def new_archive(root, output):
    root, output = Path(root).absolute(), Path(output).absolute()
    if not root.is_dir() or output == root or not output.is_relative_to(root):
        raise ReproductionError('INVALID_DESTINATION')
    no_links(output, root)
    if output.exists():
        raise ReproductionError('OUTPUT_ALREADY_EXISTS')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Unsealed stage. Never append or reuse.\n', encoding='utf-8')
    return output


def seal(output):
    output = Path(output)
    records = {p.relative_to(output).as_posix(): sha(p) for p in sorted(output.rglob('*'))
               if p.is_file() and p.name != 'INCOMPLETE'}
    dump(output / 'FINAL_HASHES.json', records)
    (output / 'INCOMPLETE').unlink()  # Only this invocation's marker; no prior stage is touched.
    return sha(output / 'FINAL_HASHES.json')


def verify_archive(output, expected_seal=None):
    output = Path(output).absolute()
    no_links(output, output.parent)
    if (output / 'INCOMPLETE').exists():
        raise ReproductionError('INCOMPLETE_ARCHIVE')
    manifest = output / 'FINAL_HASHES.json'
    if expected_seal is not None and sha(manifest) != expected_seal:
        raise ReproductionError('SEAL_HASH_MISMATCH')
    records = load(manifest)
    actual = {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}
    if actual != set(records) | {'FINAL_HASHES.json'}:
        raise ReproductionError('ARCHIVE_MEMBERS_CHANGED')
    for name, digest in records.items():
        if sha(source(output, name)) != digest:
            raise ReproductionError('OUTPUT_HASH_MISMATCH')
    return records
