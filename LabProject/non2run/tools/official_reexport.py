"""Evidence integrity and process observations; no conversion or scientific driver."""
import hashlib
from pathlib import Path, PureWindowsPath


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_manifest(root, mapping):
    root = Path(root).resolve()
    failures = []
    for name, expected in mapping.items():
        relative = PureWindowsPath(name)
        if relative.is_absolute() or relative.drive or '..' in relative.parts:
            failures.append(dict(name=name, reason='unsafe_path'))
            continue
        path = root.joinpath(*relative.parts)
        if not path.resolve().is_relative_to(root) or any(
                parent.is_symlink() for parent in (path, *path.parents) if parent != root):
            failures.append(dict(name=name, reason='unsafe_path'))
            continue
        if not path.is_file():
            failures.append(dict(name=name, reason='missing'))
        elif file_hash(path) != expected:
            failures.append(dict(name=name, reason='hash_mismatch'))
    return dict(checked=len(mapping), passed=not failures, failures=failures)


def launch_verdict(record):
    if not record.get('launched'):
        return 'not_launched'
    if not record.get('has_exited'):
        return 'still_running_or_exit_unknown'
    code = record.get('exit_code')
    if code is None:
        return 'exit_code_unknown'
    if code != 0:
        return 'observed_nonzero_exit'
    return 'observed_zero_exit_not_export_success'
