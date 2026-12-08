"""Preserve every pre-existing unit byte; check scoped new UTF-8/AST/JSON and Git filters."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import dump, load, sha


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO, stderr=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser();ap.add_argument('--output', type=Path, required=True)
    out = ap.parse_args().output
    baseline = load(HERE/'BASELINE.json')
    for name,digest in baseline['files'].items():assert sha(REPO/name) == digest, name
    assert git('diff', '--name-only').decode() == '', 'PREEXISTING_TRACKED_FILES_CHANGED'
    assert git('diff', '--cached', '--name-only').decode() == '', 'INDEX_CHANGED'
    names = git('ls-files', '--others', '--exclude-standard', '-z').decode().strip('\0').split('\0')
    extra = {'LabProject/.gitattributes', 'LabProject/non2run/tools/motion_reference_inventory.py',
        'LabProject/non2run/tools/motion_time_validation.py', 'LabProject/non2run/tools/motion_time_validation_run.py',
        'LabProject/non2run/tests/test_motion_time_validation.py'}
    extra.add('LabProject/non2run/tests/test_motion_reference_inventory.py')
    allowed = [n for n in names if n.startswith('LabProject/non2run/verification/motion_time_validation/') or n in extra]
    assert len(allowed) == len(names), 'UNEXPECTED_NEW_PATHS_PRESERVE_AND_REVIEW'
    files = {};filtered = {};texts = 0;trace_sentinels = []
    for name in allowed:
        p = REPO/name;files[name] = sha(p)
        if p.suffix.lower() in ('.py', '.md', '.json', '.svg') or p.name == '.gitattributes':
            text = p.read_bytes().decode('utf-8-sig');assert '\ufffd' not in text, name
            texts += 1
            if p.suffix == '.py':ast.parse(text)
            if p.suffix == '.json':
                if p in (HERE/'trace_synthetic.json', HERE/'trace_current.json'):
                    import math
                    trace = json.loads(text)
                    def inspect(value, trail=()):
                        if isinstance(value, dict):
                            for k,v in value.items():inspect(v, (*trail, k))
                        elif isinstance(value, list):
                            for i,v in enumerate(value):inspect(v, (*trail, i))
                        elif isinstance(value, float) and not math.isfinite(value):
                            assert trail[-2:] == ('changes', 'previous') and value == -math.inf
                            trace_sentinels.append(trail)
                    inspect(trace)
                else:load(p)
            # Scientific participant job IDs must never be in this synthetic unit.
            import re
            assert re.search(r'job_[0-9a-f]{20}', text) is None, name
        if p.suffix in ('.py', '.md', '.json') or p.name == '.gitattributes':
            raw = git('hash-object', '--no-filters', name).decode().strip()
            transformed = git('hash-object', '--path='+name, name).decode().strip()
            assert raw == transformed, 'GIT_FILTER_CHANGES_BYTES:'+name
            filtered[name] = raw
    pure = ast.parse((UNIT/'tools/motion_time_validation.py').read_text(encoding='utf-8'))
    for node in ast.walk(pure):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ('open', 'exec', 'eval', '__import__')
        if isinstance(node, ast.Import):assert not any(x.name in ('os', 'subprocess', 'requests') for x in node.names)
    dump(out, dict(status='PASS_SCOPED_PRESERVATION_ENCODING_PURITY_GIT_BYTES',
        baseline_head=baseline['head'], previous_files_preserved=len(baseline['files']),
        original_worktree_status=baseline['status'], current_tracked_diff_empty=True, index_unchanged=True,
        new_paths=len(allowed), validated_text_files=texts, pure_numeric_module_no_direct_io=True,
        git_filter_bytes_equal=True, synthetic_job_tokens_absent=True, files=files,
        trace_nonfinite_sentinels_only=trace_sentinels,
        limitation='Participant isolation checked by synthetic-only generation and absence of recording tokens; not universal content redaction proof.'))
    print('PASS_SCOPED_PRESERVATION_ENCODING_PURITY_GIT_BYTES')


if __name__ == '__main__':main()
