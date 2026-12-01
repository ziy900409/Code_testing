"""Create a fresh research-only stage; validate previous seals before copying input."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from official_reexport import check_manifest, file_hash


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--baseline', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    root, old, out = a.data_root.resolve(), a.baseline.resolve(), a.output.resolve()
    if (out.exists() or not out.is_relative_to(root/'6.Reproducibility')
            or not old.is_relative_to(root/'6.Reproducibility')
            or out.is_relative_to(REPO) or out == root/'6.Reproducibility'):
        raise ValueError('Unsafe or existing destination')
    out.mkdir()
    (out/'INCOMPLETE').touch()
    load = lambda name: json.loads((old/name).read_text(encoding='utf-8'))
    seal = check_manifest(old, load('FINAL_HASHES.json'))
    tool_seal = check_manifest(UNIT, load('supplement_run.json')['source_hashes'])
    initial_seal = check_manifest(UNIT/'tools', load('run.json')['source_hashes'])
    status = subprocess.run(['git','status','--porcelain=v1'], cwd=REPO, capture_output=True, text=True)
    write(out/'baseline_verification.json', dict(utc=datetime.now(timezone.utc).isoformat(),
        old_report=str(old), final_seal=seal, supplement_tools=tool_seal, initial_tools=initial_seal,
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        status=status.stdout, status_stderr=status.stderr, command=sys.argv,
        baseline_manifest_sha256=file_hash(old/'FINAL_HASHES.json')))
    if not all(s['passed'] for s in (seal, tool_seal, initial_seal)):
        raise ValueError('Baseline mismatch; evidence retained')
    selection = load('selection.json')
    selected = next(t for t in selection if t['system']=='Cortex')
    hpf = (root/selected['sources']['emg']).with_suffix('.hpf')
    source_paths = {root/v for v in selected['sources'].values()}
    source_paths.add(hpf)
    records = load('record_review/extracted.json')
    source_paths.update(root/d['path'] for d in records['documents'] if not Path(d['path']).name.startswith('~$'))
    snapshots = {}
    for path in sorted(source_paths):
        stat = path.stat()
        snapshots[str(path.relative_to(root))] = dict(sha256=file_hash(path),size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,ctime_ns=stat.st_ctime_ns)
    write(out/'sources_before.json', snapshots)
    write(out/'selection.json', selection)
    write(out/'documents_to_review.json', records)
    work = out/'official_reexport'
    work.mkdir()
    shutil.copyfile(hpf,work/'input.hpf')
    expected=load('official_reexport/STATUS.json')['input_copy_sha256']
    assert file_hash(hpf)==file_hash(work/'input.hpf')==expected
    write(work/'input_provenance.json', dict(source=str(hpf.relative_to(root)),sha256=expected,
        copy_sha256=file_hash(work/'input.hpf'),official_export=False))
    write(out/'previous_evidence_manifest.json', load('FINAL_HASHES.json'))
    write(out/'preparation.json', dict(complete=True,utc=datetime.now(timezone.utc).isoformat(),
        spec_sha256=file_hash(HERE/'SPEC.md'),baseline_seals_passed=True))
    print('PASS fresh research stage, baseline seals, same-source copy and initial source hashes.')


if __name__=='__main__': main()
