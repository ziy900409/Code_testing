"""UTF-8, changed-file scope, selected-identity isolation and sealed-evidence guards."""
import argparse
import json
from pathlib import Path, PureWindowsPath
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from repro_audit import sha256, validate_destination


def git(*args):
    r = subprocess.run(['git',*args],cwd=REPO,capture_output=True,text=True,encoding='utf-8',check=True)
    return r.stdout.splitlines()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,required=True); p.add_argument('--report',type=Path,required=True)
    a = p.parse_args(); root,report = a.data_root.resolve(),a.report.resolve()
    validate_destination(root,report)
    load = lambda name: json.loads((report/name).read_text(encoding='utf-8'))
    changes = sorted(set(git('diff','--name-only','HEAD')) | set(git('ls-files','--others','--exclude-standard')))
    assert changes and all(v.replace('\\','/').startswith('LabProject/non2run/') for v in changes)
    assert all(Path(v).suffix.lower() in {'.py','.ps1','.cs','.md','.json'} for v in changes)
    forbidden = set()
    for trial in load('selection.json'):
        forbidden.add(trial['identity'])
        for value in trial['sources'].values(): forbidden.add(PureWindowsPath(value).name)
    for r in load('storage_audit.json')['channels']: forbidden.add(r['channel'])
    for relative in changes:
        text = (REPO/relative).read_bytes().decode('utf-8-sig',errors='strict')
        assert chr(0xfffd) not in text
        assert not any(value in text for value in forbidden)
    checks = json.loads((HERE/'CHECKS.json').read_text(encoding='utf-8'))
    assert checks['all_discriminated'] and checks['sources_stable'] and checks['old_units_unchanged']
    assert all(sha256(ROOT/name) == expected for name,expected in checks['sources'].items())
    assert not (report/'INCOMPLETE').exists() and not (report/'SUPPLEMENT_INCOMPLETE').exists()
    assert all(sha256(report/name) == expected for name,expected in load('FINAL_HASHES.json').items())
    assert all(sha256(ROOT/name) == expected for name,expected in load('supplement_run.json')['source_hashes'].items())
    assert all(sha256(ROOT/'tools'/name) == expected for name,expected in load('run.json')['source_hashes'].items())
    assert load('official_reexport/ATTEMPT_RESULT.json')['status'] == 'not_executed'
    legacy = git('diff','766e22c','--name-only','--','LabProject/non2run/tools/timing.py',
        'LabProject/non2run/tools/cortex_timing.py','LabProject/non2run/tools/timing_probe.py',
        'LabProject/non2run/tools/hpf_export.py','LabProject/non2run/tools/timing_evidence.py',
        'LabProject/non2run/verification/timing','LabProject/non2run/verification/timing_cortex',
        'LabProject/non2run/verification/clock_export')
    assert not legacy
    output = dict(utf8_strict=True,selected_identifiers_absent_from_changed_files=True,
        changed_files_under_non2run_only=True,no_real_data_artifact_extensions=True,
        source_hashes_current=True,final_research_seal_verified=True,old_units_and_evidence_unchanged=True,
        official_reexport_explicitly_not_executed=True,
        scope='Automated selected-name and artifact checks; not a proof against every possible numeric disclosure. Code/docs independently keep real computed values in data root.')
    (HERE/'GUARDS.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print('PASS UTF-8, data isolation, source hashes, final seal and unchanged legacy evidence.')


if __name__ == '__main__': main()
