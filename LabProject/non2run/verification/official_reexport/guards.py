"""Repository scope/privacy/encoding and sealed real-evidence acceptance gates."""
import argparse
import json
from pathlib import Path,PureWindowsPath
import subprocess
import sys

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1];REPO=UNIT.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from official_reexport import file_hash,check_manifest


def git(*args):
    return subprocess.check_output(['git',*args],cwd=REPO,text=True,encoding='utf-8').splitlines()


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True,type=Path);p.add_argument('--report',required=True,type=Path);a=p.parse_args()
    report=a.report.resolve();root=a.data_root.resolve()
    assert report.is_relative_to(root/'6.Reproducibility') and not report.is_relative_to(REPO)
    load=lambda name:json.loads((report/name).read_text(encoding='utf-8-sig'))
    changed=sorted(set(git('diff','--name-only','HEAD'))|set(git('ls-files','--others','--exclude-standard')))
    assert changed and all(p.replace('\\','/').startswith('LabProject/non2run/') for p in changed)
    assert all(Path(p).suffix in {'.py','.ps1','.md','.json','.cs'} for p in changed)
    forbidden=set()
    for trial in load('selection.json'):
        forbidden.add(trial['identity'])
        for value in trial['sources'].values(): forbidden.add(PureWindowsPath(value).name)
    old=Path(load('baseline_verification.json')['old_report'])
    storage=json.loads((old/'storage_audit.json').read_text(encoding='utf-8'))
    forbidden.update(r['channel'] for r in storage['channels'])
    for name in changed:
        text=(REPO/name).read_bytes().decode('utf-8-sig',errors='strict')
        assert '\ufffd' not in text and not any(token in text for token in forbidden)
    assert not (report/'INCOMPLETE').exists()
    assert check_manifest(report,load('FINAL_HASHES.json'))['passed']
    assert check_manifest(old,load('previous_evidence_manifest.json'))['passed']
    assert check_manifest(UNIT,load('run.json')['source_hashes'])['passed']
    assert load('sources_before.json')==load('sources_after.json')
    c=json.loads((HERE/'CHECKS.json').read_text(encoding='utf-8'))
    assert c['all_discriminated'] and c['sources_stable'] and c['old_units_unchanged']
    assert check_manifest(UNIT,c['sources'])['passed']
    assert load('official_reexport/ATTEMPT_RESULT.json')['status']=='NOT_EXPORTED'
    assert all(v=='NOT_RUN_NO_OFFICIAL_EXPORT' for v in load('official_reexport/ATTEMPT_RESULT.json')['comparisons'].values())
    assert not git('diff','d3fc62b','--name-only','--','LabProject/non2run/verification/native_origin',
        'LabProject/non2run/verification/clock_export','LabProject/non2run/verification/timing',
        'LabProject/non2run/verification/timing_cortex','LabProject/non2run/tools/timing.py',
        'LabProject/non2run/tools/cortex_timing.py','LabProject/non2run/tools/timing_probe.py',
        'LabProject/non2run/tools/hpf_export.py','LabProject/non2run/tools/timing_evidence.py')
    result=dict(utf8_strict=True,changed_files_under_non2run_only=True,selected_names_absent=True,
        no_real_artifact_extensions=True,real_and_old_seals_verified=True,source_hashes_current=True,
        sources_before_after_equal=True,legacy_science_and_verification_unchanged=True,
        official_comparisons_explicitly_not_run=True,
        scope='Selected identifier checks plus manual review; not a universal proof against numeric disclosure. All actual operations/settings/diffs/images remain in research root.')
    (HERE/'GUARDS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    (HERE/'EVIDENCE_HASHES.json').write_text(json.dumps({p.name:file_hash(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.name!='EVIDENCE_HASHES.json'},indent=2)+'\n',encoding='utf-8')
    print('PASS UTF-8, isolation, source hashes, old evidence, real seal and explicit NOT_RUN.')


if __name__=='__main__':main()
