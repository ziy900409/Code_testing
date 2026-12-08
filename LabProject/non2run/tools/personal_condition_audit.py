"""Read-only resolution of the sealed four-task delivery; append-only audit stage."""
import argparse
from pathlib import Path
import subprocess
import sys
import traceback

from reproduction_io import UNIT, load, dump, sha, source, verify_archive, new_archive, seal, provenance
from performance_motion_sources import verify_unchanged


def resolve(root, delivery=None):
    if delivery is None:
        hits = []
        for p in (root/'6.Reproducibility').iterdir():
            if p.is_dir() and (p/'run.json').is_file():
                if load(p/'run.json').get('status') == 'PASS_FOUR_TASK_DELIVERY':
                    hits.append(p)
        if len(hits) != 1:
            raise ValueError('DELIVERY_NOT_UNIQUE_REQUIRE_EXPLICIT_REFERENCE')
        delivery = hits[0].relative_to(root).as_posix()
    base = source(root, delivery)
    verify_archive(base)
    run = load(base/'run.json')
    assert run['status'] == 'PASS_FOUR_TASK_DELIVERY'
    refs = load(base/'references.json')
    selected = {}
    for role in ('report', 'validation', 'previous_four_task', 'previous_validation', 'inventory'):
        found = [r for r in refs if r['role'] == role]
        assert len(found) == 1, 'NONUNIQUE_DELIVERY_ROLE'
        ref = found[0]
        path = source(root, ref['path'])
        verify_archive(path, ref['seal_sha256'])
        selected[role] = path
    report, validation = selected['report'], selected['validation']
    assert run['report'] == report.relative_to(root).as_posix()
    assert run['validation'] == validation.relative_to(root).as_posix()
    vr = load(validation/'run.json')
    assert vr['status'] == 'PASS' and vr['report'] == run['report']
    assert vr['report_seal_sha256'] == sha(report/'FINAL_HASHES.json')
    assert all(c['passed'] and not c.get('error', False) for c in load(validation/'checks.json'))
    assert load(report/'run.json')['status'] == 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE'
    reuse = load(report/'numeric_reuse.json')
    for ref in reuse['references']:
        verify_archive(source(root, ref['path']), ref['seal_sha256'])
    for f in reuse['files']:
        assert sha(report/f['file']) == f['sha256']
        assert sha(selected['previous_four_task']/f['file']) == f['sha256']
    old_vr = load(selected['previous_validation']/'run.json')
    assert old_vr['status'] == 'PASS'
    assert old_vr['report'] == selected['previous_four_task'].relative_to(root).as_posix()
    assert old_vr['report_seal_sha256'] == sha(selected['previous_four_task']/'FINAL_HASHES.json')
    pr = load(report/'preflight_reference.json')
    verify_archive(source(root, pr['path']), pr['seal_sha256'])
    assert load(source(root, pr['path'])/'run.json')['status'] == 'PASS_PERFORMANCE_MOTION_PREFLIGHT'
    m = load(report/'source_manifest.json')
    assert all(a['confirmed'] and a['expected_trials'] == m['expected_trials'][a['task']]
               for a in m['expected_trial_audit'])
    references = [dict(role='delivery', path=delivery, seal_sha256=sha(base/'FINAL_HASHES.json')),
                  *refs, dict(role='preflight', **pr)]
    return report, m, references


def repo_files():
    return {p.relative_to(UNIT).as_posix(): sha(p) for p in UNIT.rglob('*')
            if p.is_file() and not any(t in p.parts for t in ('.venv-analysis', '__pycache__', '.git', '.finger_verification_tmp'))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args(); root = a.data_root.absolute()
    assert a.output.absolute().is_relative_to(root/'6.Reproducibility')
    out = new_archive(root, a.output)
    try:
        dump(out/'initial_repo_hashes.json', repo_files())
        dump(out/'code_version.json', provenance())
        status = subprocess.check_output(['git', 'status', '--short', '--untracked-files=all'], cwd=UNIT, stderr=subprocess.PIPE).decode()
        (out/'initial_git_status.txt').write_text(status, encoding='utf-8')
        report, manifest, refs = resolve(root)
        dump(out/'references.json', refs)
        print('FIXED_DELIVERY_REFERENCES_AND_NUMERIC_REUSE_VERIFIED', flush=True)
        dump(out/'inputs_verified.json', verify_unchanged(root, manifest))
        dump(out/'run.json', dict(status='PASS_PERSONAL_CONDITION_SOURCE_AUDIT',
             report=report.relative_to(root).as_posix(), method_judge='PROVISIONAL',
             source_invariance=True, old_archives_invariance=True))
        seal(out)
        print('PERSONAL_CONDITION_SOURCE_AUDIT_SEALED', flush=True)
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_SEE_STUDY_AUDIT_FAILURE', flush=True)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
