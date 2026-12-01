"""Scalar source and CSV checks independent of driver selection/preflight logic."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_io import verify_archive


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            data = f.read(65536)
            if not data: break
            h.update(data)
    return h.hexdigest()


def check(root, report, sealed=False):
    if sealed: verify_archive(report)
    manifest = read(report / 'cohort_manifest.json')
    with (root / '6.Reproducibility/audit_20261130_02/raw_inventory.csv').open(encoding='utf-8-sig', newline='') as f:
        expected = [r for r in csv.DictReader(f) if r['primary_export'] == 'True' and r['task']]
    assert len(manifest['jobs']) == len(expected)
    actual_paths = [next(s['path'] for s in j['sources'] if s['role'] == 'motion') for j in manifest['jobs']]
    assert len(set(actual_paths)) == len(actual_paths)
    assert set(actual_paths) == {r['path'] for r in expected}
    assert not manifest['subjects'] and manifest['expected_subject_count'] == 12
    assert len({j['job_id'] for j in manifest['jobs']}) == len(expected)
    source_lookup = {r['path']: r for r in expected}
    for j in manifest['jobs']:
        path = next(s['path'] for s in j['sources'] if s['role'] == 'motion')
        r = source_lookup[path]
        assert j['source_identity'] == r['canonical_id'] and j['system'] == r['system']
        assert j['task'] == r['task'] and j['condition'] == r['mouse'] and j['capture_trial'] == r['trial']
        assert j['job_id'] == 'job_' + hashlib.sha256(path.encode('utf-8')).hexdigest()[:20]
        for s in j['sources']:
            p = root / s['path']
            assert s['sha256'] == (digest(p) if p.is_file() else None)
    before, after = read(report / 'inputs_before.json'), read(report / 'inputs_after.json')
    assert before == after
    for name, recorded in before.items():
        p = root / name
        assert digest(p) == recorded['sha256']
        assert p.stat().st_size == recorded['size'] and p.stat().st_mtime_ns == recorded['mtime_ns']
    cohort = read(report / 'cohort_01/preflight.json')
    statuses = {r['job_id']: r for r in cohort['jobs']}
    assert set(statuses) == {j['job_id'] for j in manifest['jobs']}
    for j in manifest['jobs']:
        roles = {s['role'] for s in j['sources']}
        missing = not {'motion', 'emg', 'mvc', 'tpose_elbow', 'tpose_hand'} <= roles
        missing |= any(not (root / s['path']).is_file() for s in j['sources'])
        assert statuses[j['job_id']]['status'] == ('MISSING_SOURCE' if missing else 'METHOD_UNRESOLVED')
    for name in ('preflight_01', 'cohort_01', 'summarize_01', 'statistics_01', 'compare_01'):
        folder = report / name
        verify_archive(folder)
        run = read(folder / 'run.json')
        assert run['science_executed'] is False and run['formal_usable'] is False
        if name in ('summarize_01', 'statistics_01', 'compare_01'):
            downstream = read(folder / 'preflight.json')['downstream']
            assert not downstream['included_subjects'] and not downstream['included_trials']
            assert not downstream['values_produced']
    trial_folders = sorted(report.glob('trial_*'))
    assert len(trial_folders) == len(manifest['selection'])
    for folder, job_id in zip(trial_folders, manifest['selection']):
        verify_archive(folder)
        records = read(folder / 'preflight.json')['jobs']
        assert len(records) == 1 and records[0]['job_id'] == job_id
        assert records[0]['status'] == statuses[job_id]['status']
    for table in read(report / 'source_revalidation.json').values():
        if not isinstance(table, list): continue
        for record in table:
            p = root / record['path']
            current = digest(p) if p.is_file() else None
            assert current == record['actual_sha256']
            assert (record['status'] == 'PASS') == (current == record['expected_sha256'])
    return dict(raw_source_jobs_exact=True, no_duplicate_cross_identity_or_label_rewrite=True,
        source_snapshots_independently_rehashed=True, trial_cohort_statuses_identical=True,
        downstream_included_set_empty=True, diagnostic_only=True, research_results_produced=False,
        scope='Independent CSV/hash/identity/status checks; no scientific adapter or method approval.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--report', required=True, type=Path)
    a = p.parse_args()
    try:
        check(a.data_root, a.report, sealed=True)
        print('PASS_INDEPENDENT_DIAGNOSTIC_ARCHIVE_ONLY')
    except Exception:
        print('FAIL_INDEPENDENT_DIAGNOSTIC_ARCHIVE')
        raise SystemExit(1)
