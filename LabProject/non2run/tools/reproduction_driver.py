"""Traceable stage interface. Research adapters remain gated by upstream evidence."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import traceback

from reproduction_io import (CANDIDATE, REPO, UNIT, ReproductionError, dump, load,
    new_archive, provenance, seal, sha, snapshot, source, verify_archive)

ACTIONS = ('preflight', 'trial', 'cohort', 'summarize', 'statistics', 'compare')
GATES = ('identity', 'source_chain', 'units_clocks', 'synchronization_windows_missing',
         'filter_calibration_coordinates', 'mvc_mapping_reference', 'metrics',
         'aggregation_statistics', 'unit_method_verdicts')


def validate_manifest(manifest):
    required = {'schema_version', 'candidate', 'expected_subject_count', 'source_identities',
                'subjects', 'selection', 'jobs', 'readiness', 'method', 'inclusion_rule'}
    if not required <= set(manifest) or manifest['schema_version'] != 1 or manifest['candidate'] != CANDIDATE:
        raise ReproductionError('INVALID_MANIFEST_SCHEMA')
    if manifest['expected_subject_count'] != 12 or type(manifest['expected_subject_count']) is not int:
        raise ReproductionError('EXPECTED_SUBJECT_COUNT_MISMATCH')
    identities = {i['canonical_id']: i for i in manifest['source_identities']}
    if len(identities) != len(manifest['source_identities']):
        raise ReproductionError('DUPLICATE_SOURCE_IDENTITY')
    job_ids, source_jobs = set(), set()
    for job in manifest['jobs']:
        fields = {'job_id', 'source_identity', 'system', 'task', 'condition', 'capture_trial',
                  'staging_trial', 'sources', 'unresolved'}
        if not fields <= set(job) or not isinstance(job['job_id'], str) or not job['job_id']:
            raise ReproductionError('INVALID_JOB_SCHEMA')
        if job['source_identity'] not in identities or job['system'] != identities[job['source_identity']]['system']:
            raise ReproductionError('CROSS_IDENTITY_OR_SYSTEM')
        if job['job_id'] in job_ids:
            raise ReproductionError('DUPLICATE_JOB')
        job_ids.add(job['job_id'])
        paths = tuple(sorted(s['path'] for s in job['sources'] if s['role'] == 'motion'))
        identity = (job['source_identity'], paths)
        if paths and identity in source_jobs:
            raise ReproductionError('DUPLICATE_SOURCE_JOB')
        source_jobs.add(identity)
    selected = manifest['selection']
    if len(selected) != len(set(selected)) or not set(selected) <= job_ids:
        raise ReproductionError('SELECTION_UNRESOLVED')
    if not manifest['inclusion_rule']:
        raise ReproductionError('INCLUSION_RULE_UNRESOLVED')


def preflight(root, manifest, jobs=None):
    validate_manifest(manifest)
    jobs = manifest['jobs'] if jobs is None else jobs
    observed, outcomes = {}, []
    ready = manifest['readiness']
    unresolved_gates = [g for g in GATES if ready.get(g, {}).get('method') != 'RESEARCHER_APPROVED'
                        or not ready.get(g, {}).get('evidence')]
    subject_ids = {s['source_identity'] for s in manifest['subjects'] if s.get('evidence')}
    for job in jobs:
        missing, changed = [], []
        roles = {s['role'] for s in job['sources']}
        if not {'motion', 'emg', 'mvc', 'tpose_elbow', 'tpose_hand'} <= roles:
            missing.append('REQUIRED_SOURCE_ROLE_ABSENT')
        for item in job['sources']:
            p = source(root, item['path'])
            if not p.is_file():
                missing.append(item['path'])
                continue
            if item['path'] not in observed:
                observed[item['path']] = snapshot(p)
            if item.get('sha256') != observed[item['path']]['sha256']:
                changed.append(item['path'])
        reasons = list(job['unresolved'])
        if job['source_identity'] not in subject_ids:
            reasons.append('SUBJECT_IDENTITY_UNCONFIRMED')
        reasons += ['GATE_' + g for g in unresolved_gates]
        if missing:
            status, reasons = 'MISSING_SOURCE', reasons + ['SOURCE_ABSENT_OR_AMBIGUOUS']
        elif changed:
            status, reasons = 'REJECTED', reasons + ['INPUT_HASH_MISMATCH']
        elif reasons or not manifest['method']:
            status = 'METHOD_UNRESOLVED'
        else:
            status, reasons = 'NOT_EXECUTED', ['ADAPTER_NOT_ACCEPTED']
        outcomes.append(dict(job_id=job['job_id'], status=status, reasons=reasons,
                             missing=missing, changed=changed))
    return dict(jobs=outcomes, inputs=observed, science_executed=False,
                expected_subject_count=manifest['expected_subject_count'],
                verified_subject_count=len(manifest['subjects']), formal_cohort_passed=False)


def execute_jobs(jobs, executor):
    """Independent jobs continue; exceptions never produce a success record."""
    records = []
    for job in jobs:
        if job['status'] != 'READY_SYNTHETIC':
            records.append({**job, 'executed': False})
            continue
        try:
            payload = executor(job)
            if not payload or payload.get('kind') != 'SYNTHETIC_ONLY':
                raise ReproductionError('INVALID_EXECUTOR_PAYLOAD')
            records.append(dict(job_id=job['job_id'], status='SUCCESS_SYNTHETIC',
                                executed=True, payload=payload))
        except Exception as exc:
            records.append(dict(job_id=job['job_id'], status='CALCULATION_FAILED', executed=True,
                                reason=getattr(exc, 'code', 'CALCULATION_EXCEPTION'),
                                failure_traceback=traceback.format_exc()))
    return records


def _check_archive_inputs(root, manifest):
    verified = []
    for item in manifest.get('metric_archives', []):
        p = source(root, item['path'])
        verify_archive(p, item['seal_sha256'])
        verified.append(dict(path=item['path'], seal_sha256=item['seal_sha256']))
    return verified


def research_stage(action, root, manifest_path, output, job_id=None, dry_run=False):
    root = Path(root).absolute()
    if root.resolve().is_relative_to(REPO) or REPO.is_relative_to(root.resolve()):
        raise ReproductionError('RESEARCH_ROOT_MUST_BE_SEPARATE')
    no_science = action == 'preflight' or dry_run
    manifest_path = source(root, str(Path(manifest_path).absolute().relative_to(root)))
    out = new_archive(root, output)
    try:
        original = snapshot(manifest_path)
        with (out / 'manifest.input.json').open('xb') as f:
            f.write(manifest_path.read_bytes())
        manifest = load(manifest_path)
        validate_manifest(manifest)
        selected = manifest['jobs']
        if action == 'trial':
            if job_id not in manifest['selection']:
                raise ReproductionError('TRIAL_NOT_IN_SELECTION')
            selected = [j for j in selected if j['job_id'] == job_id]
        if not selected:
            raise ReproductionError('NO_EXPLICIT_JOBS')
        retry = manifest.get('retry_of')
        if retry:
            prior = source(root, retry['path'])
            if sha(prior / 'FINAL_HASHES.json') != retry['seal_sha256']:
                raise ReproductionError('RETRY_REFERENCE_CHANGED')
        before = provenance()
        result = preflight(root, manifest, selected)
        archive_inputs = _check_archive_inputs(root, manifest) if action in ('summarize', 'statistics', 'compare') else []
        if action in ('summarize', 'statistics', 'compare') and not no_science:
            # Interfaces only: no formal statistics/comparison without admitted archives and methods.
            result['downstream'] = dict(status='METHOD_UNRESOLVED', verified_archives=archive_inputs,
                 included_subjects=[], included_trials=[], values_produced=False,
                 reasons=['NO_ACCEPTED_METRIC_ARCHIVES_OR_ANALYSIS_METHOD'])
        dump(out / 'preflight.json', result)
        for name, old in result['inputs'].items():
            if snapshot(source(root, name)) != old:
                raise ReproductionError('SOURCE_CHANGED_DURING_RUN')
        if snapshot(manifest_path) != original or provenance()['tools'] != before['tools']:
            raise ReproductionError('MANIFEST_OR_TOOL_CHANGED_DURING_RUN')
        counts = dict(Counter(j['status'] for j in result['jobs']))
        dump(out / 'run.json', dict(action=action, dry_run=no_science, utc=datetime.now(timezone.utc).isoformat(),
             provenance=before, manifest_path=manifest_path.relative_to(root).as_posix(),
             manifest_snapshot=original, units_windows_method=manifest['method'],
             inclusion_rule=manifest['inclusion_rule'], input_snapshots=result['inputs'],
             job_counts=counts, expected_jobs=len(selected), status='PREFLIGHT_ONLY' if no_science else 'BLOCKED',
             science_executed=False, formal_usable=False, retry_of=retry))
        seal(out)
        return 3  # Recording blocked work is not scientific completion.
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return 1


def synthetic_stage(output):
    from reproduction_synthetic import compose_trial, fixture
    from reproduction_records import aggregate_records, compare_records, STRATA
    root = UNIT / 'verification/integration'
    out = new_archive(root, output)
    before = provenance()
    jobs = [dict(job_id='invented_A', status='READY_SYNTHETIC', config=fixture()),
            dict(job_id='invented_B', status='READY_SYNTHETIC', config=fixture('invented_subject_B'))]
    results = execute_jobs(jobs, lambda j: compose_trial(j['config']))
    dump(out / 'jobs.json', results)
    ok = all(r['status'] == 'SUCCESS_SYNTHETIC' for r in results)
    dump(out / 'run.json', dict(status='SUCCESS_SYNTHETIC' if ok else 'FAILED',
         kind='SYNTHETIC_ONLY', formal_usable=False, provenance=before,
         input_sha256=__import__('hashlib').sha256(__import__('json').dumps(jobs, sort_keys=True).encode()).hexdigest(),
         utc=datetime.now(timezone.utc).isoformat(), inclusion_rule='Both invented fixtures; no study subjects.'))
    # Plot values are embedded for checking; this is never a study result figure.
    if ok:
        rows = [dict(subject='invented_' + r['job_id'], task='invented_task', condition='invented_condition',
              trial='1', metric='invented_mean_' + m['channel'], unit='%', definition='invented_diagnostic_percent',
              value=m['summary']['mean'][0], lineage=r['job_id'] + ':' + m['channel'])
              for r in results for m in r['payload']['metrics']]
        dump(out / 'diagnostic_aggregate.json', aggregate_records(rows, [list(STRATA)]))
        comparison_new = [{**r, 'window': 'invented_[.1,.5)', 'source_set': ['invented_input'],
                           'inclusion_set': [r['subject']]} for r in rows]
        comparison_old = [{**r, 'locator': {'sheet': 'invented', 'cell': 'C' + str(i + 2)},
                           'workbook_sha256': '0' * 64, 'formula': None, 'cached_value': r['value']}
                          for i, r in enumerate(comparison_new)]
        pairs = [dict(new=n, old=o, evidence='invented exact keys') for n, o in zip(comparison_new, comparison_old)]
        tolerances = [dict(metric=r['metric'], definition=r['definition'], unit=r['unit'],
                          window=r['window'], atol=1e-10, rtol=1e-9, basis='Synthetic SPEC tolerance')
                      for r in comparison_new[:2]]
        dump(out / 'diagnostic_comparison.json', compare_records(comparison_new, comparison_old, pairs, tolerances))
        points = results[0]['payload']['spatial']['points']
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-3 -2 6 4"><title>SYNTHETIC ONLY: spatial input</title>'
        svg += ''.join(f'<circle cx="{x}" cy="{y}" r=".05"/>' for x, y in points) + '</svg>\n'
        (out / 'synthetic_points.svg').write_text(svg, encoding='utf-8')
        seal(out)
        return 0
    return 1


def main(argv=None):
    p = argparse.ArgumentParser(description='Traceable reproduction interface; no historical driver execution.')
    p.add_argument('action', choices=(*ACTIONS, 'verify', 'synthetic'))
    p.add_argument('--data-root', type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--job')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--seal-sha256')
    a = p.parse_args(argv)
    try:
        if a.action == 'synthetic':
            code = synthetic_stage(a.output)
        elif a.action == 'verify':
            if not a.data_root or not a.output.absolute().is_relative_to(a.data_root.absolute()) or not a.seal_sha256:
                raise ReproductionError('EXPLICIT_ROOT_AND_SEAL_REQUIRED')
            verify_archive(a.output, a.seal_sha256)
            run = load(a.output / 'run.json')
            if run.get('manifest_path'):
                if snapshot(source(a.data_root, run['manifest_path'])) != run['manifest_snapshot']:
                    raise ReproductionError('MANIFEST_CHANGED')
                for name, expected in run['input_snapshots'].items():
                    if snapshot(source(a.data_root, name)) != expected:
                        raise ReproductionError('SOURCE_CHANGED')
            if run['provenance']['tools'] != provenance()['tools']:
                raise ReproductionError('TOOL_CHANGED')
            code = 0
        else:
            if not a.data_root or not a.manifest or (a.action == 'trial' and not a.job):
                raise ReproductionError('EXPLICIT_INPUT_REQUIRED')
            code = research_stage(a.action, a.data_root, a.manifest, a.output, a.job, a.dry_run)
    except Exception:
        # Startup paths and exception values may identify participants. Never echo them.
        code = 2
    print({0: 'COMPLETE_REQUESTED_SCOPE', 1: 'INCOMPLETE_STAGE', 2: 'REJECTED_BEFORE_START',
           3: 'SEALED_BLOCKED_NO_RESEARCH_RESULTS'}[code])
    return code


if __name__ == '__main__':
    raise SystemExit(main())
