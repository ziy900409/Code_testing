"""Read-only sealed provenance, fresh cell pairing and fixed-scenario long rows.

No C3D parsing, signal processing, reconstruction or association fitting occurs here.
"""
from collections import Counter
from copy import deepcopy
import math

import pandas as pd

from asymmetry_exploration import canonical_task, numeric_cell, positive_trial
from angle_emg_score import KEY
from asymmetry_exploration_run import sheet_rows, fields
from cortex_staging_exploration import pair_staging_scores
from performance_motion import validate_recordings
from reproduction_io import load, source, sha, snapshot, verify_archive

ENDPOINTS = ('Score', 'accuracy', 'hittcount')
META = ('subject', 'task', 'condition', 'system', 'fs', 'raw_indices',
        'interval_indices', 'source_unit', 'length_to_mm')


def unique_reference(rows, role):
    hits = [r for r in rows if r['role'] == role]
    if len(hits) != 1:
        raise ValueError('MISSING_OR_AMBIGUOUS_CONSUMED_REFERENCE:' + role)
    return hits[0]


def _same_reference(left, right):
    if any(left[k] != right[k] for k in ('path', 'seal_sha256')):
        raise ValueError('CONSUMED_REFERENCE_CONFLICT')


def _passed_checks(path, audit_summary=False):
    checks = load(path / 'checks.json')
    if audit_summary and isinstance(checks, dict):
        # This pre-existing postseal audit uses a summary object, not list rows.
        required = ('scalar_axis_checks_passed', 'csv_json_identity_passed',
                    'source_full_hashes_unchanged', 'seals_passed')
        if (any(checks.get(k) is not True for k in required)
                or type(checks.get('independent_synthetic_checks')) is not int
                or checks['independent_synthetic_checks'] < 1
                or type(checks.get('recordings')) is not int or checks['recordings'] < 1
                or not isinstance(checks.get('figures'), list) or not checks['figures']
                or any(z.get('passed') is not True for z in checks['figures'])):
            raise ValueError('UPSTREAM_AUDIT_SUMMARY_NOT_PASS')
        return

    def no_errors(row):
        # "No errors" is absent, int 0 (never bool/float) or an empty error list.
        e = row.get('errors', 0)
        return (type(e) is int and e == 0) or (type(e) is list and not e)

    if (not isinstance(checks, list) or not checks
            or any(c.get('passed') is not True or c.get('error', False)
                   or not no_errors(c) or c.get('exit_code', 0) != 0 for c in checks)):
        raise ValueError('UPSTREAM_CHECKS_NOT_PASS')


def resolve_sources(root, c):
    """Follow only explicitly sealed edges; roles are scoped to their parent graph."""
    paths, refs, statuses, seen = {}, [], {}, {}

    def consume(alias, ref, expected=None):
        name, digest = ref['path'], ref['seal_sha256']
        if name in seen and seen[name] != digest:
            raise ValueError('SAME_PATH_CONFLICTING_SEALS')
        p = source(root, name)
        if name not in seen:
            verify_archive(p, digest)
            seen[name] = digest
        run = load(p / 'run.json')
        if expected is not None and run.get('status') != expected:
            raise ValueError('UPSTREAM_STATUS_NOT_ACCEPTED:' + alias)
        paths[alias] = p
        refs.append(dict(role=alias, path=name, seal_sha256=digest))
        statuses[alias] = run.get('status')
        return run

    def rows(alias):
        return load(paths[alias] / 'references.json')

    def child(parent, role, alias=None, expected=None):
        ref = unique_reference(rows(parent), role)
        consume(alias or role, ref, expected)
        return ref

    def validate(alias, report_alias, expected):
        v = load(paths[alias] / 'run.json')
        target = next(r for r in refs if r['role'] == report_alias)
        if (v.get('status') != expected or v.get('report') != target['path']
                or v.get('report_seal_sha256') != target['seal_sha256']):
            raise ValueError('VALIDATOR_REPORT_POINTER_CONFLICT:' + alias)
        _passed_checks(paths[alias], audit_summary=expected == 'PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL')

    entry = c['input']['entry']
    consume('robustness_final', entry, entry['status'])
    final_expected = dict(delivery='PASS_MOTION_TIME_ROBUSTNESS_DELIVERY_PROVISIONAL',
        workflow='PASS_MOTION_TIME_ROBUSTNESS_EXECUTED_WORKFLOW',
        primary='MOTION_TIME_ROBUSTNESS_PRIMARY_COMPLETE',
        secondary='MOTION_TIME_ROBUSTNESS_SECONDARY_COMPLETE',
        primary_validation='PASS_MOTION_TIME_ROBUSTNESS_POSTSEAL',
        secondary_validation='PASS_MOTION_TIME_ROBUSTNESS_POSTSEAL')
    for role, expected in final_expected.items():
        child('robustness_final', role, expected=expected)
    for parent in ('delivery', 'workflow'):
        for role in ('primary', 'secondary', 'primary_validation', 'secondary_validation'):
            _same_reference(unique_reference(rows(parent), role),
                            unique_reference(rows('robustness_final'), role))
    for phase in ('primary', 'secondary'):
        validate(phase + '_validation', phase, 'PASS_MOTION_TIME_ROBUSTNESS_POSTSEAL')
    old_expected = dict(preflight='PASS_MOTION_TIME_ROBUSTNESS_PREFLIGHT',
        delivery='PASS_INDEPENDENT_SEGMENTATION_FEASIBILITY_DELIVERY_REFERENCE_INSUFFICIENT',
        audit='PASS_REFERENCE_FEASIBILITY_AUDIT_REFERENCE_INSUFFICIENT',
        audit_validation='PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL',
        speed_report='MOTION_TIME_STRUCTURE_FEASIBILITY_COMPLETE',
        speed_validation='PASS_MOTION_TIME_STRUCTURE_POSTSEAL_VALIDATION')
    for role, expected in old_expected.items():
        child('primary', role, 'motion_' + role, expected)
        _same_reference(unique_reference(rows('primary'), role),
                        unique_reference(rows('secondary'), role))
    _same_reference(unique_reference(rows('workflow'), 'preflight'),
                    unique_reference(rows('primary'), 'preflight'))
    validate('motion_audit_validation', 'motion_audit', 'PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL')
    validate('motion_speed_validation', 'motion_speed_report', 'PASS_MOTION_TIME_STRUCTURE_POSTSEAL_VALIDATION')
    for parent, links in (
            ('motion_delivery', (('reference_feasibility_audit', 'motion_audit'), ('postseal_validation', 'motion_audit_validation'))),
            ('motion_audit', (('motion_only_feasibility', 'motion_speed_report'), ('postseal_independent_validation', 'motion_speed_validation')))):
        for role, alias in links:
            _same_reference(unique_reference(rows(parent), role), next(r for r in refs if r['role'] == alias))
    reuse = load(paths['motion_audit'] / 'packaging_reuse.json')
    for role in ('numeric_report', 'numeric_validation'):
        consume('audit_' + role, reuse[role])
    validate('audit_numeric_validation', 'audit_numeric_report', 'PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL')
    if load(paths['audit_numeric_report'] / 'run.json')['status'] != old_expected['audit']:
        raise ValueError('AUDIT_NUMERIC_SOURCE_NOT_ACCEPTED')
    child('motion_audit', 'delivery', 'performance_delivery', 'PASS_FOUR_TASK_DELIVERY')
    perf_refs = rows('performance_delivery')
    for role in ('report', 'validation'):
        ref = unique_reference(perf_refs, role)
        # Audit can contain other validators; require exactly this sealed edge.
        if sum(r['path'] == ref['path'] and r['seal_sha256'] == ref['seal_sha256']
               and r['role'] == role for r in rows('motion_audit')) != 1:
            raise ValueError('PERFORMANCE_AUDIT_EDGE_NOT_UNIQUE')
        consume('performance_' + role, ref, 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE' if role == 'report' else 'PASS')
    validate('performance_validation', 'performance_report', 'PASS')
    child('motion_audit', 'preflight', 'performance_preflight', 'PASS_PERFORMANCE_MOTION_PREFLIGHT')
    manifest = load(paths['performance_report'] / 'source_manifest.json')
    for role in ('reference', 'validation', 'upstream_angles', 'upstream_pairing'):
        ref = unique_reference(manifest['references'], role)
        _same_reference(ref, unique_reference(rows('performance_preflight'), role))
        # Distinct audit validation entries are matched by precise path and seal.
        if not any(r['role'] == role and r['path'] == ref['path'] and r['seal_sha256'] == ref['seal_sha256']
                   for r in rows('motion_audit')):
            raise ValueError('LEGACY_PERFORMANCE_EDGE_CONFLICT')
        expected = 'PASS_SECONDARY_EXPLORATORY_REPORT' if role == 'reference' else None
        consume('legacy_' + role, ref, expected)
    validate('legacy_validation', 'legacy_reference', 'PASS')
    if (load(paths['legacy_upstream_angles'] / 'run.json').get('definition') != 'M-R'
            or load(paths['legacy_upstream_pairing'] / 'run.json').get('trial_policy') != 'capture'):
        raise ValueError('LEGACY_CAPTURE_POLICY_NOT_ACCEPTED')
    reuse = load(paths['performance_report'] / 'numeric_reuse.json')
    for role in ('presentation_numeric_source', 'presentation_numeric_validation'):
        ref = unique_reference(reuse['references'], role)
        _same_reference(ref, unique_reference(manifest['references'], role))
        consume(role, ref, 'PASS' if role.endswith('validation') else 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE')
    validate('presentation_numeric_validation', 'presentation_numeric_source', 'PASS')
    for row in reuse['files']:
        name, digest = row['file'], row['sha256']
        if (sha(source(paths['performance_report'], name)) != digest
                or sha(source(paths['presentation_numeric_source'], name)) != digest):
            raise ValueError('PRESENTATION_NUMERIC_REUSE_CONFLICT')
    return dict(paths=paths, references=refs, source_role_run_statuses=statuses)


def _fingerprint(pair):
    s = pair['score']
    return (pair['motion']['job_id'], s['subject'], positive_trial(s['score_trial']),
            s['score_source']['sheet'], s['score_source']['excel_row'])


def fresh_pairing(root, resolved, recordings, c):
    """Re-read original cells and capture pairing without opening motion files."""
    paths = resolved['paths']
    manifest = load(paths['performance_report'] / 'source_manifest.json')
    prior = load(paths['performance_preflight'] / 'source_manifest.json')
    for key in ('score_cells', 'staging_cells', 'identity_mapping', 'scores', 'jobs',
                'endpoint_audit', 'score_key_audit', 'motion_key_audit', 'pair_failures', 'unmatched_motion'):
        if manifest[key] != prior[key]:
            raise ValueError('PRESENTATION_SOURCE_MANIFEST_CONFLICT:' + key)
    angles = paths['legacy_upstream_angles']
    mapping = load(angles / 'identity_mapping.json')
    if len(set(mapping.values())) != len(mapping) or mapping != manifest['identity_mapping']:
        raise ValueError('IDENTITY_MAPPING_NOT_BIJECTIVE_OR_CHANGED')
    jobs = [j for j in load(angles / 'jobs.json') if j['task'] in c['tasks']]
    by_id = {j['job_id']: j for j in jobs}
    if len(by_id) != len(jobs) or set(by_id) != {r['job_id'] for r in recordings}:
        raise ValueError('VERIFIED_JOB_MOTHER_SET_CONFLICT')
    systems = {}
    enriched = []
    for r in recordings:
        j = by_id[r['job_id']]
        for k in ('subject', 'task', 'condition', 'system', 'path', 'sha256', 'start_1based'):
            if r[k] != j[k]:
                raise ValueError('VERIFIED_JOB_METADATA_CONFLICT:' + k)
        if r['subject'] in systems and systems[r['subject']] != r['system']:
            raise ValueError('SUBJECT_CROSSES_INSTRUMENTS')
        systems[r['subject']] = r['system']
        enriched.append(dict(r, capture_trial=positive_trial(j['capture_trial'])))
    score_name = 'All_Score.xlsx'
    stage_name = load(angles / 'run.json')['staging_workbook']
    fresh = sheet_rows(source(root, score_name))
    staging = sheet_rows(source(root, stage_name))
    if fresh != manifest['score_cells'] or fresh != load(angles / 'score_cells.json') or fresh != load(paths['legacy_reference'] / 'score_cells.json'):
        raise ValueError('SCORE_CELLS_CHANGED_REQUIRES_NEW_PAIRING')
    if staging != manifest['staging_cells'] or staging != load(angles / 'staging_cells.json'):
        raise ValueError('STAGING_CELLS_CHANGED')
    before, revisions = {}, []
    expected = manifest['inputs_before']
    for name in sorted({r['path'] for r in recordings} | {score_name, stage_name}):
        now = snapshot(source(root, name))
        old = expected[name]
        if now['sha256'] != old['sha256']:
            allowed = (name == score_name and c['input']['score_package_revision_policy'] == 'ALLOW_ONLY_IF_ALL_VERIFIED_CELLS_IDENTICAL')
            revisions.append(dict(path=name, old=old, current=now, allowed=allowed))
            if not allowed:
                raise ValueError('SOURCE_HASH_GATE_FAILURE')
        before[name] = now
    for r in recordings:
        if before[r['path']]['sha256'] != r['sha256']:
            raise ValueError('MOTION_HASH_CONFLICT')
    scores, endpoint_audit = [], []
    for row in fresh:
        task = canonical_task(row['sheet'])
        if task not in c['tasks']:
            continue
        f = fields(row)
        if canonical_task(f['task']) != task or f['subject'] not in mapping:
            raise ValueError('SCORE_IDENTITY_OR_TASK_CONFLICT')
        subject = mapping[f['subject']]
        item = dict(subject=subject, system=systems[subject], task=task, condition=f['mouse'],
            capture_trial=positive_trial(f['trial']), score_trial=f['trial'], score_grain='recording_trial',
            score_source=dict(workbook=score_name, sha256=before[score_name]['sha256'], **row))
        for endpoint in ENDPOINTS:
            value = numeric_cell(row['cells'].get(endpoint))
            why = 'VALID'
            if value is None:
                why = 'MISSING_OR_NONNUMERIC' if endpoint in row['cells'] else 'NOT_AVAILABLE_COLUMN'
            elif endpoint == 'accuracy' and not 0 <= value <= 100:
                why = 'INVALID_PERCENT_RANGE'
            elif endpoint == 'hittcount' and (value < 0 or value != int(value)):
                why = 'INVALID_NONNEGATIVE_INTEGER'
            item[endpoint] = value if why == 'VALID' else None
            item[endpoint + '_status'] = why
            endpoint_audit.append(dict(subject=subject, task=task, condition=item['condition'],
                capture_trial=item['capture_trial'], endpoint=endpoint, status=why))
        scores.append(item)
    sf, sk = validate_recordings(pd.DataFrame(scores, index=pd.RangeIndex(len(scores))))
    jf, jk = validate_recordings(pd.DataFrame(jobs))
    # Keep None/int staging values: pandas conversion would violate positive_trial.
    kept = set(jf.job_id)
    unique_jobs = [j for j in jobs if j['job_id'] in kept]
    # Same for endpoints: mixed None/number columns become NaN in pandas, so the
    # frame only selects (by preserved position) which original dicts are kept.
    positions = list(sf.index)
    if (len(set(positions)) != len(positions) or not set(positions) <= set(range(len(scores)))
            or any(tuple(scores[i][k] for k in KEY) != tuple(sf.loc[i, k] for k in KEY) for i in positions)):
        raise ValueError('SCORE_QUARANTINE_POSITION_CONFLICT')
    unique_scores = [deepcopy(scores[i]) for i in positions]
    pairs, failed, unmatched = pair_staging_scores(unique_scores, unique_jobs, 'capture')
    old_pairs = [p for p in load(paths['legacy_upstream_pairing'] / 'pairs.json') if p['motion']['task'] in c['tasks']]
    if sorted(map(_fingerprint, pairs)) != sorted(map(_fingerprint, old_pairs)):
        raise ValueError('PAIRING_DIFFERS_FROM_VERIFIED_CAPTURE_POLICY')
    matched = {p['motion']['job_id']: p['score'] for p in pairs}
    if len(matched) != len(pairs):
        raise ValueError('RECORDING_HAS_MULTIPLE_SCORES')
    # Existing accepted endpoints must be reproduced, including missingness.
    old_scores = {(s['subject'], s['task'], s['condition'], positive_trial(s['score_trial'])): s for s in manifest['scores']}
    for s in scores:
        key = (s['subject'], s['task'], s['condition'], positive_trial(s['score_trial']))
        old = old_scores.get(key)
        if old is None or any(s[e] != old[e] for e in ENDPOINTS):
            raise ValueError('FRESH_ENDPOINT_DIFFERS_FROM_VERIFIED_SOURCE')
    return dict(recordings=enriched, pairing_jobs=jobs, pairs=pairs, matched=matched, scores=scores, score_cells=fresh,
        staging_cells=staging, identity_mapping=mapping, endpoint_audit=endpoint_audit,
        score_key_audit=sk.to_dict('records'), motion_key_audit=jk.to_dict('records'),
        pair_failures=failed, unmatched_motion=unmatched, inputs_before=before, source_revisions=revisions,
        cells_audit=dict(score='EXACT_VALUE_TYPE_CACHE_LOCATION', staging='EXACT_VALUE_TYPE_CACHE_LOCATION'),
        pairing_audit=dict(policy='capture', gridshot='staging_unique_gridshot',
            fingerprints_match=True, matched_recordings=len(pairs), failed_scores=len(failed), unmatched_recordings=len(unmatched)))


def verify_unchanged(root, manifest):
    after = {name: snapshot(source(root, name)) for name in manifest['inputs_before']}
    if after != manifest['inputs_before']:
        raise ValueError('SOURCE_BYTES_OR_METADATA_CHANGED_DURING_RUN')
    seen = set()
    for ref in manifest['references']:
        edge = (ref['path'], ref['seal_sha256'])
        if edge not in seen:
            verify_archive(source(root, ref['path']), ref['seal_sha256'])
            seen.add(edge)
    return after


def _number(value, name, optional=True):
    if value is None and optional:
        return
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('NONFINITE_OR_NONNUMERIC:' + name)
    if name == 'low_speed_fraction' and not 0 <= value <= 1:
        raise ValueError('FRACTION_OUTSIDE_DOMAIN')
    if name == 'moving_speed_median' and value < 0:
        raise ValueError('NEGATIVE_SPEED')


def normalize_rows(recordings, primary_tables, secondary_tables, c):
    """Expand sealed summaries only; a missing computable source is corruption.

    Each axis retains its own baseline row. Alternative definitions never add
    independent observations and do not rescue original unavailable recordings.
    """
    mother = {r['job_id']: r for r in recordings}
    if len(mother) != len(recordings):
        raise ValueError('DUPLICATE_MOTHER_RECORDING')
    for r in recordings:
        if (r['task'] not in c['tasks'] or r['condition'] not in c['conditions']
                or not r['subject'] or r['system'] not in ('Vicon', 'Cortex')):
            raise ValueError('MALFORMED_MOTHER_METADATA')
        _number(r['fs'], 'fs', False)
        if r['fs'] <= 0 or positive_trial(r['capture_trial']) != r['capture_trial']:
            raise ValueError('MALFORMED_MOTHER_AXIS')
        if r['status'] != 'COMPUTED_PROVISIONAL' and not r.get('reason'):
            raise ValueError('ORIGINAL_UNAVAILABLE_WITHOUT_REASON')
    thresholds = c['thresholds_mm_s']
    indices = {}
    modules = [('baseline', 'baseline_summaries', primary_tables),
               ('rule_grid', 'rule_grid', primary_tables),
               ('marker_subset', 'marker_sensitivity', secondary_tables),
               ('filter', 'filter_sensitivity', secondary_tables)]
    for axis, name, tables in modules:
        index = {}
        for i, row in enumerate(tables[name]):
            job = row['job_id']
            if job not in mother:
                raise ValueError('SOURCE_ROW_OUTSIDE_MOTHER_SET')
            r = mother[job]
            for key in (*META, 'capture_trial'):
                if key in row and row[key] != r.get(key):
                    raise ValueError('SOURCE_ROW_METADATA_CONFLICT:' + key)
            if axis == 'baseline':
                scenario = 'baseline'
            elif axis == 'rule_grid':
                matches = [z['id'] for z in c['axes'][axis]
                    if z['minimum_move_s'] == row['minimum_move_s'] and z['merge_low_gap_s'] == row['merge_low_gap_s']]
                if len(matches) != 1:
                    raise ValueError('UNKNOWN_RULE_SCENARIO')
                scenario = matches[0]
            elif axis == 'marker_subset':
                matches = [z['id'] for z in c['axes'][axis] if z['marker_subset'] == row['marker_subset']]
                if len(matches) != 1 or matches[0] == 'baseline':
                    raise ValueError('UNKNOWN_MARKER_SCENARIO')
                scenario = matches[0]
            else:
                scenario = row['filter_id']
                if scenario not in {z['id'] for z in c['axes'][axis]}:
                    raise ValueError('UNKNOWN_FILTER_SCENARIO')
            threshold = row.get('threshold_mm_s')
            if threshold is None:
                if (axis != 'filter' or row.get('status') in (None, 'COMPUTED_PROVISIONAL')
                        or not str(row['status']).startswith('NOT_') or not row.get('reason')):
                    raise ValueError('SOURCE_ROW_MISSING_THRESHOLD')
            elif type(threshold) not in (int, float) or threshold not in thresholds:
                raise ValueError('UNKNOWN_THRESHOLD')
            key = (job, scenario, threshold)
            if key in index:
                raise ValueError('DUPLICATE_SOURCE_SCENARIO_ROW')
            index[key] = (row, dict(file=name + '.json', row_index=i, source_role='primary' if axis in ('baseline', 'rule_grid') else 'secondary'))
        # A wildcard unsupported branch cannot coexist with numerical rows.
        for job, scenario, threshold in index:
            if threshold is not None and (job, scenario, None) in index:
                raise ValueError('UNSUPPORTED_BRANCH_HAS_COMPUTED_ROWS')
        indices[axis] = index
    result = []
    for r in recordings:
        original_ok = r['status'] == 'COMPUTED_PROVISIONAL'
        for axis, scenarios in c['axes'].items():
            for scenario in scenarios:
                src_axis = 'baseline' if axis == 'marker_subset' and scenario['id'] == 'baseline' else axis
                for threshold in thresholds:
                    entry = indices[src_axis].get((r['job_id'], scenario['id'], threshold))
                    if entry is None and axis == 'filter':
                        entry = indices[axis].get((r['job_id'], scenario['id'], None))
                    if entry is None:
                        if original_ok:
                            raise ValueError('MISSING_COMPUTABLE_SOURCE_ROW')
                        row, pointer = {}, dict(file='recordings.json', row_index=recordings.index(r),
                            source_role='primary', not_generated='ORIGINAL_UNAVAILABLE')
                    else:
                        row, pointer = entry
                    unsupported = row.get('status') not in (None, 'COMPUTED_PROVISIONAL')
                    if unsupported and not row.get('reason'):
                        raise ValueError('UNSUPPORTED_WITHOUT_REASON')
                    out = {k: deepcopy(r[k]) for k in ('job_id', *META, 'capture_trial') if k in r}
                    out.update(scenario_axis=axis, scenario_id=scenario['id'], threshold_mm_s=threshold,
                        original_status=r['status'], original_reason=r.get('reason'), row_source=deepcopy(pointer))
                    for key, value in scenario.items():
                        if key != 'id': out[key] = deepcopy(value)
                    for metric in c['metrics']:
                        value = row.get(metric)
                        _number(value, metric)
                        if not original_ok or unsupported:
                            if value is not None:
                                raise ValueError('UNAVAILABLE_SOURCE_HAS_VALUE')
                            status = r['status'] if not original_ok else row['status']
                            reason = r.get('reason') if not original_ok else row['reason']
                        else:
                            status = row.get(metric + '_status')
                            if value is None:
                                if metric != 'moving_speed_median':
                                    raise ValueError('COMPUTABLE_FRACTION_MISSING')
                                status = status or 'NOT_ESTIMABLE_NO_MOVING_INTERVALS'
                                reason = row.get(metric + '_reason') or 'NO_RETAINED_MOVING_INTERVALS'
                                if status == 'COMPUTED_PROVISIONAL':
                                    raise ValueError('NULL_METRIC_MARKED_COMPUTED')
                            else:
                                status = status or 'COMPUTED_PROVISIONAL'
                                reason = row.get(metric + '_reason')
                                if status != 'COMPUTED_PROVISIONAL':
                                    raise ValueError('VALUE_METRIC_MARKED_UNAVAILABLE')
                        out[metric] = value
                        out[metric + '_status'] = status
                        out[metric + '_reason'] = reason
                    result.append(out)
    # Repeated baseline definitions must retain exactly the same two metrics.
    baseline = {(z['job_id'], z['threshold_mm_s']): z for z in result if z['scenario_axis'] == 'baseline'}
    for z in result:
        is_base = (z['scenario_axis'] in ('marker_subset', 'filter') and z['scenario_id'] == 'baseline')
        is_base |= (z['scenario_axis'] == 'rule_grid'
            and z['minimum_move_s'] == c['baseline']['minimum_move_s']
            and z['merge_low_gap_s'] == c['baseline']['merge_low_gap_s'])
        if is_base and any(z[m] != baseline[z['job_id'], z['threshold_mm_s']][m] for m in c['metrics']):
            raise ValueError('AXIS_BASELINE_VALUE_CONFLICT')
    return result


def source_preflight(root, c, progress=lambda _: None):
    resolved = resolve_sources(root, c)
    progress('FIXED_REFERENCE_GRAPH_VERIFIED')
    paths = resolved['paths']
    recordings = load(paths['primary'] / 'recordings.json')
    if (recordings != load(paths['secondary'] / 'recordings.json')
            or recordings != load(paths['motion_preflight'] / 'recordings.json')):
        raise ValueError('ROBUSTNESS_MOTHER_SET_CONFLICT')
    speed = load(paths['motion_speed_report'] / 'recordings.json')
    speed_by = {r['job_id']: r for r in speed}
    if len(speed_by) != len(speed) or set(speed_by) != {r['job_id'] for r in recordings}:
        raise ValueError('SPEED_MOTHER_SET_CONFLICT')
    for r in recordings:
        for k, value in r.items():
            if value != speed_by[r['job_id']].get(k):
                raise ValueError('SPEED_MOTHER_METADATA_CONFLICT:' + k)
        if r['analysis_seconds'] != c['tasks'][r['task']]:
            raise ValueError('MOTION_WINDOW_POLICY_CONFLICT')
    paired = fresh_pairing(root, resolved, recordings, c)
    progress('FRESH_CELLS_HASHES_AND_CAPTURE_PAIRING_VERIFIED')
    primary = {n: load(paths['primary'] / (n + '.json')) for n in ('baseline_summaries', 'rule_grid')}
    secondary = {n: load(paths['secondary'] / (n + '.json')) for n in ('marker_sensitivity', 'filter_sensitivity')}
    rows = normalize_rows(paired['recordings'], primary, secondary, c)
    for row in rows:
        score = paired['matched'].get(row['job_id'])
        row['score_source'] = ({k: score['score_source'][k] for k in ('workbook', 'sha256', 'sheet', 'excel_row')}
                               if score else None)
        row['score_grain'] = 'recording_trial'
        for endpoint in ENDPOINTS:
            row[endpoint] = score[endpoint] if score else None
            row[endpoint + '_status'] = score[endpoint + '_status'] if score else 'UNMATCHED_SCORE'
    manifest = dict(paired, references=resolved['references'], rows=rows,
        source_role_run_statuses=resolved['source_role_run_statuses'],
        coverage=dict(mother_recordings=len(recordings), original_computable=sum(r['status'] == 'COMPUTED_PROVISIONAL' for r in recordings),
            original_unavailable=sum(r['status'] != 'COMPUTED_PROVISIONAL' for r in recordings),
            normalized_rows=len(rows), scenario_axes={axis:len(values) for axis,values in c['axes'].items()}))
    manifest['inputs_after'] = verify_unchanged(root, manifest)
    progress('COMPLETE_MOTHER_AND_SCENARIO_COVERAGE_VERIFIED')
    return manifest
