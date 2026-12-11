"""Pure synthetic multi-recording sealed DAG for the root entry smoke.

Mirrors the sealed graph shape of sources/inputs.py (one recording) with
several people so baseline models become estimable. No participant data, no
real identifiers; every value is a deterministic formula.
"""
from copy import deepcopy
from pathlib import Path
import sys

from openpyxl import Workbook

UNIT = Path(__file__).resolve().parents[3]
if str(UNIT / 'tools') not in sys.path:
    sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_io import dump, snapshot, seal
from asymmetry_exploration_run import sheet_rows

CONDITIONS = ('B', 'I', 'DA', 'HS')


def _wiggle(*keys):
    """Deterministic pseudo-noise in [0,1); avoids within-person collinearity."""
    h = 2166136261
    for k in keys:
        for ch in str(k):
            h = ((h ^ ord(ch)) * 16777619) % (1 << 32)
    return h / float(1 << 32)


def _metrics(job, scenario, t_index, baseline_equivalent):
    s = 'baseline' if baseline_equivalent else scenario
    fraction = round(.15 + .5 * _wiggle(job, 'f', s) + .01 * t_index, 6)
    median = round(40. + 60. * _wiggle(job, 'm', s) + 2. * t_index, 6)
    return fraction, median


def build(root, config, people=6, gridshot=False, missing_score=False):
    """Build sealed stages under root and return the pinned synthetic config.

    gridshot adds one Cortex GridShot recording (no hittcount column);
    missing_score blanks one LargeFlick Score cell. Both create mixed None and
    numeric endpoint columns, the realistic multi-task shape.
    """
    root = Path(root)
    c = deepcopy(config)
    root.mkdir(exist_ok=True)
    jobs, recordings = [], []
    lf_rows, gs_rows = [], []

    def add(job_id, person, task, condition, system, capture, staging, status='COMPUTED_PROVISIONAL', reason=None):
        path = 'motion_' + job_id + '.bin'
        (root / path).write_bytes(('synthetic motion bytes ' + job_id + '; never parsed').encode())
        job = dict(job_id=job_id, subject='synthetic_person_' + str(person), task=task, condition=condition,
            system=system, capture_trial=capture, staging_trial=staging, start_1based=1, path=path, sha256=None)
        jobs.append(job)
        seconds = c['tasks'][task]
        recordings.append(dict(job, fs=100, raw_indices=[0, seconds * 100], interval_indices=[0, seconds * 100 - 1],
            source_unit='mm', length_to_mm=1, analysis_seconds=seconds, exposure_s=seconds - .01,
            unsampled_tail_s=.01, status=status, reason=reason))
        return job

    for p in range(people):
        for ci, condition in enumerate(CONDITIONS):
            job = add(f'synthetic_lf_{p}_{condition}', p, 'LargeFlick', condition, 'Vicon', 1, None)
            score = round(1000 - 40 * p + 9 * ci + 25 * _wiggle(job['job_id'], 'score'), 3)
            if missing_score and p == 1 and condition == 'DA':
                score = None
            lf_rows.append(['LargeFlick', f'worksheet_{p}', condition, 1, score,
                round(40 + 50 * _wiggle(job['job_id'], 'acc'), 3), 10 + int(20 * _wiggle(job['job_id'], 'hit'))])
    # Original unavailable mother recording: retained with reason, never rescued.
    add('synthetic_lf_0_HS_2', 0, 'LargeFlick', 'HS', 'Vicon', 2, None,
        status='NOT_AVAILABLE', reason='SYNTHETIC_INVALID_MOUSE_MARKER_IN_WINDOW')
    lf_rows.append(['LargeFlick', 'worksheet_0', 'HS', 2, 990, 55, 12])
    mapping = {f'worksheet_{p}': f'synthetic_person_{p}' for p in range(people)}
    if gridshot:
        add('synthetic_gs_cortex_B', 'cortex', 'GridShot', 'B', 'Cortex', 2, 1)
        gs_rows.append(['GridShot', 'worksheet_cortex', 'B', 1, 120, 60])
        mapping['worksheet_cortex'] = 'synthetic_person_cortex'

    wb = Workbook(); ws = wb.active; ws.title = 'LargeFlick'
    ws.append(['task', 'subject', 'mouse', 'trial', 'Score', 'accuracy', 'hittcount'])
    for row in lf_rows: ws.append(row)
    if gs_rows:
        ws = wb.create_sheet('GridShot')
        ws.append(['task', 'subject', 'mouse', 'trial', 'Score', 'accuracy'])
        for row in gs_rows: ws.append(row)
    wb.save(root / 'All_Score.xlsx'); wb.close()
    wb = Workbook(); ws = wb.active; ws.title = 'worksheet_cortex'
    ws.append(['Task', 'Mouse', 'Trial', 'start']); ws.append(['GridShot', 'B', 1, 1])
    wb.save(root / 'staging.xlsx'); wb.close()
    score_cells = sheet_rows(root / 'All_Score.xlsx')
    staging_cells = sheet_rows(root / 'staging.xlsx')
    names = ['All_Score.xlsx', 'staging.xlsx', *(j['path'] for j in jobs)]
    before = {n: snapshot(root / n) for n in names}
    for j in jobs:
        j['sha256'] = before[j['path']]['sha256']
    for r in recordings:
        r['sha256'] = before[r['path']]['sha256']

    # Verified legacy scores/pairs, formed literally from the synthetic cells.
    by_key = {}
    scores = []
    for row in score_cells:
        v = {k: x['value'] for k, x in row['cells'].items()}
        subject = mapping[v['subject']]
        system = 'Cortex' if v['task'] == 'GridShot' else 'Vicon'
        item = dict(subject=subject, system=system, task=v['task'], condition=v['mouse'], capture_trial=v['trial'],
            score_trial=v['trial'], score_grain='recording_trial',
            score_source=dict(workbook='All_Score.xlsx', sha256=before['All_Score.xlsx']['sha256'], **row))
        for endpoint in ('Score', 'accuracy', 'hittcount'):
            value = v.get(endpoint)
            item[endpoint] = float(value) if type(value) in (int, float) else None
        scores.append(item)
        by_key[subject, v['task'], v['mouse'], v['trial']] = item
    pairs = []
    for j in jobs:
        trial = j['staging_trial'] if j['system'] == 'Cortex' and j['task'] == 'GridShot' else j['capture_trial']
        pairs.append(dict(motion=j, score=by_key[j['subject'], j['task'], j['condition'], trial]))
    manifest = dict(references=[], inputs_before=before, source_revisions=[], score_cells=score_cells,
        staging_cells=staging_cells, identity_mapping=mapping, scores=scores, jobs=jobs,
        endpoint_audit=[], score_key_audit=[], motion_key_audit=[], pair_failures=[], unmatched_motion=[])
    paths = {}; refs = {}

    def stage(alias, status, files=None, run=None):
        p = root / ('stage_' + alias); p.mkdir()
        (p / 'INCOMPLETE').write_text('Synthetic stage under construction.\n', encoding='utf-8')
        dump(p / 'run.json', dict(status=status, **(run or {})))
        for name, value in (files or {}).items(): dump(p / name, value)
        digest = seal(p)
        paths[alias] = p
        refs[alias] = dict(role=alias, path=p.relative_to(root).as_posix(), seal_sha256=digest)
        return refs[alias]

    def ref(alias, role=None): return dict(refs[alias], role=role or alias)

    def validator(alias, target, status='PASS'):
        checks = [dict(name='synthetic_known', passed=True)]
        if status == 'PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL':
            checks = dict(recordings=len(recordings), scalar_axis_checks_passed=True, csv_json_identity_passed=True,
                independent_synthetic_checks=1, figures=[dict(path='synthetic.svg', passed=True)],
                source_full_hashes_unchanged=True, seals_passed=True, limitations='Pure synthetic')
        return stage(alias, status, {'checks.json': checks},
            dict(report=refs[target]['path'], report_seal_sha256=refs[target]['seal_sha256']))

    stage('legacy_upstream_angles', 'ANGLES_AND_WORKSHEET_IDENTITY_VERIFIED_SCORE_POLICY_PENDING',
        {'jobs.json': jobs, 'identity_mapping.json': mapping, 'score_cells.json': score_cells,
         'staging_cells.json': staging_cells, 'inputs_before.json': before},
        dict(definition='M-R', staging_workbook='staging.xlsx'))
    stage('legacy_upstream_pairing', 'EXPLORATORY_WITH_AUTHORITATIVE_CORTEX_WORKSHEET_MAPPING',
        {'pairs.json': pairs}, dict(trial_policy='capture'))
    stage('legacy_reference', 'PASS_SECONDARY_EXPLORATORY_REPORT', {'score_cells.json': score_cells})
    validator('legacy_validation', 'legacy_reference')
    legacy = [ref('legacy_reference', 'reference'), ref('legacy_validation', 'validation'),
              ref('legacy_upstream_angles', 'upstream_angles'), ref('legacy_upstream_pairing', 'upstream_pairing')]
    manifest['references'] = legacy
    stage('performance_preflight', 'PASS_PERFORMANCE_MOTION_PREFLIGHT',
        {'references.json': legacy, 'source_manifest.json': manifest})
    stage('presentation_numeric_source', 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE', {'source_manifest.json': manifest})
    validator('presentation_numeric_validation', 'presentation_numeric_source')
    presentation = [ref('presentation_numeric_source'), ref('presentation_numeric_validation')]
    presented = dict(manifest, references=legacy + presentation)
    stage('performance_report', 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE',
        {'source_manifest.json': presented, 'numeric_reuse.json': dict(references=presentation, files=[], policy='synthetic')})
    validator('performance_validation', 'performance_report')
    stage('performance_delivery', 'PASS_FOUR_TASK_DELIVERY',
        {'references.json': [ref('performance_report', 'report'), ref('performance_validation', 'validation')]})
    stage('motion_speed_report', 'MOTION_TIME_STRUCTURE_FEASIBILITY_COMPLETE', {'recordings.json': recordings})
    validator('motion_speed_validation', 'motion_speed_report', 'PASS_MOTION_TIME_STRUCTURE_POSTSEAL_VALIDATION')
    audit_refs = [ref('motion_speed_report', 'motion_only_feasibility'), ref('motion_speed_validation', 'postseal_independent_validation'),
        ref('performance_report', 'report'), ref('performance_validation', 'validation'),
        ref('performance_delivery', 'delivery'), ref('performance_preflight', 'preflight'), *legacy]
    stage('audit_numeric_report', 'PASS_REFERENCE_FEASIBILITY_AUDIT_REFERENCE_INSUFFICIENT')
    validator('audit_numeric_validation', 'audit_numeric_report', 'PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL')
    stage('motion_audit', 'PASS_REFERENCE_FEASIBILITY_AUDIT_REFERENCE_INSUFFICIENT',
        {'references.json': audit_refs, 'packaging_reuse.json': dict(numeric_report=ref('audit_numeric_report'), numeric_validation=ref('audit_numeric_validation'))})
    validator('motion_audit_validation', 'motion_audit', 'PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL')
    stage('motion_delivery', 'PASS_INDEPENDENT_SEGMENTATION_FEASIBILITY_DELIVERY_REFERENCE_INSUFFICIENT',
        {'references.json': [ref('motion_audit', 'reference_feasibility_audit'), ref('motion_audit_validation', 'postseal_validation')]})
    stage('motion_preflight', 'PASS_MOTION_TIME_ROBUSTNESS_PREFLIGHT', {'recordings.json': recordings})
    old_refs = [ref('motion_' + n, n) for n in ('preflight', 'delivery', 'audit', 'audit_validation', 'speed_report', 'speed_validation')]

    computable = [r for r in recordings if r['status'] == 'COMPUTED_PROVISIONAL']
    ts = c['thresholds_mm_s']
    unsupported = ('synthetic_lf_2_I', 'padlen_21')
    no_moving = ('synthetic_lf_3_B', 50)
    base_rule = (c['baseline']['minimum_move_s'], c['baseline']['merge_low_gap_s'])

    def summary(r, scenario, i, t, equivalent):
        fraction, median = _metrics(r['job_id'], scenario, i, equivalent)
        if (r['job_id'], t) == no_moving:
            fraction, median = 1., None
        return dict(r, threshold_mm_s=t, low_speed_fraction=fraction, moving_speed_median=median)

    for phase in ('primary', 'secondary'):
        tables = {'references.json': old_refs, 'recordings.json': recordings}
        if phase == 'primary':
            base, grid = [], []
            for r in computable:
                for i, t in enumerate(ts):
                    base.append(summary(r, 'baseline', i, t, True))
                    for s in c['axes']['rule_grid']:
                        eq = (s['minimum_move_s'], s['merge_low_gap_s']) == base_rule
                        grid.append(dict(summary(r, s['id'], i, t, eq), minimum_move_s=s['minimum_move_s'],
                                         merge_low_gap_s=s['merge_low_gap_s'], is_baseline=eq))
            tables.update({'baseline_summaries.json': base, 'rule_grid.json': grid})
        else:
            marker, filt = [], []
            for r in computable:
                for s in c['axes']['filter']:
                    if (r['job_id'], s['id']) == unsupported:
                        filt.append(dict(r, filter_id=s['id'], status='NOT_SUPPORTED_SYNTHETIC', reason='SYNTHETIC_UNSUPPORTED_FILTER'))
                for i, t in enumerate(ts):
                    for s in c['axes']['marker_subset'][1:]:
                        marker.append(dict(summary(r, s['id'], i, t, False), marker_subset=s['marker_subset']))
                    for s in c['axes']['filter']:
                        if (r['job_id'], s['id']) != unsupported:
                            filt.append(dict(summary(r, s['id'], i, t, s['id'] == 'baseline'), filter_id=s['id']))
            tables.update({'marker_sensitivity.json': marker, 'filter_sensitivity.json': filt})
        stage(phase, 'MOTION_TIME_ROBUSTNESS_' + phase.upper() + '_COMPLETE', tables)
        validator(phase + '_validation', phase, 'PASS_MOTION_TIME_ROBUSTNESS_POSTSEAL')
    report_refs = [ref(n) for n in ('primary', 'secondary', 'primary_validation', 'secondary_validation')]
    stage('delivery', 'PASS_MOTION_TIME_ROBUSTNESS_DELIVERY_PROVISIONAL', {'references.json': report_refs})
    stage('workflow', 'PASS_MOTION_TIME_ROBUSTNESS_EXECUTED_WORKFLOW',
        {'references.json': [*report_refs, ref('delivery'), ref('motion_preflight', 'preflight')]})
    stage('robustness_final', 'PASS_FINAL_READING_DELIVERY_METHOD_PROVISIONAL',
        {'references.json': [ref('delivery'), ref('workflow'), *report_refs]})
    c['input']['entry'] = dict(ref('robustness_final'), status='PASS_FINAL_READING_DELIVERY_METHOD_PROVISIONAL')
    return dict(config=c, paths=paths, refs=refs, recordings=recordings, jobs=jobs,
                people=people, unsupported=unsupported, no_moving=no_moving)
