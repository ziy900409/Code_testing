"""Pure synthetic sealed sources and workbook fixture; no participant data."""
from copy import deepcopy
from pathlib import Path
import sys

from openpyxl import Workbook

UNIT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_io import dump, sha, snapshot, seal
from asymmetry_exploration_run import sheet_rows


def build(root, config, mixed=False):
    """mixed adds a Vicon LargeFlick recording whose Score cell is blank while
    its hittcount column exists; GridShot has no hittcount column. Endpoint
    columns then mix None and numbers, the realistic multi-task shape."""
    root = Path(root)
    c = deepcopy(config)
    root.mkdir(exist_ok=True)
    wb = Workbook(); ws = wb.active; ws.title = 'GridShot'
    ws.append(['task', 'subject', 'mouse', 'trial', 'Score', 'accuracy'])
    ws.append(['GridShot', 'worksheet_fake', 'B', 1, 120, 60])
    if mixed:
        ws = wb.create_sheet('LargeFlick')
        ws.append(['task', 'subject', 'mouse', 'trial', 'Score', 'accuracy', 'hittcount'])
        ws.append(['LargeFlick', 'worksheet_fake_2', 'B', 1, None, 70, 3])
    wb.save(root / 'All_Score.xlsx'); wb.close()
    wb = Workbook(); ws = wb.active; ws.title = 'worksheet_fake'
    ws.append(['Task', 'Mouse', 'Trial', 'start']); ws.append(['GridShot', 'B', 1, 1])
    wb.save(root / 'staging.xlsx'); wb.close()
    (root / 'motion.bin').write_bytes(b'synthetic motion bytes; never parsed')
    score_cells = sheet_rows(root / 'All_Score.xlsx')
    staging_cells = sheet_rows(root / 'staging.xlsx')
    if mixed: (root / 'motion_2.bin').write_bytes(b'synthetic flick motion bytes; never parsed')
    before = {n: snapshot(root / n) for n in ('All_Score.xlsx', 'staging.xlsx', 'motion.bin', *(('motion_2.bin',) if mixed else ()))}
    job = dict(job_id='synthetic_recording', subject='synthetic_person', task='GridShot',
        condition='B', system='Cortex', capture_trial=2, staging_trial=1,
        start_1based=1, path='motion.bin', sha256=before['motion.bin']['sha256'])
    recording = dict(job, fs=100, raw_indices=[0, 15000], interval_indices=[0, 14999],
        source_unit='mm', length_to_mm=1, analysis_seconds=150, exposure_s=149.99,
        unsampled_tail_s=.01, status='COMPUTED_PROVISIONAL', reason=None)
    score = dict(subject='synthetic_person', system='Cortex', task='GridShot', condition='B',
        capture_trial=1, score_trial=1, score_grain='recording_trial', Score=120., accuracy=60.,
        hittcount=None, score_source=dict(workbook='All_Score.xlsx', sha256=before['All_Score.xlsx']['sha256'], **score_cells[0]))
    mapping = {'worksheet_fake': 'synthetic_person'}
    jobs, recordings, scores = [job], [recording], [score]
    if mixed:
        job2 = dict(job_id='synthetic_flick_recording', subject='synthetic_person_2', task='LargeFlick',
            condition='B', system='Vicon', capture_trial=1, staging_trial=None,
            start_1based=1, path='motion_2.bin', sha256=before['motion_2.bin']['sha256'])
        recordings.append(dict(job2, fs=100, raw_indices=[0, 2000], interval_indices=[0, 1999],
            source_unit='mm', length_to_mm=1, analysis_seconds=20, exposure_s=19.99,
            unsampled_tail_s=.01, status='COMPUTED_PROVISIONAL', reason=None))
        scores.append(dict(subject='synthetic_person_2', system='Vicon', task='LargeFlick', condition='B',
            capture_trial=1, score_trial=1, score_grain='recording_trial', Score=None, accuracy=70.,
            hittcount=3., score_source=dict(workbook='All_Score.xlsx', sha256=before['All_Score.xlsx']['sha256'], **score_cells[1])))
        jobs.append(job2)
        mapping['worksheet_fake_2'] = 'synthetic_person_2'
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
            checks = dict(recordings=1, scalar_axis_checks_passed=True, csv_json_identity_passed=True,
                independent_synthetic_checks=1, figures=[dict(path='synthetic.svg', passed=True)],
                source_full_hashes_unchanged=True, seals_passed=True, limitations='Pure synthetic')
        return stage(alias, status, {'checks.json': checks},
            dict(report=refs[target]['path'], report_seal_sha256=refs[target]['seal_sha256']))

    stage('legacy_upstream_angles', 'ANGLES_AND_WORKSHEET_IDENTITY_VERIFIED_SCORE_POLICY_PENDING',
        {'jobs.json': jobs, 'identity_mapping.json': mapping, 'score_cells.json': score_cells,
         'staging_cells.json': staging_cells, 'inputs_before.json': before},
        dict(definition='M-R', staging_workbook='staging.xlsx'))
    stage('legacy_upstream_pairing', 'EXPLORATORY_WITH_AUTHORITATIVE_CORTEX_WORKSHEET_MAPPING',
        {'pairs.json': [dict(motion=j, score=s) for j, s in zip(jobs, scores)]}, dict(trial_policy='capture'))
    stage('legacy_reference', 'PASS_SECONDARY_EXPLORATORY_REPORT', {'score_cells.json': score_cells,
        'source_chain.json': [ref('legacy_upstream_angles', 'upstream_angles'), ref('legacy_upstream_pairing', 'upstream_pairing')]})
    validator('legacy_validation', 'legacy_reference')
    legacy = [ref('legacy_reference', 'reference'), ref('legacy_validation', 'validation'),
              ref('legacy_upstream_angles', 'upstream_angles'), ref('legacy_upstream_pairing', 'upstream_pairing')]
    manifest['references'] = legacy
    stage('performance_preflight', 'PASS_PERFORMANCE_MOTION_PREFLIGHT',
        {'references.json': legacy, 'source_manifest.json': manifest})
    stage('presentation_numeric_source', 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE', {'source_manifest.json': manifest})
    validator('presentation_numeric_validation', 'presentation_numeric_source')
    presentation = [ref('presentation_numeric_source'), ref('presentation_numeric_validation')]
    presented_manifest = dict(manifest, references=legacy + presentation)
    stage('performance_report', 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE',
        {'source_manifest.json': presented_manifest, 'numeric_reuse.json': dict(references=presentation, files=[], policy='synthetic')})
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
    for phase in ('primary', 'secondary'):
        tables = {'references.json': old_refs, 'recordings.json': recordings}
        if phase == 'primary':
            tables.update(baseline_summaries=[], rule_grid=[])
            for rec, t in ((r, t) for r in recordings for t in c['thresholds_mm_s']):
                z = dict(rec, threshold_mm_s=t, low_speed_fraction=.25, moving_speed_median=10.)
                tables['baseline_summaries'].append(z)
                for scenario in c['axes']['rule_grid']:
                    tables['rule_grid'].append(dict(z, minimum_move_s=scenario['minimum_move_s'], merge_low_gap_s=scenario['merge_low_gap_s']))
        else:
            tables.update(marker_sensitivity=[], filter_sensitivity=[])
            for rec, t in ((r, t) for r in recordings for t in c['thresholds_mm_s']):
                z = dict(rec, threshold_mm_s=t, low_speed_fraction=.25, moving_speed_median=10.)
                for scenario in c['axes']['marker_subset'][1:]:
                    tables['marker_sensitivity'].append(dict(z, marker_subset=scenario['marker_subset']))
                for scenario in c['axes']['filter']:
                    tables['filter_sensitivity'].append(dict(z, filter_id=scenario['id']))
        for name in ('baseline_summaries', 'rule_grid', 'marker_sensitivity', 'filter_sensitivity'):
            if name in tables: tables[name + '.json'] = tables.pop(name)
        stage(phase, 'MOTION_TIME_ROBUSTNESS_' + phase.upper() + '_COMPLETE', tables)
        validator(phase + '_validation', phase, 'PASS_MOTION_TIME_ROBUSTNESS_POSTSEAL')
    report_refs = [ref(n) for n in ('primary', 'secondary', 'primary_validation', 'secondary_validation')]
    stage('delivery', 'PASS_MOTION_TIME_ROBUSTNESS_DELIVERY_PROVISIONAL', {'references.json': report_refs})
    stage('workflow', 'PASS_MOTION_TIME_ROBUSTNESS_EXECUTED_WORKFLOW',
        {'references.json': [*report_refs, ref('delivery'), ref('motion_preflight', 'preflight')]})
    stage('robustness_final', 'PASS_FINAL_READING_DELIVERY_METHOD_PROVISIONAL',
        {'references.json': [ref('delivery'), ref('workflow'), *report_refs]})
    c['input']['entry'] = dict(ref('robustness_final'), status='PASS_FINAL_READING_DELIVERY_METHOD_PROVISIONAL')
    return dict(config=c, paths=paths, refs=refs, recordings=recordings, job=job,
                score=score, manifest=presented_manifest)
