"""Descriptive subject-level condition responses, with recording-local joint validity."""
from collections import Counter
import json
import math
from pathlib import PureWindowsPath

import numpy as np

TASKS = ('LargeFlick', 'SmallFlick', 'SmallTrack', 'GridShot')
METRICS = ('heading_area', 'mr_angle_sd')
COMPARATORS = ('I', 'DA', 'HS')
SETS = ('available', 'complete')
UNITS = {'heading_area': 'mm²', 'mr_angle_sd': '度', 'Score': '原單位'}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def positive_int(value):
    try:
        number = float(value)
        return int(number) if number > 0 and number == int(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def key(row):
    return row['subject'], row['task'], row['condition'], positive_int(row.get('capture_trial'))


def physical(row):
    return str(PureWindowsPath(row.get('path', ''))).lower(), tuple(row.get('raw_indices', []))


def score_key(row):
    s = row.get('score_source') or {}
    return s.get('workbook'), s.get('sheet'), s.get('excel_row')


def prepare(records, jobs):
    """Isolate every member of conflicting keys; verify against the fixed manifest jobs."""
    counts = [Counter(map(fn, records)) for fn in (key, lambda r:r['job_id'], physical, score_key)]
    job_counts = Counter(j['job_id'] for j in jobs)
    by_job = {j['job_id']:j for j in jobs if job_counts[j['job_id']] == 1}
    result = []
    for index, row in enumerate(records):
        reasons = []
        for fn, count, label in zip((key, lambda r:r['job_id'], physical, score_key), counts,
                ('DUPLICATE_RECORDING_KEY', 'DUPLICATE_JOB_ID', 'DUPLICATE_PHYSICAL_SOURCE', 'DUPLICATE_SCORE_CELL')):
            if count[fn(row)] > 1 and (label != 'DUPLICATE_SCORE_CELL' or all(v is not None for v in fn(row))):
                reasons.append(label)
        job = by_job.get(row['job_id'])
        if job is None:
            reasons.append('MANIFEST_JOB_MISSING_OR_DUPLICATED')
        else:
            fields = ('subject', 'system', 'task', 'condition', 'path', 'sha256', 'fs',
                      'source_unit', 'length_to_mm', 'raw_indices', 'start_1based', 'analysis_seconds')
            if any(row.get(k) != job.get(k) for k in fields):
                reasons.append('MOTION_SOURCE_OR_WINDOW_CONFLICT')
            if (positive_int(row.get('capture_trial')) is None
                    or positive_int(row.get('capture_trial')) != positive_int(job.get('capture_trial'))
                    or row.get('trial') != row.get('job_id')):
                reasons.append('CAPTURE_OR_TRIAL_CONFLICT')
            evidence = job.get('score_evidence')
            if not evidence:
                reasons.append('SCORE_SOURCE_UNPAIRED')
            else:
                if (key(row) != key(evidence) or row.get('system') != evidence.get('system')
                        or row.get('score_source') != evidence.get('score_source')
                        or row.get('score_grain') != 'recording_trial'
                        or positive_int(row.get('score_trial')) != positive_int(evidence.get('score_trial'))
                        or row.get('Score') != evidence.get('Score')):
                    reasons.append('SCORE_SOURCE_OR_VALUE_CONFLICT')
        result.append(dict(row_id=index, recording=row, source_reasons=reasons))
    return result


def stats(values):
    return dict(n=len(values), mean=float(np.mean(values)) if values else None,
                sd=float(np.std(values, ddof=1)) if len(values) >= 2 else None)


def calculate(prepared, expected):
    """Each contrast has its own eligible recordings, condition means and people."""
    audits, cells, points, summaries, figure_sets = [], [], [], [], []
    for task in TASKS:
        for metric in METRICS:
            for comparator in COMPARATORS:
                part = [r for r in prepared if r['recording']['task'] == task
                        and r['recording']['condition'] in ('B', comparator)]
                people = sorted({r['recording']['subject'] for r in part})
                valid = []
                for item in part:
                    row = item['recording']; why = list(item['source_reasons'])
                    if not finite(row.get('Score')): why.append('MISSING_OR_NONFINITE_SCORE')
                    if not finite(row.get(metric)) or (finite(row.get(metric)) and row[metric] < 0):
                        why.append('MISSING_NONFINITE_OR_NEGATIVE_'+metric.upper())
                    accepted = 'VALID' if metric == 'heading_area' else 'REUSED_VERIFIED_SUMMARY'
                    if row.get(metric+'_status') != accepted:
                        why.append('INVALID_METRIC_STATUS:'+str(row.get(metric+'_reason')))
                    audit = dict(task=task, metric=metric, comparator=comparator, row_id=item['row_id'],
                                 subject=row['subject'], condition=row['condition'], included=not why,
                                 reasons=why, Score=row.get('Score'), motion=row.get(metric),
                                 upstream_metric_reason=row.get(metric+'_reason'))
                    audits.append(audit)
                    if not why: valid.append(item)
                contrast_points = []
                for person in people:
                    person_cells = {}
                    for condition in ('B', comparator):
                        subset = [r for r in valid if r['recording']['subject'] == person
                                  and r['recording']['condition'] == condition]
                        raw = [r['recording'] for r in subset]
                        sx = stats([r[metric] for r in raw]); sy = stats([r['Score'] for r in raw])
                        cell = dict(task=task, metric=metric, comparator=comparator, subject=person,
                             condition=condition, n=sx['n'], expected=expected[task],
                             complete=sx['n'] == expected[task], mean_motion=sx['mean'], sd_motion=sx['sd'],
                             mean_Score=sy['mean'], sd_Score=sy['sd'],
                             row_ids=[r['row_id'] for r in subset], job_ids=[r['job_id'] for r in raw],
                             captures=[r['capture_trial'] for r in raw])
                        cells.append(cell); person_cells[condition] = cell
                    b, c = person_cells['B'], person_cells[comparator]
                    if b['n'] > 0 and c['n'] > 0:
                        point = dict(task=task, metric=metric, comparator=comparator, subject=person,
                            n_B=b['n'], n_C=c['n'], expected=expected[task], complete=b['complete'] and c['complete'],
                            mean_motion_B=b['mean_motion'], mean_motion_C=c['mean_motion'],
                            mean_Score_B=b['mean_Score'], mean_Score_C=c['mean_Score'],
                            sd_motion_B=b['sd_motion'], sd_motion_C=c['sd_motion'],
                            sd_Score_B=b['sd_Score'], sd_Score_C=c['sd_Score'],
                            delta_motion=b['mean_motion'] - c['mean_motion'],
                            delta_Score=b['mean_Score'] - c['mean_Score'],
                            B_rows=b['row_ids'], C_rows=c['row_ids'], B_jobs=b['job_ids'], C_jobs=c['job_ids'])
                        contrast_points.append(point); points.append(point)
                for selection in SETS:
                    selected = [p for p in contrast_points if selection == 'available' or p['complete']]
                    summary = dict(task=task, metric=metric, comparator=comparator, selection=selection,
                        n=len(selected), subjects=[p['subject'] for p in selected],
                        mean_delta_motion=stats([p['delta_motion'] for p in selected])['mean'],
                        mean_delta_Score=stats([p['delta_Score'] for p in selected])['mean'],
                        sd_delta_motion=stats([p['delta_motion'] for p in selected])['sd'],
                        sd_delta_Score=stats([p['delta_Score'] for p in selected])['sd'])
                    for sx, sy, name in ((1,1,'motion_up_Score_up'), (1,-1,'motion_up_Score_down'),
                                        (-1,1,'motion_down_Score_up'),(-1,-1,'motion_down_Score_down')):
                        summary[name] = sum(sx*p['delta_motion'] > 0 and sy*p['delta_Score'] > 0 for p in selected)
                    summary['on_axis'] = sum(p['delta_motion'] == 0 or p['delta_Score'] == 0 for p in selected)
                    summaries.append(summary)
                    figure_sets.append(dict(task=task, metric=metric, comparator=comparator, selection=selection,
                        subjects=summary['subjects'], n=len(selected),
                        row_ids=[r for p in selected for r in p['B_rows']+p['C_rows']],
                        excluded_subjects=[dict(subject=s, reason='NO_JOINT_VALID_RECORDINGS_IN_B_OR_C'
                            if not any(p['subject']==s for p in contrast_points) else 'INCOMPLETE_EXPECTED_TRIAL_COUNTS')
                            for s in people if s not in summary['subjects']]))
    return dict(audit=audits, cells=cells, points=points, summaries=summaries, figure_sets=figure_sets)
