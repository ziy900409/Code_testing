"""Synthetic inputs only; no participant data or private paths."""
from copy import deepcopy


def recording(person, condition, capture, motion, score, task='LargeFlick', angle=2.):
    job_id = f'{task}_{person}_{condition}_{capture}'
    src = dict(workbook='synthetic.xlsx', sheet=task, excel_row=job_id,
               cells={'Score':dict(cell=job_id, value=score, cache=score, type='n')})
    return dict(subject=person, system='Synthetic', task=task, condition=condition,
        capture_trial=capture, staging_trial=None, job_id=job_id, trial=job_id,
        path=job_id+'.c3d', sha256='synthetic', fs=100., source_unit='mm', length_to_mm=1.,
        raw_indices=[0,2000], start_1based=1, analysis_seconds=20,
        score_source=src, score_trial=capture, score_grain='recording_trial', Score=score,
        heading_area=motion, heading_area_status='VALID' if motion is not None else 'NOT_AVAILABLE',
        heading_area_reason=None if motion is not None else 'SYNTHETIC_MISSING',
        mr_angle_sd=angle, mr_angle_sd_status='REUSED_VERIFIED_SUMMARY' if angle is not None else 'NOT_AVAILABLE',
        mr_angle_sd_reason=None if angle is not None else 'SYNTHETIC_MISSING')


def jobs(rows):
    result=[]
    for row in rows:
        j=deepcopy(row)
        j['score_evidence']={k:deepcopy(row[k]) for k in ('subject','system','task','condition','capture_trial',
                           'score_trial','score_grain','score_source','Score')}
        result.append(j)
    return result


def build():
    from personal_condition_response import stats
    return [dict(name='two_trials',args=[[10.,14.]]),dict(name='single_trial',args=[[3.]])]
