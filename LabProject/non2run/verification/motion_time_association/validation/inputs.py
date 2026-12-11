"""Pure synthetic acceptance inputs; no participant or recording data."""
import pandas as pd
from copy import deepcopy
import json
from pathlib import Path


def model_case(groups=6, varying_slopes=False):
    rows = []
    for g in range(groups):
        for c, condition in enumerate(('B', 'I', 'DA', 'HS')):
            for trial, (u, v) in enumerate(zip((-1., 0., 1.), (1., -2., 1.)), 1):
                slope_delta = (g-(groups-1)/2)/10 if varying_slopes else 0.
                rows.append(dict(subject=f'synthetic_{g}', task='LargeFlick',
                    condition=condition, capture_trial=trial,
                    moving_speed_median=2+10*g+3*c+u,
                    Score=1000-100*g+5*c+(2+slope_delta)*u+v,
                    accuracy=50+.01*((2+slope_delta)*u+v), hittcount=100+trial))
    return pd.DataFrame(rows)


def gate_cases():
    source = model_case(varying_slopes=True)
    no_x = source.assign(moving_speed_median=1.)
    no_y = source.copy()
    no_y['Score'] = [1000-100*int(s.rsplit('_', 1)[1])+5*('B','I','DA','HS').index(c)
                     for s, c in zip(no_y.subject, no_y.condition)]
    rank = source.copy()
    rank['moving_speed_median'] = rank.condition.map({'B': 0., 'I': 1., 'DA': 2., 'HS': 3.})
    return {'one_group': model_case(1), 'five_groups': model_case(5),
            'no_x': no_x, 'no_adjusted_y': no_y, 'rank': rank}


def config():
    return json.loads((Path(__file__).parents[1]/'analysis_config.json').read_text(encoding='utf-8-sig'))


def cohort_case():
    c = config()
    rows = []
    for person in (0, 1):
        for condition in ('B', 'I', 'DA'):
            job = f'synthetic_{person}_{condition}'
            for axis, scenarios in c['axes'].items():
                for scenario in scenarios:
                    for threshold in c['thresholds_mm_s']:
                        fraction, median = .25, 10.
                        if person == 0 and condition == 'B' and axis == 'baseline' and threshold == 50:
                            median = None
                        if person == 0 and condition == 'I' and axis == 'filter' and scenario['id'] == 'cutoff_6' and threshold == 20:
                            fraction = None
                        rows.append(dict(job_id=job, subject=f'synthetic_{person}', task='LargeFlick',
                            condition=condition, system='Vicon', fs=100., capture_trial=1,
                            scenario_axis=axis, scenario_id=scenario['id'], threshold_mm_s=threshold,
                            low_speed_fraction=fraction, moving_speed_median=median,
                            low_speed_fraction_status='COMPUTED_PROVISIONAL' if fraction is not None else 'NOT_AVAILABLE',
                            moving_speed_median_status='COMPUTED_PROVISIONAL' if median is not None else 'NOT_ESTIMABLE_NO_MOVING_INTERVALS',
                            low_speed_fraction_reason=None if fraction is not None else 'SYNTHETIC_MISSING',
                            moving_speed_median_reason=None if median is not None else 'NO_RETAINED_MOVING_INTERVALS',
                            Score=None if person == 1 and condition == 'DA' else 100.,
                            accuracy=75., hittcount=10, Score_status='VALID', accuracy_status='VALID', hittcount_status='VALID',
                            original_status='COMPUTED_PROVISIONAL', original_reason=None,
                            row_source=dict(file='synthetic.json', row_index=len(rows))))
    return rows, c


def normalize_case():
    c = config()
    good = dict(job_id='synthetic_good', subject='synthetic_person', task='LargeFlick',
        condition='B', system='Vicon', fs=100., capture_trial=1,
        status='COMPUTED_PROVISIONAL', reason=None, raw_indices=[0, 2000],
        interval_indices=[0, 1999], source_unit='mm', length_to_mm=1.)
    bad = dict(good, job_id='synthetic_invalid', capture_trial=2,
        status='NOT_AVAILABLE', reason='INVALID_MOUSE_MARKER_IN_WINDOW')
    primary = dict(baseline_summaries=[], rule_grid=[])
    secondary = dict(marker_sensitivity=[], filter_sensitivity=[])
    for threshold in c['thresholds_mm_s']:
        base = dict(good, threshold_mm_s=threshold, low_speed_fraction=.25,
                    moving_speed_median=None if threshold == 50 else 10.)
        primary['baseline_summaries'].append(base)
        primary['baseline_summaries'].append(dict(bad, threshold_mm_s=threshold,
            low_speed_fraction=None, moving_speed_median=None))
        for scenario in c['axes']['rule_grid']:
            primary['rule_grid'].append(dict(base, minimum_move_s=scenario['minimum_move_s'],
                merge_low_gap_s=scenario['merge_low_gap_s'], is_baseline=scenario['id']=='min_0.1_gap_0.05'))
        for scenario in c['axes']['marker_subset'][1:]:
            secondary['marker_sensitivity'].append(dict(base, marker_subset=scenario['marker_subset'],
                baseline_low_speed_fraction=.25, baseline_moving_speed_median=base['moving_speed_median']))
        for scenario in c['axes']['filter']:
            if scenario['id'] == 'cutoff_20':
                continue
            secondary['filter_sensitivity'].append(dict(base, filter_id=scenario['id'],
                baseline_low_speed_fraction=.25, baseline_moving_speed_median=base['moving_speed_median']))
    secondary['filter_sensitivity'].append(dict(good, filter_id='cutoff_20',
        status='NOT_SUPPORTED', reason='SYNTHETIC_UNSUPPORTED_FILTER'))
    return [good, bad], primary, secondary, c
