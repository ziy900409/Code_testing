"""Synthetic design inputs only; no study subjects, paths, or observations.

Expected answers belong to the independently frozen checks, not this file.
The normalized-row interface is provisional until the parent SPEC is frozen.
"""
from copy import deepcopy
from math import sin


THRESHOLDS = (1, 2, 5, 10, 20, 50)
TASKS = ('LargeFlick', 'SmallFlick', 'SmallTrack', 'GridShot')
CONDITIONS = ('B', 'I', 'DA', 'HS')


def build_rows(tasks=TASKS, people=8, scenarios=None):
    """Repeated recordings with subject offsets and condition effects.

    Synthetic within-person changes vary across condition and capture. The two
    native-fs levels deliberately follow instrument identity, never resampling.
    """
    scenarios = scenarios or [('baseline', 'baseline')]
    rows = []
    for task_index, task in enumerate(tasks):
        for person in range(people):
            for condition_index, condition in enumerate(CONDITIONS):
                for capture in (1, 2, 3):
                    variation = sin((person + 1) * (capture + 2) + condition_index)
                    fraction = .4 + .05 * variation + .004 * person
                    median = 20 + 2 * variation + .1 * person
                    endpoint = 50 * person + 7 * condition_index + 3 * median
                    endpoint += .2 * sin(person + 2 * capture + condition_index)
                    job = f'synthetic_{task}_{person}_{condition}_{capture}'
                    for axis, scenario in scenarios:
                        for threshold in THRESHOLDS:
                            rows.append(dict(
                                job_id=job, subject=f'synthetic_{person}', task=task,
                                condition=condition, system='Vicon' if person < 4 else 'Cortex',
                                fs=100. if person < 4 else 120., capture_trial=capture,
                                threshold_mm_s=threshold, scenario_axis=axis, scenario_id=scenario,
                                low_speed_fraction=fraction + .001 * threshold,
                                moving_speed_median=median + .01 * threshold,
                                low_speed_fraction_status='COMPUTED_PROVISIONAL',
                                moving_speed_median_status='COMPUTED_PROVISIONAL',
                                Score=endpoint + task_index,
                                accuracy=70 + 3 * variation + condition_index,
                                hittcount=100 + person + capture if task in TASKS[:2] else None))
    return rows


def build():
    """Input variants covering cohort changes, gates, and strict validation."""
    complete = build_rows()
    missing_median = deepcopy(complete)
    for row in missing_median:
        if row['job_id'] == 'synthetic_LargeFlick_0_B_1' and row['threshold_mm_s'] == 50:
            row['moving_speed_median'] = None
            row['moving_speed_median_status'] = 'NOT_ESTIMABLE_NO_MOVING_INTERVALS'
    missing_endpoint = deepcopy(complete)
    for row in missing_endpoint:
        if row['job_id'] == 'synthetic_LargeFlick_1_B_1':
            row['accuracy'] = None
    no_b = [row for row in complete
            if not (row['subject'] == 'synthetic_0' and row['condition'] == 'B')]
    return dict(complete=complete, missing_median=missing_median,
                missing_endpoint=missing_endpoint, no_b=no_b,
                fewer_people=build_rows(people=5),
                stress=build_rows(scenarios=[('filter', 'baseline'), ('filter', 'cutoff_6')]))
