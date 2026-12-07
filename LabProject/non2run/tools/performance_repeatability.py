"""Descriptive recording-score repeatability; never infer repeatability from time segments."""
import numpy as np
import pandas as pd

from performance_motion import CONDITIONS, finite_rows


def repeatability(frame, endpoint, expected_trials):
    required = ['subject', 'task', 'condition', 'capture_trial']
    if frame.duplicated(required).any():
        raise ValueError('DUPLICATE_REPEATABILITY_TRIAL')
    rows = []
    for (subject, task, condition), group in frame.groupby(required[:3], sort=True):
        available = endpoint in group and not (endpoint == 'hittcount' and task not in ('LargeFlick', 'SmallFlick'))
        valid = finite_rows(group, endpoint) if available else group.iloc[:0]
        valid = valid.sort_values('capture_trial')
        values = valid[endpoint].tolist() if available else []
        n = len(values)
        expected = expected_trials[task]
        status = ('NOT_ESTIMABLE_NO_REPEATS' if task == 'GridShot' else
                  'NOT_AVAILABLE_COLUMN' if not available else
                  'NOT_ESTIMABLE_NO_VALID_TRIALS' if n == 0 else
                  'NOT_ESTIMABLE_SINGLE_TRIAL' if n == 1 else 'DESCRIPTIVE_ONLY')
        rows.append(dict(subject=subject, task=task, condition=condition, endpoint=endpoint,
            n_trials=n, expected_trials=expected,
            complete=bool(n == expected and set(valid.capture_trial) == set(range(1, expected+1))),
            values=values, capture_trials=valid.capture_trial.tolist(),
            mean=float(np.mean(values)) if n else None,
            sd=float(np.std(values, ddof=1)) if n >= 2 and task != 'GridShot' else None,
            status=status, column_status='AVAILABLE' if available else 'NOT_AVAILABLE_COLUMN',
            order_status='CAPTURE_LABEL_IS_NOT_CONFIRMED_CHRONOLOGICAL_ORDER'))
    columns = ['subject', 'task', 'condition', 'endpoint', 'n_trials', 'expected_trials',
               'complete', 'values', 'capture_trials', 'mean', 'sd', 'status', 'column_status', 'order_status']
    return pd.DataFrame(rows, columns=columns)


def sd_contrast(summary, comparator, complete_only=True):
    if comparator not in CONDITIONS[1:]:
        raise ValueError('INVALID_COMPARATOR')
    if len(summary) and (summary.task.nunique() != 1 or summary.endpoint.nunique() != 1):
        raise ValueError('SINGLE_TASK_ENDPOINT_REQUIRED')
    if summary.duplicated(['subject', 'condition']).any():
        raise ValueError('DUPLICATE_REPEATABILITY_CELL')
    f = summary[summary.sd.notna()].copy()
    if complete_only:
        f = f.loc[f.complete.astype(bool)]
    b = f[f.condition == 'B']; c = f[f.condition == comparator]
    pairs = b.merge(c, on='subject', suffixes=('_B', '_C'), validate='one_to_one')
    pairs['equal_trial_counts'] = pairs.n_trials_B == pairs.n_trials_C
    if complete_only:
        pairs = pairs[pairs.equal_trial_counts].copy()
    pairs['sd_difference'] = pairs.sd_B - pairs.sd_C
    return dict(status='DESCRIPTIVE_ONLY' if len(pairs) else 'NOT_ESTIMABLE',
                comparator=comparator, n_pairs=len(pairs), complete_only=complete_only,
                mean_sd_difference=float(pairs.sd_difference.mean()) if len(pairs) else None,
                median_sd_difference=float(pairs.sd_difference.median()) if len(pairs) else None,
                inference='NO_SD_SUPERIORITY_TEST'), pairs
