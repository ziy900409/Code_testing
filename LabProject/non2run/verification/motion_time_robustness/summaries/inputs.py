"""Synthetic inputs only. Expected answers are in checks.py."""


def rows():
    result = []
    for threshold in (1, 2):
        for job, value in (('alpha', 10), ('bravo', 20), ('charlie', 30)):
            result.append(dict(job_id=job, subject='synthetic_person', task='LargeFlick',
                condition='B', system='synthetic_system', fs=100,
                threshold_mm_s=threshold, low_speed_fraction=value/100,
                moving_speed_median=float(value)))
    return result


def build():
    return [dict(name='near_closed_band', args=[[4, 5, 6, 8], 100, [5], [.2]]),
            dict(name='three_equal_bins', call='time_bins',
                 args=[[0, 0, 10, 10, 0, 0, 10, 10, 10, 10],
                       [False, False, True, True, False, False, True, True, True, True], 100],
                 kwargs=dict(offset=13))]
