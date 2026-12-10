"""Score-blind recording summaries. Internal diagnostics never certify validity."""
from collections import defaultdict
from itertools import combinations
import math

import numpy as np

METRICS = ('low_speed_fraction', 'moving_speed_median')
GROUP_KEYS = ('subject', 'task', 'condition', 'system')


def _numbers(values, name, positive=False):
    result = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError('INVALID_'+name)
        try:value = float(value)
        except (TypeError, ValueError):raise ValueError('INVALID_'+name) from None
        if not math.isfinite(value) or value < 0 or positive and value == 0:
            raise ValueError('INVALID_'+name)
        result.append(value)
    if not result or len(set(result)) != len(result):
        raise ValueError('INVALID_'+name)
    return sorted(result)


def _axis(speed, fs):
    if isinstance(fs, (bool, np.bool_)) or not isinstance(fs, (int, float, np.integer, np.floating)) or not np.isfinite(fs) or fs <= 0:
        raise ValueError('INVALID_FS')
    source = np.asarray(speed)
    if source.dtype.kind not in 'fiu':
        raise ValueError('INVALID_SPEED')
    s = np.asarray(source, dtype=float)
    if s.ndim != 1 or not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError('INVALID_SPEED')
    return s, float(fs)


def _rows(rows, thresholds, metrics):
    thresholds = _numbers(thresholds, 'THRESHOLDS', positive=True)
    metrics = tuple(metrics)
    if not metrics or len(set(metrics)) != len(metrics) or any(m not in METRICS for m in metrics):
        raise ValueError('INVALID_METRICS')
    groups = defaultdict(dict);identities = {};group_fs = {}
    for row in rows:
        # Deliberate field allowlist: never iterate or read Score/other metric fields.
        group = tuple(row.get(k) for k in GROUP_KEYS)
        job = row.get('job_id')
        if not all(isinstance(x, str) and x for x in (*group, job)):
            raise ValueError('INVALID_RECORDING_IDENTITY')
        threshold = row.get('threshold_mm_s')
        if isinstance(threshold, (bool, np.bool_)) or threshold not in thresholds:
            raise ValueError('UNKNOWN_THRESHOLD')
        threshold = float(threshold)
        fs = row.get('fs')
        if isinstance(fs, (bool, np.bool_)) or not isinstance(fs, (int, float, np.integer, np.floating)) or not np.isfinite(fs) or fs <= 0:
            raise ValueError('INVALID_FS')
        fs = float(fs)
        identity = (*group, fs)
        if job in identities and identities[job] != identity:
            raise ValueError('RECORDING_IDENTITY_OR_FS_CONFLICT')
        identities[job] = identity
        if group in group_fs and group_fs[group] != fs:
            raise ValueError('MIXED_NATIVE_FS_GROUP')
        group_fs[group] = fs
        key = (job, threshold)
        if key in groups[group]:
            raise ValueError('DUPLICATE_RECORDING_THRESHOLD')
        values = {};reasons = {}
        for metric in metrics:
            value = row.get(metric)
            if value is not None:
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                    raise ValueError('INVALID_METRIC_VALUE')
                value = float(value)
                if not math.isfinite(value) or value < 0 or metric == 'low_speed_fraction' and value > 1:
                    raise ValueError('INVALID_METRIC_VALUE')
            values[metric] = value
            reasons[metric] = row.get(metric+'_status') or row.get('status') or 'NOT_ESTIMABLE_VALUE_MISSING'
        source_reason = row.get('reason')
        if source_reason is not None and not isinstance(source_reason, str):
            raise ValueError('INVALID_SOURCE_REASON')
        groups[group][key] = dict(values=values, reasons=reasons, source_reason=source_reason)
    return groups, group_fs, thresholds, metrics


def near_threshold(speed, fs, thresholds, relative_half_widths):
    """Closed bands on all speed intervals; bands are assumptions, not error bounds."""
    s, fs = _axis(speed, fs)
    thresholds = _numbers(thresholds, 'THRESHOLDS', positive=True)
    widths = _numbers(relative_half_widths, 'BANDWIDTHS')
    rows = [];n = len(s)
    for threshold in thresholds:
        for width in widths:
            lower = threshold*(1-width);upper = threshold*(1+width)
            count = int(np.count_nonzero((s >= lower) & (s <= upper)))
            equal = int(np.count_nonzero(s == threshold))
            rows.append(dict(threshold_mm_s=threshold, relative_half_width=width,
                lower_mm_s=lower, upper_mm_s=upper, intervals=n,
                near_intervals=count, equal_threshold_intervals=equal,
                near_fraction=count/n if n else None, near_time_s=count/fs,
                equal_threshold_time_s=equal/fs, exposure_s=n/fs,
                status='COMPUTED_PROVISIONAL' if n else 'EMPTY_SPEED_INTERVALS',
                basis='ASSUMED_DIAGNOSTIC_BAND_NOT_MEASUREMENT_UNCERTAINTY'))
    return rows


def repeatability(rows, thresholds, metrics=METRICS):
    """Available and all-threshold common sets; sample SD uses recording-level n."""
    groups, fs_by_group, thresholds, metrics = _rows(rows, thresholds, metrics)
    output = dict(available=[], common=[], pairs=[], missing=[])
    for group in sorted(groups):
        lookup = groups[group];base = dict(zip(GROUP_KEYS, group));base['fs'] = fs_by_group[group]
        jobs = sorted({key[0] for key in lookup})
        for metric in metrics:
            common = [job for job in jobs if all((job,t) in lookup and lookup[job,t]['values'][metric] is not None for t in thresholds)]
            for threshold in thresholds:
                present = [job for job in jobs if (job,threshold) in lookup]
                available = [job for job in present if lookup[job,threshold]['values'][metric] is not None]
                for job in jobs:
                    row = lookup.get((job,threshold))
                    if row is None or row['values'][metric] is None:
                        output['missing'].append(dict(base, job_id=job, threshold_mm_s=threshold,
                            metric=metric, reason='MISSING_THRESHOLD_ROW' if row is None else row['reasons'][metric],
                            source_reason=None if row is None else row['source_reason']))
                for set_kind, selected in (('AVAILABLE', available), ('COMMON_ALL_THRESHOLDS', common)):
                    values = [lookup[job,threshold]['values'][metric] for job in selected]
                    n = len(values)
                    status = ('COMPUTED_PROVISIONAL' if n >= 2 else
                        'NOT_ESTIMABLE_NO_REPEATS' if n == 1 else 'NOT_ESTIMABLE_NO_VALUES')
                    stats = dict(base, metric=metric, threshold_mm_s=threshold, set_kind=set_kind,
                        n_expected=len(jobs), n_present=len(present), n=n, n_unique_recordings=n,
                        n_pairs=n*(n-1)//2, recording_ids=list(selected),
                        excluded_recording_ids=[job for job in jobs if job not in selected],
                        common_recording_ids=list(common),
                        mean=float(np.mean(values)) if n else None,
                        sample_sd=float(np.std(values, ddof=1)) if n >= 2 else None,
                        minimum=float(min(values)) if n else None,
                        maximum=float(max(values)) if n else None,
                        status=status, reason=None if n >= 2 else 'ONE_ESTIMABLE_RECORDING' if n else 'NO_ESTIMABLE_RECORDINGS',
                        sample_size_unit='UNIQUE_RECORDINGS', method_status='PROVISIONAL')
                    output['available' if set_kind == 'AVAILABLE' else 'common'].append(stats)
                    for job_a, job_b in combinations(selected, 2):
                        value_a = lookup[job_a,threshold]['values'][metric]
                        value_b = lookup[job_b,threshold]['values'][metric]
                        output['pairs'].append(dict(base, metric=metric, threshold_mm_s=threshold,
                            set_kind=set_kind, job_a=job_a, job_b=job_b,
                            value_a=value_a, value_b=value_b,
                            signed_difference=value_b-value_a, absolute_difference=abs(value_b-value_a),
                            n_unique_recordings_in_group=n, pairs_are_independent_samples=False,
                            status='COMPUTED_PROVISIONAL'))
    return output


def compare_recordings(rows, thresholds, metrics=METRICS):
    """Order changes between recordings; no chronology, correlation or inference."""
    groups, fs_by_group, thresholds, metrics = _rows(rows, thresholds, metrics)
    results = []
    for group in sorted(groups):
        lookup = groups[group];base = dict(zip(GROUP_KEYS, group));base['fs'] = fs_by_group[group]
        jobs = sorted({key[0] for key in lookup})
        for metric in metrics:
            common = {job for job in jobs if all((job,t) in lookup and lookup[job,t]['values'][metric] is not None for t in thresholds)}
            for job_a, job_b in combinations(jobs, 2):
                for threshold_a, threshold_b in combinations(thresholds, 2):
                    values = []
                    for job, threshold in ((job_a,threshold_a), (job_b,threshold_a),
                                           (job_a,threshold_b), (job_b,threshold_b)):
                        row = lookup.get((job,threshold))
                        values.append(None if row is None else row['values'][metric])
                    vaa,vba,vab,vbb = values
                    delta_a = vba-vaa if vaa is not None and vba is not None else None
                    delta_b = vbb-vab if vab is not None and vbb is not None else None
                    sign_a = None if delta_a is None else int(delta_a > 0)-int(delta_a < 0)
                    sign_b = None if delta_b is None else int(delta_b > 0)-int(delta_b < 0)
                    if sign_a is None or sign_b is None:status = 'NOT_ESTIMABLE'
                    elif sign_a == sign_b:status = 'TIE_BOTH' if sign_a == 0 else 'ORDER_PRESERVED'
                    elif sign_a == 0 or sign_b == 0:status = 'TIE_CHANGED'
                    else:status = 'ORDER_REVERSED'
                    atol = 1e-10 if metric == 'low_speed_fraction' else 1e-8
                    in_common = job_a in common and job_b in common
                    results.append(dict(base, metric=metric, job_a=job_a, job_b=job_b,
                        threshold_a_mm_s=threshold_a, threshold_b_mm_s=threshold_b,
                        value_job_a_at_threshold_a=vaa, value_job_b_at_threshold_a=vba,
                        value_job_a_at_threshold_b=vab, value_job_b_at_threshold_b=vbb,
                        difference_a=delta_a, difference_b=delta_b, sign_a=sign_a, sign_b=sign_b,
                        numerical_near_zero_a=None if delta_a is None else abs(delta_a) <= atol,
                        numerical_near_zero_b=None if delta_b is None else abs(delta_b) <= atol,
                        in_common_all_thresholds=in_common, status=status,
                        reason='MISSING_CANDIDATE_VALUE_OR_THRESHOLD_ROW' if status == 'NOT_ESTIMABLE' else None,
                        coverage_status='NOT_ESTIMABLE' if status == 'NOT_ESTIMABLE' else
                            'COMMON_ALL_THRESHOLDS' if in_common else 'PAIRWISE_ONLY',
                        interpretation='RELATIVE_VALUE_ORDER_NOT_CAPTURE_CHRONOLOGY',
                        pairs_are_independent_samples=False, method_status='PROVISIONAL'))
    return results


def time_bins(speed, mask, fs, offset=0, num_bins=3):
    """Partition the existing interval axis and global mask, without resegmentation."""
    s, fs = _axis(speed, fs);mask = np.asarray(mask)
    if mask.ndim != 1 or len(mask) != len(s) or not np.isin(mask, [False, True]).all():
        raise ValueError('INVALID_GLOBAL_MASK')
    if isinstance(offset, (bool, np.bool_)) or not isinstance(offset, (int, np.integer)) or offset < 0:
        raise ValueError('INVALID_OFFSET')
    if isinstance(num_bins, (bool, np.bool_)) or not isinstance(num_bins, (int, np.integer)) or num_bins < 1:
        raise ValueError('INVALID_NUMBER_BINS')
    offset = int(offset);num_bins = int(num_bins);mask = mask.astype(bool, copy=False)
    n = len(s);result = []
    for k in range(num_bins):
        a = k*n//num_bins;b = (k+1)*n//num_bins
        local = mask[a:b];count = b-a;moving = int(local.sum());low = count-moving
        selected = s[a:b][local]
        result.append(dict(bin_index=k, raw_interval=[offset+a, offset+b],
            time_interval_s=[(offset+a)/fs, (offset+b)/fs], intervals=count,
            exposure_s=count/fs, low_time_s=low/fs, moving_time_s=moving/fs,
            moving_intervals=moving, low_speed_intervals=low,
            low_speed_fraction=low/count if count else None,
            moving_speed_median=float(np.median(selected)) if moving else None,
            low_speed_fraction_status='COMPUTED_PROVISIONAL' if count else 'EMPTY_TIME_BIN',
            moving_speed_median_status='COMPUTED_PROVISIONAL' if moving else
                'NOT_ESTIMABLE_NO_MOVING_INTERVALS' if count else 'EMPTY_TIME_BIN',
            status='COMPUTED_PROVISIONAL' if count else 'EMPTY_TIME_BIN',
            left_censored=bool(count), right_censored=bool(count),
            continues_from_previous_bin=bool(count and a > 0 and mask[a] == mask[a-1]),
            continues_into_next_bin=bool(count and b < n and mask[b-1] == mask[b]),
            start_state=('moving' if mask[a] else 'low_speed') if count else None,
            end_state=('moving' if mask[b-1] else 'low_speed') if count else None,
            segmentation_policy='GLOBAL_MASK_SLICE_NO_RESEGMENTATION', method_status='PROVISIONAL'))
    return result
