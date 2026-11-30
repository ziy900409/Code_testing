"""Cortex recording-relative timing. No processing, repair, or study paths."""
from decimal import Decimal, InvalidOperation

import numpy as np
from detecta import detect_onset

from timing import integer, interval, clock_axis


def task_window(motion, start, seconds, trigger_index, analog):
    index = integer(start) - 1
    if not 0 <= index < motion.count:
        raise ValueError('Stage start outside recording.')
    j = integer(trigger_index)
    if not 0 <= j < analog.count:
        raise ValueError('Trigger outside recording.')
    s = index / motion.rate
    t = j / analog.rate
    bounds = interval(motion, s, s + seconds)
    return {'motion_start_index': index, 'stage_start_recording_1based': integer(start),
            'motion_interval_s': [s, s + seconds], 'motion_slice': list(bounds),
            'trigger_analog_relative_index': j, 'trigger_time_s': t,
            'emg_interval_s': [s - t, s - t + seconds], 'offset_s': -t,
            'stage_basis': 'recording_1based; independent of header first_frame'}


def trigger_diagnostics(values, rate):
    x = np.asarray(values, dtype=float)
    result = {'method': 'historical detecta', 'baseline_samples': 51,
              'n_above': 10, 'n_below': 0, 'parameter_status': 'provisional',
              'index_basis': '0-based flattened analog; time=index/analog_rate',
              'candidates': [], 'selected_index': None}
    if len(x) < 51 or not np.isfinite(x).all():
        return {**result, 'status': 'blocked_invalid_trigger'}
    baseline = x[:51]
    sigma = float(np.std(baseline))
    threshold = 3 * sigma
    result.update(threshold=threshold, baseline_mean=float(np.mean(baseline)),
                  baseline_std=sigma, baseline_min=float(np.min(baseline)),
                  baseline_max=float(np.max(baseline)),
                  signal_quantiles=np.quantile(x, [0, .01, .5, .99, 1]).tolist())
    # Even degenerate rules retain their candidates, never use them as anchors.
    onset = detect_onset(x, threshold, n_above=10, n_below=0, show=False)
    result['candidates'] = [{'start_index': int(a), 'end_index_inclusive': int(b),
        'onset_s': float(a / rate), 'duration_s': float((b-a+1) / rate)} for a, b in onset]
    result['sensitivity_assumptions'] = 'Threshold multipliers .5/1/2; n_above 5/10/20; not new accepted parameters.'
    result['sensitivity'] = []
    for multiplier in [.5, 1, 2]:
        for n in [5, 10, 20]:
            found = detect_onset(x, threshold * multiplier, n_above=n, n_below=0, show=False)
            result['sensitivity'].append({'threshold_multiplier': multiplier, 'n_above': n,
                'candidates': found.tolist()})
    above = x >= threshold
    edges = np.diff(np.r_[False, above, False].astype(int))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    result['short_rejected_runs'] = [[int(a), int(b)] for a, b in zip(starts, stops) if b-a < 10]
    result['threshold_degenerate'] = threshold <= 0
    result['baseline_abnormal'] = bool(abs(result['baseline_mean']) > threshold or
                                      any(int(a) < 51 for a, _ in onset))
    if threshold <= 0:
        status = 'blocked_degenerate_threshold'
    elif result['baseline_abnormal']:
        status = 'blocked_baseline_abnormal'
    elif len(onset) == 0:
        status = 'blocked_no_onset'
    elif len(onset) != 1:
        status = 'blocked_multiple_onsets'
    else:
        status = 'unique_historical_candidate_provisional'
        result['selected_index'] = int(onset[0, 0])
    result['status'] = status
    result['sensitivity_same_onset'] = bool(len(onset) == 1 and all(
        len(r['candidates']) == 1 and r['candidates'][0][0] == int(onset[0, 0])
        for r in result['sensitivity']))
    return result


def decimal_quantum(token):
    """Last written decimal place, evidence only; not a device resolution."""
    try:
        d = Decimal(str(token))
        return float(Decimal(10) ** d.as_tuple().exponent) if d.is_finite() else np.nan
    except (InvalidOperation, ValueError, TypeError):
        return np.nan


def clock_diagnostics(timestamps, values, raw_tokens):
    ts, y = np.asarray(timestamps, float), np.asarray(values, float)
    valid = np.flatnonzero(np.isfinite(ts))
    result = {'total_rows': len(ts), 'time_origin_preserved': True,
              'row_basis': 'CSV data row 0-based; physical CSV line=row+2',
              'nonfinite_signal_rows': np.flatnonzero(~np.isfinite(y)).tolist(),
              'timestamp_missing_rows': np.flatnonzero(~np.isfinite(ts)).tolist(),
              'quantization_interpretation': 'Written precision only; rounding compatibility is not proof of uniform acquisition.'}
    if len(valid) < 3:
        return {**result, 'full_clock_status': 'blocked_insufficient_timestamps'}
    lo, hi = int(valid[0]), int(valid[-1])
    adjacent = np.flatnonzero(np.isfinite(ts[:-1]) & np.isfinite(ts[1:]))
    dt = ts[adjacent+1] - ts[adjacent]
    missing = np.flatnonzero(~np.isfinite(ts[lo:hi+1])) + lo
    result.update(first_valid_row=lo, last_valid_row=hi, first_valid_time_s=float(ts[lo]),
        last_valid_time_s=float(ts[hi]), internal_missing_timestamps=len(missing),
        internal_missing_rows=missing.tolist(), leading_missing_timestamps=lo,
        trailing_missing_timestamps=len(ts)-hi-1,
        trailing_finite_signal_rows=int(np.count_nonzero(np.isfinite(y[hi+1:]))),
        trailing_nonzero_signal_rows=int(np.count_nonzero(np.isfinite(y[hi+1:]) & (y[hi+1:] != 0))),
        duplicate_adjacent_rows=adjacent[dt == 0].tolist(),
        backward_adjacent_rows=adjacent[dt < 0].tolist(),
        adjacent_step_quantiles_s=np.quantile(dt, [0, .01, .5, .99, 1]).tolist() if len(dt) else [])
    if ts[hi] > ts[lo]:
        # Original row distance matters: missing rows never compress this estimate.
        step = (ts[hi]-ts[lo])/(hi-lo)
        prediction = ts[lo] + (valid-lo)*step
        residual = np.abs(ts[valid]-prediction)
        q = np.array([decimal_quantum(raw_tokens[i]) for i in valid])
        weight = (valid-lo)/(hi-lo)
        envelope = .5*(q + (1-weight)*q[0] + weight*q[-1])
        eps = 32*np.finfo(float).eps*max(1., float(np.max(np.abs(ts[valid]))))
        compatible = residual <= envelope + eps
        result.update(endpoint_row_rate_hz=float(1/step),
            max_grid_residual_samples=float(np.max(residual)/step),
            written_quantum_range_s=[float(np.nanmin(q)), float(np.nanmax(q))],
            rounding_envelope_compatible_rows=int(np.count_nonzero(compatible)),
            rounding_envelope_tested_rows=len(valid),
            rounding_envelope_status='compatible_possible_not_proven' if compatible.all() else 'unresolved_beyond_rounding_envelope',
            step_deviation_over_005_sample_rows=adjacent[np.abs(dt/step-1) > .05].tolist())
    try:
        clock_axis(ts[lo:hi+1], jitter_samples=.05)
        result['full_clock_status'] = 'uniform_valid_extent_only' if np.isfinite(y[lo:hi+1]).all() else 'blocked_signal_missing'
    except ValueError as exc:
        result['full_clock_status'] = 'blocked_internal_missing' if len(missing) else 'blocked_nonuniform_clock'
        result['full_clock_reason'] = str(exc)
    return result


def timestamp_window(timestamps, values, start, stop):
    """Select observed times with contiguous raw-row support. Never rebuild time."""
    ts, y = np.asarray(timestamps, float), np.asarray(values, float)
    if not np.isfinite([start, stop]).all() or start < 0 or start >= stop:
        raise ValueError('Invalid or negative EMG interval.')
    selected = np.flatnonzero(np.isfinite(ts) & (ts >= start) & (ts < stop))
    if not len(selected):
        raise ValueError('No EMG samples in interval.')
    lo, hi = int(selected[0]), int(selected[-1])+1
    guard_lo = max(0, lo-1) if ts[lo] > start else lo
    guard_hi = min(len(ts), hi+1)
    if hi < len(ts) and not np.isfinite(ts[hi]) and not np.isfinite(ts[hi:]).any():
        guard_hi = hi  # Declared timestamp padding; never infer from signal zeros.
    segment = ts[guard_lo:guard_hi]
    axis, qc = clock_axis(segment, jitter_samples=.05)
    if not np.isfinite(y[guard_lo:guard_hi]).all():
        raise ValueError('Nonfinite signal in local support.')
    eps = 32*np.finfo(float).eps*max(1., abs(start), abs(stop))
    if start < segment[0]-eps or stop > axis.support_stop+eps or (guard_hi > hi and stop > segment[-1]+eps):
        raise ValueError('EMG interval lacks full support; no clipping or extrapolation.')
    expected = np.arange(lo, hi)
    if not np.array_equal(selected, expected):
        raise ValueError('Missing or disordered timestamps in requested interval.')
    return {'emg_slice': [lo, hi], 'support_rows': [guard_lo, guard_hi],
        'support_time_s': [float(segment[0]), float(segment[-1])],
        'support_stop_s': axis.support_stop, 'rate_hz': axis.rate, 'qc': qc,
        'rate_estimation': 'local original contiguous row endpoints',
        'interval_s': [start, stop], 'interval_convention': '[start, stop)',
        'status': 'passed_local_observed_timestamps_only', 'full_clock_verified': False}


def observed_mapping(motion, window, timestamps, local, channel):
    ts = np.asarray(timestamps, float)
    lo, hi = local['emg_slice']
    actual = ts[lo:hi]
    rows = []
    for mi in range(*window['motion_slice']):
        mt = mi/motion.rate
        target = mt - window['trigger_time_s']
        right = int(np.searchsorted(actual, target))
        choices = [k for k in [right-1, right] if 0 <= k < len(actual)]
        k = min(choices, key=lambda k: (abs(actual[k]-target), k))
        original_row = lo+k
        rows.append({'channel': channel, 'motion_index': mi,
            'motion_header_frame': motion.first+mi, 'motion_time_s': mt,
            'mapped_emg_time_s': target, 'emg_raw_row': original_row,
            'emg_csv_line': original_row+2, 'emg_timestamp_s': float(ts[original_row]),
            'nearest_error_s': float(ts[original_row]-target)})
    return rows
