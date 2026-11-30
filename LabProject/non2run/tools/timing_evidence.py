"""Independent reread checks for probe evidence. Uses no timing implementation."""
import csv
import json
import math

import ezc3d
import numpy as np


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def number(token):
    try:
        return float(token)
    except ValueError:
        return math.nan


def escaped(token):
    return "'"+token if token.startswith(('=', '+', '-', '@', '\t', '\r')) else token


def verify_cortex_csv(root, report, pairs, samples):
    channels = report['emg_clocks']
    source = root/report['source_chain']['sources']['emg']
    observed = {r['channel']: [] for r in channels}
    saved = {(r['channel'], int(r['emg_raw_row'])): r for r in samples}
    assert len(saved) == len(samples), 'Duplicate exported sample identity.'
    checked_raw = 0
    with source.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        assert len([x for x in header if 'EMG' in x]) == len(channels), 'Omitted EMG channel.'
        for j, values in enumerate(reader):
            for channel in channels:
                name = channel['channel']
                ti, yi = channel['timestamp_column_index'], channel['signal_column_index']
                assert header[yi] == name
                observed[name].append(number(values[ti]))
                sample = saved.get((name, j))
                if sample is not None:
                    assert sample['timestamp_raw'] == escaped(values[ti]), 'Timestamp token changed.'
                    assert sample['signal_raw'] == escaped(values[yi]), 'Signal token changed.'
                    assert int(sample['emg_csv_line']) == j+2
                    checked_raw += 1
    assert checked_raw == len(saved), 'Exported row outside source.'
    window = report['confirmed_window']
    results = []
    if window is None:
        assert not pairs and not samples
        return {'status': 'blocked_no_unique_anchor_or_motion_window', 'channels_retained': len(channels)}
    fm = report['motion_axis']['rate']
    s = (float(report['source_chain']['staging']['start_frame'])-1)/fm
    t = report['trigger_candidates']['selected_index']/report['analog_axis']['rate']
    d = report['half_open_window_seconds']
    assert window['motion_start_index'] == float(report['source_chain']['staging']['start_frame'])-1
    assert window['motion_interval_s'] == [s, s+d]
    assert window['emg_interval_s'] == [s-t, s-t+d]
    for channel in channels:
        name = channel['channel']
        trace = [r for r in pairs if r['channel'] == name]
        if channel['local_window_status'] != 'passed_local_observed_timestamps_only':
            assert not trace, 'Blocked channel emitted mapping.'
            results.append({'channel': name, 'status': 'blocked_preserved', 'reason': channel['local_failure_reason']})
            continue
        ts = np.asarray(observed[name])
        expected = np.flatnonzero((ts >= s-t) & (ts < s-t+d))
        assert channel['local_window']['emg_slice'] == [int(expected[0]), int(expected[-1])+1]
        assert np.array_equal(expected, np.arange(expected[0], expected[-1]+1))
        assert len(trace) == window['motion_slice'][1]-window['motion_slice'][0]
        for mi, row in zip(range(*window['motion_slice']), trace):
            target = mi/fm-t
            # Brute force oracle, independent of production searchsorted.
            nearest = int(expected[np.argmin(np.abs(ts[expected]-target))])
            assert int(row['motion_index']) == mi
            assert int(row['emg_raw_row']) == nearest
            assert int(row['emg_csv_line']) == nearest+2
            assert math.isclose(float(row['mapped_emg_time_s']), target, abs_tol=1e-12)
            assert float(row['emg_timestamp_s']) == ts[nearest]
            assert math.isclose(float(row['nearest_error_s']), ts[nearest]-target, abs_tol=1e-12)
        results.append({'channel': name, 'status': 'passed_independent_observed_row_oracle',
                        'selected_samples': len(expected), 'motion_mappings_checked': len(trace)})
    return {'status': 'passed', 'raw_exported_tokens_checked': checked_raw,
            'raw_field_encoding': 'Excel formula-prefix escape; reversible, compared to original strings',
            'channels': results, 'scope': 'Observed rows and stated arithmetic only; no hardware sync proof.'}


def verify_written_evidence(root, output):
    report = json.loads((output/'cortex_timing.json').read_text(encoding='utf-8'))
    result = verify_cortex_csv(root, report, read_rows(output/'cortex_sample_mapping.csv'),
                              read_rows(output/'cortex_emg_window_samples.csv'))
    c = ezc3d.c3d(str(root/report['source_chain']['sources']['motion']))
    labels = c['parameters']['ANALOG']['LABELS']['value']
    trigger = c['data']['analogs'][0, labels.index('trigger1'), :]
    fa = float(c['header']['analogs']['frame_rate'])
    rows = read_rows(output/'cortex_trigger_samples.csv')
    assert len(rows) == len(trigger)
    for j, row in enumerate(rows):
        assert int(row['analog_relative_index']) == j
        assert float(row['c3d_time_s']) == j/fa
        assert float(row['trigger_value']) == trigger[j]
    result['trigger_raw_samples_checked'] = len(rows)
    result['trigger_status'] = report['trigger_candidates']['status']
    if np.isfinite(trigger).all() and 'threshold' in report['trigger_candidates']:
        threshold = 3*float(np.std(trigger[:51]))
        assert threshold == report['trigger_candidates']['threshold']
        edges = np.diff(np.r_[False, trigger >= threshold, False].astype(int))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        runs = [[int(a), int(b-1)] for a, b in zip(starts, stops) if b-a >= 10]
        candidates = [[r['start_index'], r['end_index_inclusive']] for r in report['trigger_candidates']['candidates']]
        assert runs == candidates, 'Historical candidates disagree with independent run segmentation.'
        result['trigger_candidate_oracle'] = 'passed_independent_contiguous_threshold_runs'
    return result
