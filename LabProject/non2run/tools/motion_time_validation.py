"""Score-blind independent reference comparison. No IO or automatic method approval."""
import math
import numpy as np
from scipy import signal
from motion_time_structure import summarize, segment_speed, runs


def raw_speed(points, residuals, fs, lo, hi, length_to_mm, config, processing_state='raw'):
    p, r = np.asarray(points, float), np.asarray(residuals, float)
    if processing_state != 'raw':
        raise ValueError('PREVIOUSLY_FILTERED_SOURCE_REJECTED')
    if (p.ndim != 3 or p.shape[1:] != (3, 3) or r.shape != p.shape[:2]
            or not np.isfinite([fs, length_to_mm, lo, hi]).all() or fs <= 0 or length_to_mm <= 0
            or isinstance(lo, bool) or isinstance(hi, bool) or int(lo) != lo or int(hi) != hi
            or lo < 0 or hi > len(p) or hi <= lo):
        raise ValueError('INVALID_RAW_WINDOW')
    lo, hi = int(lo), int(hi)
    raw, residual = p[lo:hi], r[lo:hi]
    if not np.isfinite(raw).all() or not np.isfinite(residual).all() or (residual < 0).any():
        raise ValueError('INVALID_MOUSE_MARKER_IN_WINDOW')
    f = config['filter']
    if f['cutoff_hz'] >= fs/2 or len(raw) <= f['padlen']:
        raise ValueError('FILTER_NOT_SUPPORTED_BY_FS_OR_LENGTH')
    sos = signal.butter(f['order'], f['cutoff_hz'], fs=fs, output='sos')
    filtered = signal.sosfiltfilt(sos, raw*length_to_mm, axis=0,
                                 padtype=f['padtype'], padlen=f['padlen'])
    xy = filtered[:, :, :2].mean(axis=1)
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1)*fs
    return dict(speed=speed, centroid_xy_mm=xy, raw_indices=[lo, hi],
                interval_indices=[lo, hi-1], exposure_s=len(speed)/fs, fs=fs,
                minimum_move_samples=math.ceil(config['minimum_move_s']*fs-1e-10))


def reference_quality(ref, meta, config):
    """Evidence assertions come from hashed external records, never from velocity."""
    blockers = []
    if ref.get('independent') is not True:
        blockers.append('REFERENCE_NOT_INDEPENDENT')
    if ref.get('evidence_verified') is not True:
        blockers.append('REFERENCE_EVIDENCE_UNVERIFIED')
    if ref.get('c3d_sha256') != meta.get('c3d_sha256'):
        blockers.append('C3D_IDENTITY_UNVERIFIED')
    if ref.get('processing_state') != 'raw':
        blockers.append('RAW_PROCESSING_UNCONFIRMED')
    if ref.get('system') != meta.get('system') or ref.get('configuration_id') != meta.get('configuration_id'):
        blockers.append('REFERENCE_CONFIGURATION_CONFLICT')
    transfer = 'COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED' if ref.get('compatibility') == 'same_verified' else 'NOT_ESTABLISHED'
    if ref.get('compatibility') not in ('same_verified', 'different_configuration'):
        blockers.append('CONFIGURATION_UNCONFIRMED')
    fields = ('position_resolution_mm', 'time_resolution_s', 'speed_uncertainty_mm_s', 'sync_uncertainty_s')
    precision_ok = all(isinstance(ref.get(k), (int, float)) and not isinstance(ref[k], bool)
                       and np.isfinite(ref[k]) and ref[k] >= 0 for k in fields)
    if not precision_ok:
        blockers.append('REFERENCE_PRECISION_UNSPECIFIED')
    else:
        for key, limit in config['reference_requirements'].items():
            if limit is not None and ref[key] > limit:
                blockers.append('REFERENCE_PRECISION_INSUFFICIENT')
    sync = ref.get('sync', {})
    anchors = sync.get('anchors', [])
    residuals = []
    try:
        a, b = float(sync['scale']), float(sync['offset_s'])
        if not np.isfinite([a, b]).all() or a <= 0:
            raise ValueError()
        pairs = np.array([[x['reference_s'], x['c3d_s']] for x in anchors], float)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.isfinite(pairs).all():
            raise ValueError()
        fit = [x for x in anchors if x.get('role') == 'fit']
        check = [x for x in anchors if x.get('role') == 'check']
        if len(fit) < 2 or len(check) < 1 or len({x['reference_s'] for x in fit}) < 2:
            blockers.append('NO_INDEPENDENT_SYNC_CHECK')
        if not check or any(x['reference_s'] in {z['reference_s'] for z in fit} for x in check):
            blockers.append('SYNC_CHECK_NOT_DISTINCT')
        residuals = (pairs[:, 0]*a+b-pairs[:, 1]).tolist()
        if precision_ok and max(abs(x) for x in residuals) > ref['sync_uncertainty_s']+1e-12:
            blockers.append('SYNC_RESIDUAL_EXCEEDS_BOUND')
        lo, hi = meta['raw_indices']; fs = meta['fs']
        if pairs[:, 1].min() > lo/fs+1e-12 or pairs[:, 1].max() < (hi-1)/fs-1e-12:
            blockers.append('SYNC_EXTRAPOLATION_UNVERIFIED')
    except (ValueError, KeyError, TypeError, IndexError):
        blockers.append('TIME_MAPPING_UNVERIFIED')
    segments = ref.get('segments', [])
    try:
        if not segments:
            raise ValueError()
        previous = -np.inf
        for s in segments:
            vals = [s['start_s'], s['end_s'], s['speed_mm_s']]
            if not np.isfinite(vals).all() or vals[1] <= vals[0] or vals[0] < previous-1e-12 or vals[2] < 0:
                raise ValueError()
            if s['speed_mm_s'] == 0 and s.get('stationary_confirmed') is not True:
                blockers.append('STATIONARY_NOT_CONFIRMED')
            if s['speed_mm_s'] > 0 and s.get('displacement_confirmed') is not True:
                blockers.append('KNOWN_MOTION_NOT_CONFIRMED')
            previous = s['end_s']
    except (ValueError, KeyError, TypeError):
        blockers.append('REFERENCE_SEGMENTS_INVALID')
    diagnostics = None
    if precision_ok:
        uncertainty = ref['sync_uncertainty_s']+ref['time_resolution_s']/2
        diagnostics = dict(time_uncertainty_to_minimum_move=uncertainty/config['minimum_move_s'],
            time_uncertainty_to_merge_gap=uncertainty/config['merge_low_gap_s'],
            spatial_resolution_to_T_times_minimum_move={str(t):ref['position_resolution_mm']/(t*config['minimum_move_s'])
                for t in config['thresholds_mm_s']},
            interpretation='DIAGNOSTICS_ONLY_NOT_ACCEPTANCE_LIMITS')
    return dict(blockers=sorted(set(blockers)), sync_residuals_s=residuals, resolution_diagnostics=diagnostics,
                transfer_to_historical=transfer,
                precision_acceptance='UNSET' if any(v is None for v in config['reference_requirements'].values()) else 'DECLARED_LIMITS_ONLY')


def split_quality(refs):
    setting = {r['c3d_sha256'] for r in refs if r.get('split') == 'setting'}
    acceptance = {r['c3d_sha256'] for r in refs if r.get('split') == 'acceptance'}
    blockers = []
    if setting & acceptance:
        blockers.append('RECORDING_SPLIT_LEAKAGE')
    if not setting or not acceptance:
        blockers.append('SETTING_OR_ACCEPTANCE_MISSING')
    if any(r.get('split') not in ('setting', 'acceptance') for r in refs):
        blockers.append('UNKNOWN_SPLIT')
    return dict(blockers=blockers, setting_recordings=len(setting), acceptance_recordings=len(acceptance))


def confusion(prediction, truth, eligible):
    p, t, e = np.asarray(prediction, bool), np.asarray(truth, bool), np.asarray(eligible, bool)
    return dict(eligible_intervals=int(e.sum()), uncertain_intervals=int((~e).sum()),
        true_moving_intervals=int((p & t & e).sum()), true_low_intervals=int((~p & ~t & e).sum()),
        false_positive_intervals=int((p & ~t & e).sum()), false_negative_intervals=int((~p & t & e).sum()))


def segment_errors(estimated, expected, fs, offset):
    """One-to-one ordered matching by state and overlap; unmatched never hidden."""
    observed = [(a, b) for a, b, state in runs(estimated) if state]
    truth = [(a, b) for a, b, state in runs(expected) if state]
    used = set(); errors = []
    for a, b in truth:
        hits = [(max(0, min(b, d)-max(a, c)), i, c, d) for i, (c, d) in enumerate(observed) if i not in used]
        best = max(hits, default=(0, -1, 0, 0))
        if best[0] == 0:
            errors.append(dict(reference_raw_interval=[offset+a, offset+b], status='UNMATCHED_REFERENCE'))
            continue
        _, i, c, d = best; used.add(i)
        censored_start, censored_end = a == 0 or c == 0, b == len(expected) or d == len(estimated)
        errors.append(dict(reference_raw_interval=[offset+a, offset+b], estimated_raw_interval=[offset+c, offset+d],
            status='MATCHED', start_error_s=None if censored_start else (c-a)/fs,
            end_error_s=None if censored_end else (d-b)/fs, duration_error_s=((d-c)-(b-a))/fs,
            censored_start=censored_start, censored_end=censored_end))
    return dict(moving_segments=errors, unmatched_estimated=sum(i not in used for i in range(len(observed))),
                unmatched_reference=sum(x['status'] != 'MATCHED' for x in errors),
                matching_policy='ONE_TO_ONE_MAXIMUM_OVERLAP_GREEDY_IN_REFERENCE_ORDER')


def compare(raw, ref, meta, threshold, config):
    quality = reference_quality(ref, meta, config)
    if quality['blockers']:
        return dict(status='NOT_ESTIMABLE_REFERENCE_INVALID', quality=quality, threshold_mm_s=threshold)
    speed = np.asarray(raw['speed']); fs = meta['fs']; lo, hi = meta['raw_indices']
    if len(speed) != hi-lo-1 or raw['raw_indices'] != [lo, hi] or raw['fs'] != fs:
        raise ValueError('SIGNAL_REFERENCE_AXIS_CONFLICT')
    summary = summarize(speed, fs, threshold, config, lo)
    a, b = ref['sync']['scale'], ref['sync']['offset_s']
    left = (lo+np.arange(len(speed)))/fs
    right = left+1/fs
    target = np.full(len(speed), np.nan)
    target_nominal = np.full(len(speed), np.nan)
    u = ref['sync_uncertainty_s']+abs(a)*ref['time_resolution_s']/2
    for seg in ref['segments']:
        start, end = a*seg['start_s']+b, a*seg['end_s']+b
        nominal = (left >= start-1e-12) & (right <= end+1e-12)
        confident = (left-u >= start-1e-12) & (right+u <= end+1e-12)
        target[nominal & confident] = seg['speed_mm_s']
        target_nominal[nominal] = seg['speed_mm_s']
    du = ref['speed_uncertainty_mm_s']
    truth = target-du > threshold
    eligible = np.isfinite(target) & ((target-du > threshold) | (target+du <= threshold))
    raw_mask = speed > threshold
    final_mask = segment_speed(speed, fs, threshold, config['minimum_move_s'], config['merge_low_gap_s'])
    speed_error = speed[np.isfinite(target)]-target[np.isfinite(target)]
    full = bool(eligible.all())
    nominal_full = bool(np.isfinite(target_nominal).all())
    result = dict(status='COMPUTED_REFERENCE_DESCRIPTIVE', quality=quality, threshold_mm_s=threshold,
        method_status='PROVISIONAL_ACCEPTANCE_UNSET', summary=summary,
        reference_time_uncertainty_s=u, speed_reference_uncertainty_mm_s=du,
        reference_coverage_fraction=float(np.isfinite(target).mean()),
        raw_classification=confusion(raw_mask, truth, eligible),
        final_classification_against_raw_reference=confusion(final_mask, truth, eligible),
        displacement_present=any(s['speed_mm_s'] > 0 and s['displacement_confirmed'] for s in ref['segments']),
        speed_error_mm_s=dict(bias=float(np.mean(speed_error)), mae=float(np.mean(abs(speed_error))),
            maximum_absolute=float(np.max(abs(speed_error)))) if len(speed_error) else None,
        false_moving_s_stationary=float(np.sum(final_mask & (target == 0))/fs),
        stationary_eligible_s=float(np.sum(target == 0)/fs),
        apparent_stationary_speed_mm_s=dict(median=float(np.median(speed[target == 0])),
            maximum=float(np.max(speed[target == 0]))) if (target == 0).any() else None,
        low_fraction_error=None, moving_median_error_mm_s=None,
        full_reference_status='COMPLETE' if full else 'NOT_ESTIMABLE_UNCERTAIN_OR_UNCOVERED_INTERVALS')
    if full:
        ref_mask = segment_speed(target, fs, threshold, config['minimum_move_s'], config['merge_low_gap_s'])
        result['low_fraction_error'] = summary['low_speed_fraction']-float((~ref_mask).mean())
        reference_median = float(np.median(target[ref_mask])) if ref_mask.any() else None
        result['moving_median_error_mm_s'] = (summary['moving_speed_median']-reference_median
            if summary['moving_speed_median'] is not None and reference_median is not None else None)
        result['reference_summary'] = dict(low_speed_fraction=float((~ref_mask).mean()), moving_speed_median=reference_median)
        result['final_classification_against_rule_reference'] = confusion(final_mask, ref_mask, np.ones(len(speed), bool))
    if nominal_full:
        nominal_mask = target_nominal > threshold
        operational_ref = segment_speed(target_nominal, fs, threshold, config['minimum_move_s'], config['merge_low_gap_s'])
        result['nominal_reference_rule_impact'] = dict(changed_intervals=int((nominal_mask != operational_ref).sum()),
            raw_low_fraction=float((~nominal_mask).mean()), rule_low_fraction=float((~operational_ref).mean()))
        result['nominal_boundary_errors'] = segment_errors(final_mask, operational_ref, fs, lo)
        result['nominal_boundary_errors']['reference_uncertainty_s'] = u+1/fs
        result['nominal_fraction_error'] = summary['low_speed_fraction']-float((~operational_ref).mean())
        result['nominal_only_warning'] = 'SPEED_TIME_UNCERTAINTY_AND_SAMPLING_MUST_BE_CONSIDERED_NOT_EXACT_TRUTH'
    trim = math.ceil(config['boundary_trim_s']*fs)
    result['boundary_trim_summary'] = (summarize(speed[trim:-trim], fs, threshold, config, lo+trim)
        if trim > 0 and len(speed) > 2*trim else None)
    result['signal_rule_impact'] = dict(changed_intervals=int((raw_mask != final_mask).sum()),
        raw_low_fraction=float((~raw_mask).mean()), final_low_fraction=summary['low_speed_fraction'])
    return result
