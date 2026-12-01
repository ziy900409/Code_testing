"""Invented integration recipe. These parameters are never research defaults."""
import copy
import numpy as np

from calibration import cluster_basis, transform_point, virtual_marker
from cortex_timing import task_window, timestamp_window
from ellipse_metrics import ellipse_metrics
from filtering import butter_sos, zero_phase
from joint_rotation import relative_rotation
from kinematic_angles import angle_between, euler_angles
from mvc_preprocess import rectify, trial_maximum, across_trials
from normalization import diagnostic_percent
from peak_detection import local_peaks
from peak_windows import peak_windows
from reproduction_io import ReproductionError
from segment_frames import arm_frame, forearm_frame, hand_frame
from spectral_metrics import spectral_median, linear_slope
from timing import SampleAxis
from window_summary import describe, block_means


def fixture(owner='invented_subject_A'):
    channels = []
    for label, fs, amplitude in [('a', 100, 2), ('b', 80, 5)]:
        t = .05 + np.arange(120) / fs
        raw = amplitude * np.sin(2 * np.pi * 5 * t) + amplitude / 2
        channels.append(dict(name=label, owner=owner, fs=fs, times=t.tolist(),
                             values=raw.tolist(), unit='invented_voltage',
                             source_id='invented_' + owner + '_' + label))
    return dict(owner=owner, system='invented_clock_system', channels=channels,
                motion=dict(rate=10, count=20, first=41), analog=dict(rate=10, count=30, first=7),
                start=3, seconds=.4, trigger_index=1,
                filter=dict(order=2, cutoff=10, btype='lowpass', padtype='odd', padlen=9),
                denominators=dict(owner=owner, channels=['b', 'a'], values=[10, 4],
                                  unit='invented_voltage', source_id='invented_mvc_' + owner),
                peak=dict(before=.02, after=.03, grid_tolerance=1e-10, polarity='positive', height=0),
                spectrum=dict(weighting='power', grid='fft'),
                ellipse=dict(area_factor=5.99, radius_factor=2.45, ratio_mode='axes'),
                kinematics=dict(arm_rule='cross_product_proposal', side='right',
                                sequence='zxy', convention='intrinsic'),
                block_seconds=.1, tail='reject', kind='SYNTHETIC_ONLY')


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def compose_trial(config):
    config = copy.deepcopy(config)
    if config['kind'] != 'SYNTHETIC_ONLY':
        raise ReproductionError('SYNTHETIC_RECIPE_ONLY')
    owner, denominator = config['owner'], config['denominators']
    if denominator['owner'] != owner or not denominator['source_id']:
        raise ReproductionError('CROSS_OWNER_DENOMINATOR')
    channels = config['channels']
    names = [c['name'] for c in channels]
    if len(set(names)) != len(names) or set(names) != set(denominator['channels']):
        raise ReproductionError('CHANNEL_SET_MISMATCH')
    motion, analog = SampleAxis(**config['motion']), SampleAxis(**config['analog'])
    window = task_window(motion, config['start'], config['seconds'], config['trigger_index'], analog)
    intermediates, metrics = [], []
    for channel in channels:
        if channel['owner'] != owner or channel['unit'] != denominator['unit']:
            raise ReproductionError('CROSS_SOURCE_OR_UNIT')
        values, times = np.asarray(channel['values']), np.asarray(channel['times'])
        fs = channel['fs']
        if values.shape != times.shape or len(values) < 2 or not np.isfinite(times).all() or np.any(np.abs(np.diff(times) * fs - 1) > 1e-10):
            raise ReproductionError('UNVERIFIED_CHANNEL_CLOCK')
        f = config['filter']
        sos = butter_sos(fs, f['order'], f['cutoff'], f['btype'])
        filtered = zero_phase(values, sos, f['padtype'], f['padlen'])
        rectified = rectify(filtered[:, None])[:, 0]
        local = timestamp_window(times, rectified, *window['emg_interval_s'])
        lo, hi = local['emg_slice']
        dindex = denominator['channels'].index(channel['name'])
        percent = diagnostic_percent(rectified[:, None], [denominator['values'][dindex]],
                                     [channel['name']], [channel['name']])
        selected = percent['values'][lo:hi, 0]
        description = describe(selected[:, None])
        blocks = block_means(selected[:, None], fs, config['block_seconds'], config['tail'])
        block_times = (blocks['starts'] + lo) / fs + times[0]
        slope = linear_slope(block_times, blocks['values'][:, 0])
        p = config['peak']
        peaks = local_peaks(selected, [0, len(selected)], p['polarity'], p['height'])
        if not len(peaks):
            raise ReproductionError('NO_SYNTHETIC_PEAK')
        peak_times = times[lo + peaks]
        pw = peak_windows(percent['values'][:, 0], times, peak_times, p['before'], p['after'], fs, p['grid_tolerance'])
        spectrum = spectral_median(filtered[lo:hi], fs, **config['spectrum'])
        mvc_probe = across_trials([trial_maximum(rectified[:, None])])
        lineage = dict(source_id=channel['source_id'], owner=owner, channel=channel['name'],
                       denominator_source=denominator['source_id'], denominator_index=dindex,
                       denominator_value=denominator['values'][dindex], source_unit=channel['unit'],
                       unit='%', raw_indices=[lo, hi], raw_peak_indices=lo + peaks,
                       peak_window_raw_indices=pw['indices'], time_window=window['emg_interval_s'], fs=fs)
        metrics.append(dict(channel=channel['name'], summary=description, slope_per_second=slope,
                            spectral_median_hz=spectrum, peak_summary=pw, lineage=lineage))
        intermediates.append(dict(raw=channel, filter_sos=sos, filtered=filtered,
             rectified=rectified, local_window=local, normalized=percent, blocks=blocks,
             block_times=block_times, mvc_probe_not_denominator=mvc_probe, lineage=lineage))
    # Independent spatial branch, all landmarks invented; no historical driver imports.
    basis = cluster_basis([1, 2, 3], [2, 2, 3], [1, 3, 3])
    local_marker = transform_point([2, 4, 6], [1, 2, 3], basis, 'global_to_local')
    virtual = virtual_marker(local_marker, [[1, 2, 3]], [[2, 2, 3]], [[1, 3, 3]])
    k = config['kinematics']
    arm = arm_frame([0, 2, 0], [1, 0, 0], [-1, 0, 0], k['arm_rule'])
    forearm = forearm_frame([1, 2, 0], [-1, 2, 0], [0, 0, 0], [1, 0, 0], k['side'])
    hand = hand_frame([-1, 0, 0], [1, 0, 0], [0, -1, 0])
    relative = relative_rotation(arm[None], forearm[None], arm, forearm)
    angles = euler_angles(relative, k['sequence'], k['convention'])
    fingers = angle_between([[1, 0, 0]], [[0, 1, 0]])
    points = np.array([[2, 0], [-2, 0], [0, 1], [0, -1]], dtype=float)
    ellipse = ellipse_metrics(points, **config['ellipse'])
    spatial = dict(basis=basis, local_marker=local_marker, virtual_marker=virtual,
                   arm=arm, forearm=forearm, hand=hand, relative=relative, angles=angles,
                   fingers=fingers, points=points, ellipse=ellipse, unit='invented_length',
                   area_unit='invented_length^2')
    return jsonable(dict(kind='SYNTHETIC_ONLY', formal_usable=False, config=config, window=window,
                         intermediates=intermediates, metrics=metrics, spatial=spatial))
