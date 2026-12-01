"""Executed alternatives on invented signals/geometry only; never choose a method."""
import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation


def impact(name):
    assumptions = 'All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.'
    if name == 'filtering':
        from filtering import butter_sos, zero_phase
        t = np.arange(4000) / 400
        x = np.sin(2 * np.pi * 20 * t)
        sos = butter_sos(400, 2, 20, 'lowpass')
        two = zero_phase(x, sos, 'odd', 9)
        one = signal.sosfilt(sos, x)
        edge = zero_phase(x, sos, 'even', 9)
        result = dict(one_way_rms=float(np.sqrt(np.mean(one[1000:-1000] ** 2))),
            two_way_rms=float(np.sqrt(np.mean(two[1000:-1000] ** 2))),
            padding_max_difference=float(np.max(abs(two - edge))),
            uncorrected_vs_candidate_cutoff_gain=[float(abs(signal.sosfreqz(butter_sos(400, 2, fc, 'lowpass'), worN=[20], fs=400)[1][0]) ** 2) for fc in [20, 20 / .802]])
    elif name == 'mvc_preprocess':
        from mvc_preprocess import rectify, moving_stats, trial_maximum
        from filtering import butter_sos, zero_phase
        x = np.array([[0.], [0], [8], [0]])
        w = moving_stats(rectify(x), 4, .5, 0)
        carrier = np.sin(2 * np.pi * 50 * np.arange(2000) / 400)
        sos = butter_sos(400, 2, 10 / .802, 'lowpass')
        before = zero_phase(abs(carrier), sos, 'odd', 9)
        after = abs(zero_phase(carrier, sos, 'odd', 9))
        result = dict(point_max=trial_maximum(x).tolist(), window_mean_max=float(w['mean'].max()),
            window_rms_max=float(w['rms'].max()), rectification_order_mean_difference=float(np.mean(abs(before[500:-500] - after[500:-500]))),
            overlap_rows=[len(moving_stats(np.ones((100, 1)), 100, .2, v)['mean']) for v in [0, .5, .95]])
    elif name == 'calibration':
        from calibration import cluster_basis, transform_point
        o = np.array([3., 4, 5])
        b = cluster_basis(o, o + [1, 0, 0], o + [0, 1, 0])
        good = transform_point([4, 6, 8], o, b, 'global_to_local')
        result = dict(local=good.tolist(), omitted_origin=(b @ [4, 6, 8]).tolist(),
                      reference_local_change_global_norm=float(np.linalg.norm(b.T @ np.array([0, 1., 0]))))
    elif name == 'segment_frames':
        from segment_frames import arm_frame
        y = np.array([0., 1, 0]); seed = np.array([2., 0, 0])
        i = np.cross(y, seed); k = np.cross(i, y)
        old = np.stack([np.cross(y, i) / np.linalg.norm(np.cross(y, i)), y, k / np.linalg.norm(k)])
        proposal = arm_frame([0, 2, 0], [1, 0, 0], [-1, 0, 0], 'cross_product_proposal')
        result = dict(historical_determinant=float(np.linalg.det(old)), historical_orthogonality_error=float(np.linalg.norm(old @ old.T - np.eye(3))),
                      proposal_determinant=float(np.linalg.det(proposal)), proposal_method_approved=False)
    elif name == 'joint_rotation':
        from joint_rotation import relative_rotation
        p, d = Rotation.from_euler('xy', [[30, 0], [0, 40]], degrees=True).as_matrix()
        a = relative_rotation(p[None], d[None], p, d)[0]
        b = relative_rotation(p[None], d[None], None, None)[0]
        result = dict(offset_vs_none_matrix_norm=float(np.linalg.norm(a - b)), static_corrected=a.tolist())
    elif name == 'kinematic_angles':
        from kinematic_angles import angle_between, euler_angles
        x0, x1, x2, x3 = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 2, 0]])
        four = angle_between((x1 - x0)[None], (x3 - x2)[None])
        ignored = angle_between((x0 - x1)[None], (x2 - x1)[None])
        m = Rotation.from_euler('ZXY', [20, 30, -10], degrees=True).as_matrix()[None]
        result = dict(four_point_degrees=four.tolist(), historical_fourth_ignored=ignored.tolist(),
                      intrinsic=euler_angles(m, 'zxy', 'intrinsic').tolist(), extrinsic=euler_angles(m, 'zxy', 'extrinsic').tolist())
    elif name == 'normalization':
        from normalization import diagnostic_percent
        out = diagnostic_percent([[-2, 5]], [10, 4], ['a', 'b'], ['b', 'a'])
        result = dict(exact=out['values'].tolist(), positional=(abs(np.array([[-2., 5]])) / [10, 4] * 100).tolist(), formal_usable=out['formal_usable'])
    elif name == 'peak_detection':
        from peak_detection import local_peaks
        x = [0, 4, 0, 2, 2, 0, 4, 0, -3, 0]
        result = dict(height_one=local_peaks(x, (0, len(x)), 'positive', 1).tolist(),
                      height_three=local_peaks(x, (0, len(x)), 'positive', 3).tolist(),
                      negative=local_peaks(x, (0, len(x)), 'negative', 1).tolist(), historical_adaptive_equivalence_claimed=False)
    elif name == 'peak_windows':
        from peak_windows import peak_windows
        t = 2 + np.arange(100) / 20
        x = np.arange(100.)
        a = peak_windows(x, t, [4], .2, .2, 20, 1e-10)
        b = peak_windows(x, t, [4], .5, .5, 20, 1e-10)
        result = dict(short_indices=a['indices'].tolist(), long_indices=b['indices'].tolist(),
            short_max=a['max'].tolist(), long_max=b['max'].tolist(),
            legacy_fixed_ten_center=20 * 10, timestamp_center=int(np.searchsorted(t, 4)))
    elif name == 'spectral_metrics':
        from spectral_metrics import spectral_median, linear_slope
        t = np.arange(64) / 64
        x = sum(a * np.sin(2 * np.pi * f * t) for a, f in [(3, 2), (2, 5), (2, 9)])
        result = dict(amplitude_hz=spectral_median(x, 64, 'amplitude', 'fft'), power_hz=spectral_median(x, 64, 'power', 'fft'),
                      candidate_grid_hz=spectral_median(x, 64, 'amplitude', 'candidate'),
                      slope_per_row=linear_slope([0, 1, 2], [10, 12, 14]), slope_per_second=linear_slope([0, 2, 4], [10, 12, 14]))
    elif name == 'window_summary':
        from window_summary import event_summary, group_means, block_means
        grouped = group_means([[0], [0], [9]], ['g', 'g', 'h'])
        events = event_summary([[-6], [-3]], [[-4], [-2]])
        result = dict(equal_trial_mean=float(np.mean([0, 0, 9])), equal_group_mean=float(np.mean(grouped['values'])),
                      signed_negative_max=events['max'].tolist(), negative_amplitude_max=4,
                      explicit_tail_discarded=block_means(np.arange(7)[:, None], 4, .5, 'discard')['discarded'])
    elif name == 'ellipse_metrics':
        from ellipse_metrics import ellipse_metrics
        p = np.array([[2., 0], [-2, 0], [0, 1], [0, -1]])
        a = ellipse_metrics(p, 5.99, 2.45, 'candidate')
        b = ellipse_metrics(p + [8, 4], 5.99, 2.45, 'candidate')
        axes = ellipse_metrics(p + [8, 4], 5.99, 2.45, 'axes')
        result = dict(candidate_ratio=a['ratio'], translated_candidate_ratio=b['ratio'], axes_ratio=axes['ratio'],
                      coefficient_area_ratio=(2.45 ** 2) / 5.99)
    else:
        raise ValueError('Unknown unit.')
    return dict(assumptions=assumptions, alternatives=result, method_approval='NONE', real_imvc_computed=False)
