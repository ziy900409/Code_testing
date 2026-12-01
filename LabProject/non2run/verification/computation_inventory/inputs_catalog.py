"""Tiny invented inputs; expected answers belong to checks, not these cases."""
import numpy as np
from scipy.spatial.transform import Rotation


def build(name):
    if name == 'filtering':
        from filtering import butter_sos, zero_phase
        return [dict(name='short_constant_explicit_padding', call=lambda: zero_phase(
            np.ones(12), butter_sos(100, 2, 10, 'lowpass'), 'odd', 9))]
    if name == 'mvc_preprocess':
        from mvc_preprocess import rectify, moving_stats, trial_maximum, across_trials
        return [dict(name='signed_tiny_signal', call=lambda: (
            moving_stats(rectify([[-3], [4], [0], [-12]]), 10, .2, .5),
            across_trials([trial_maximum(rectify([[-3], [4]])), trial_maximum([[0], [12]])])))]
    if name == 'calibration':
        from calibration import cluster_basis, transform_point, virtual_marker, zup_to_yup
        return [dict(name='translated_cluster', call=lambda: (
            transform_point([2, 4, 6], [1, 2, 3], cluster_basis([1, 2, 3], [2, 2, 3], [1, 3, 3]), 'global_to_local'),
            virtual_marker([1, 3, -2], [[1, 2, 3], [2, 2, 3]], [[2, 2, 3], [3, 2, 3]], [[1, 3, 3], [2, 3, 3]]),
            zup_to_yup([[2, 4, 6]])))]
    if name == 'segment_frames':
        from segment_frames import arm_frame, forearm_frame, hand_frame
        return [dict(name='synthetic_landmarks', call=lambda: (
            arm_frame([0, 2, 0], [1, 0, 0], [-1, 0, 0], 'cross_product_proposal'),
            forearm_frame([1, 2, 0], [-1, 2, 0], [0, 0, 0], [1, 0, 0], 'right'),
            forearm_frame([1, 2, 0], [-1, 2, 0], [0, 0, 0], [1, 0, 0], 'left'),
            hand_frame([-1, 0, 0], [1, 0, 0], [0, -1, 0])))]
    if name == 'joint_rotation':
        from joint_rotation import relative_rotation
        p, d = Rotation.from_euler('xy', [[30, 0], [0, 40]], degrees=True).as_matrix()
        return [dict(name='static_noncommuting', call=lambda: relative_rotation(p[None], d[None], p, d)),
                dict(name='no_offsets', call=lambda: relative_rotation(p[None], d[None], None, None))]
    if name == 'kinematic_angles':
        from kinematic_angles import angle_between, euler_angles
        matrix = Rotation.from_euler('ZXY', [20, 30, -10], degrees=True).as_matrix()[None]
        return [dict(name='vectors_and_mixed_rotation', call=lambda: (
            angle_between([[1, 0, 0], [1, 0, 0]], [[0, 2, 0], [-1, 0, 0]]),
            euler_angles(matrix, 'zxy', 'intrinsic')))]
    if name == 'normalization':
        from normalization import diagnostic_percent
        return [dict(name='invented_reversed_denominators', call=lambda: diagnostic_percent(
            [[-2, 5], [8, -20]], [10, 4], ['a', 'b'], ['b', 'a']))]
    if name == 'peak_detection':
        from peak_detection import local_peaks
        data = [0, 3, 0, 3, 3, 0, -4, 0]
        return [dict(name='ties_plateau_signed_peaks', call=lambda: (
            local_peaks(data, (0, 8), 'positive', 3), local_peaks(data, (0, 8), 'negative', 4)))]
    if name == 'peak_windows':
        from peak_windows import peak_windows
        return [dict(name='two_identical_peak_times', call=lambda: peak_windows(
            np.arange(10), np.arange(10) / 10, [.5, .5], .2, .2, 10, 1e-10))]
    if name == 'spectral_metrics':
        from spectral_metrics import spectral_median, linear_slope
        data = np.sin(2 * np.pi * 3 * np.arange(30) / 30)
        return [dict(name='non_power_of_two_and_slope', call=lambda: (
            spectral_median(data, 30, 'amplitude', 'fft'),
            spectral_median(data, 30, 'amplitude', 'candidate'), linear_slope([0, .5, 1.5], [1, 2, 4])))]
    if name == 'window_summary':
        from window_summary import describe, block_means, event_summary, group_means
        return [dict(name='invented_blocks_and_groups', call=lambda: (
            describe([[1, 4], [3, 8]]), block_means(np.arange(7)[:, None], 4, .5, 'discard'),
            event_summary([[2], [6]], [[5], [9]]), group_means([[2], [4], [10]], ['g', 'g', 'h'])))]
    if name == 'ellipse_metrics':
        from ellipse_metrics import ellipse_metrics
        return [dict(name='invented_axis_ellipse', call=lambda: ellipse_metrics(
            [[2, 0], [-2, 0], [0, 1], [0, -1]], 5.99, 2.45, 'axes'))]
    raise ValueError('Unknown verification unit.')
