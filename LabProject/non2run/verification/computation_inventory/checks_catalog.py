"""Independent known answers. No real data, historical drivers or result tables."""
import json
import os
from pathlib import Path
import sys
import unittest
import numpy as np
from numpy.testing import assert_allclose as close, assert_array_equal as equal
from scipy import signal
from scipy.spatial.transform import Rotation

UNIT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get('ASYMMETRY_CHECK_TOOLS', str(UNIT / 'tools')))


class Measured(unittest.TestCase):
    def measure(self, **values):
        self.measurement = values


class Filtering(Measured):
    def test_gain(self):
        from filtering import butter_sos, zero_phase
        fs, fc = 400, 20
        t = np.arange(8000) / fs
        measurements = {}
        for f in [2, 20, 80]:
            data = np.sin(2 * np.pi * f * t)
            out = zero_phase(data, butter_sos(fs, 2, fc, 'lowpass'), 'odd', 9)
            sl = slice(1000, -1000)
            gain = 2 * np.dot(out[sl], data[sl]) / len(data[sl])
            expected = 1 / (1 + (np.tan(np.pi * f / fs) / np.tan(np.pi * fc / fs)) ** 4)
            measurements[str(f)] = float(gain)
            self.measure(gains=measurements)
            self.assertLess(abs(gain - expected), .002)

    def test_oracle_and_phase(self):
        from filtering import butter_sos, zero_phase
        data = np.zeros(501)
        data[250] = 1
        sos = butter_sos(400, 2, 20, 'lowpass')
        out = zero_phase(data, sos, 'odd', 9)
        b, a = signal.butter(2, 20, fs=400)
        expected = signal.filtfilt(b, a, data, padtype='odd', padlen=9)
        self.measure(peak_index=int(np.argmax(out)), ba_max_error=float(np.max(abs(out - expected))))
        close(out, expected, atol=1e-8, rtol=0)
        self.assertEqual(int(np.argmax(out)), 250)
        close(out[200:251], out[250:301][::-1], atol=1e-12, rtol=0)

    def test_per_channel_nyquist_and_boundaries(self):
        from filtering import butter_sos, zero_phase
        for fs in [1200, 2048]:
            sos = butter_sos(fs, 2, [20 / .802, 450 / .802], 'bandpass')
            self.assertEqual(sos.shape, (2, 6))
        for fs in [400, 1000]:
            with self.assertRaises(ValueError):
                butter_sos(fs, 2, [20 / .802, 450 / .802], 'bandpass')
        sos = butter_sos(400, 2, [59, 61], 'bandstop')
        for data in [np.ones(9), [0, np.nan] * 10, [0, np.inf] * 10, np.empty(0)]:
            with self.assertRaises(ValueError):
                zero_phase(data, sos, 'odd', 9)
        for cutoff in [0, 200, [61, 59]]:
            with self.assertRaises(ValueError):
                butter_sos(400, 2, cutoff, 'bandstop' if isinstance(cutoff, list) else 'lowpass')
        for padding in [('unknown', 1), (None, 1), ('odd', -1)]:
            with self.assertRaises(ValueError):
                zero_phase(np.ones(20), sos, *padding)
        self.measure(accepted_rates=[1200, 2048], rejected_rates=[400, 1000])

    def test_notch_and_padding(self):
        from filtering import butter_sos, zero_phase
        t = np.arange(8000) / 400
        data = np.sin(2 * np.pi * 60 * t)
        out = zero_phase(data, butter_sos(400, 2, [59, 61], 'bandstop'), 'odd', 15)
        gain = float(np.sqrt(np.mean(out[2000:-2000] ** 2) / .5))
        self.measure(notch_gain=gain)
        self.assertLess(gain, .002)
        for pad in ['even', 'constant', None]:
            y = zero_phase(np.ones(20), butter_sos(400, 2, 20, 'lowpass'), pad, 0 if pad is None else 9)
            close(y, 1, atol=1e-10)


class MvcPreprocess(Measured):
    def test_small_arrays(self):
        from mvc_preprocess import rectify, moving_stats, trial_maximum, across_trials
        x = np.array([[-3.], [4], [0], [-12]])
        original = x.copy()
        y = rectify(x)
        s = moving_stats(y, 10, .2, .5)
        self.measure(mean=s['mean'].tolist(), rms=s['rms'].tolist(), width=s['width'], step=s['step'])
        equal(y[:, 0], [3, 4, 0, 12])
        equal(x, original)
        close(s['mean'][:, 0], [3.5, 2, 6])
        close(s['rms'][:, 0], np.sqrt([12.5, 8, 72]))
        equal(s['starts'], [0, 1, 2])
        equal(trial_maximum(y), [12])
        equal(across_trials([[12, 4], [8, 9]]), [12, 9])

    def test_pulse_plateau_sine_and_order(self):
        from mvc_preprocess import rectify, moving_stats, trial_maximum
        pulse = np.array([[0.], [0], [8], [0]])
        p = moving_stats(rectify(pulse), 4, .5, 0)
        platform = moving_stats(np.ones((8, 1)) * 3, 4, .5, .5)
        sine = np.sin(2 * np.pi * np.arange(100) / 100)[:, None]
        s = moving_stats(rectify(sine), 100, 1, 0)
        a = moving_stats(rectify([[-1], [1]]), 2, 1, 0)['mean'][0, 0]
        b = abs(moving_stats([[-1], [1]], 2, 1, 0)['mean'][0, 0])
        self.measure(single_point=float(trial_maximum(pulse)[0]), pulse_window_max=float(p['mean'].max()),
                     sine_rms=float(s['rms'][0, 0]), rectify_before=float(a), rectify_after=float(b))
        equal(p['mean'][:, 0], [0, 4])
        close(p['rms'][:, 0], [0, np.sqrt(32)])
        close(platform['mean'], 3)
        close(platform['rms'], 3)
        close(s['rms'], 1 / np.sqrt(2))
        self.assertEqual(a, 1)
        self.assertEqual(b, 0)

    def test_tail_and_invalid(self):
        from mvc_preprocess import moving_stats, trial_maximum, across_trials, rectify
        s = moving_stats(np.arange(7)[:, None], 10, .4, .5)
        equal(s['starts'], [0, 2])
        self.assertEqual(s['discarded'], 1)
        for fs, sec, overlap in [(10, .01, 0), (10, .2, .99), (10, .2, 1), (10, .2, -.1), (0, 1, 0), (10, 1, 0)]:
            with self.assertRaises(ValueError):
                moving_stats(np.ones((5, 1)), fs, sec, overlap)
        for f in [trial_maximum, across_trials, rectify]:
            for x in [np.ones(4), np.empty((0, 1)), [[np.nan]], [[np.inf]]]:
                with self.assertRaises(ValueError):
                    f(x)
        self.measure(discarded=s['discarded'])


class Calibration(Measured):
    def test_known_transform(self):
        from calibration import cluster_basis, transform_point, zup_to_yup
        origin = np.array([1., 2, 3])
        basis = cluster_basis(origin, origin + [1, 0, 0], origin + [0, 1, 0])
        expected = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        local = transform_point([2, 4, 6], origin, basis, 'global_to_local')
        self.measure(basis=basis.tolist(), local=local.tolist())
        equal(basis, expected)
        close(local, [1, 3, -2], atol=1e-10, rtol=0)
        close(transform_point(local, origin, basis, 'local_to_global'), [2, 4, 6])
        close(zup_to_yup([[2, 4, 6]]), [[2, 6, -4]], atol=1e-10, rtol=0)

    def test_rigid_equivariance_and_virtual_rows(self):
        from calibration import cluster_basis, transform_point, virtual_marker
        q = Rotation.from_euler('xyz', [30, 20, 10], degrees=True).as_matrix()
        a = np.array([3., 4, 5])
        o, f, p = np.zeros(3), np.array([1., 0, 0]), np.array([0., 1, 0])
        b = cluster_basis(o, f, p)
        point = np.array([2., 3, 4])
        local = transform_point(point, o, b, 'global_to_local')
        changed = cluster_basis(q @ o + a, q @ f + a, q @ p + a)
        close(changed, b @ q.T, atol=1e-10)
        close(transform_point(q @ point + a, q @ o + a, changed, 'global_to_local'), local)
        result = virtual_marker(local, [o, q @ o + a], [f, q @ f + a], [p, q @ p + a])
        close(result, [point, q @ point + a])
        self.measure(max_reconstruction_error=float(np.max(abs(result[1] - (q @ point + a)))))

    def test_degenerate_and_missing(self):
        from calibration import cluster_basis, transform_point, virtual_marker
        for plane in [[2, 0, 0], [0, 0, 0], [np.nan, 1, 0]]:
            with self.assertRaises(ValueError):
                cluster_basis([0, 0, 0], [1, 0, 0], plane)
        for basis in [np.zeros((3, 3)), np.diag([1, 1, -1])]:
            with self.assertRaises(ValueError):
                transform_point([1, 2, 3], [0, 0, 0], basis, 'local_to_global')
        with self.assertRaises(ValueError):
            virtual_marker([1, 2, 3], [[0, 0, 0]], [[1, 0, 0]] * 2, [[0, 1, 0]])
        self.measure(rejected_degenerate_cases=6)


class SegmentFrames(Measured):
    def test_known_axes_and_sides(self):
        from segment_frames import arm_frame, forearm_frame, hand_frame
        arm = arm_frame([0, 2, 0], [1, 0, 0], [-1, 0, 0], 'cross_product_proposal')
        expected = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
        equal(arm, expected)
        right = forearm_frame([1, 2, 0], [-1, 2, 0], [0, 0, 0], [1, 0, 0], 'right')
        left = forearm_frame([1, 2, 0], [-1, 2, 0], [0, 0, 0], [1, 0, 0], 'left')
        equal(right, expected)
        equal(left, [[0, 0, -1], [0, -1, 0], [-1, 0, 0]])
        hand = hand_frame([-1, 0, 0], [1, 0, 0], [0, -1, 0])
        equal(hand, expected)
        self.measure(arm=arm.tolist(), determinants=[float(np.linalg.det(v)) for v in [arm, right, left, hand]])

    def test_common_transform(self):
        from segment_frames import arm_frame, forearm_frame, hand_frame
        q = Rotation.from_euler('z', 40, degrees=True).as_matrix()
        t = np.array([8., 2, 3])
        calls = [(arm_frame, [[0, 2, 0], [1, 0, 0], [-1, 0, 0]], ['cross_product_proposal']),
                 (forearm_frame, [[1, 2, 0], [-1, 2, 0], [0, 0, 0], [1, 0, 0]], ['right']),
                 (hand_frame, [[-1, 0, 0], [1, 0, 0], [0, -1, 0]], [])]
        errors = []
        for f, points, extra in calls:
            original = f(*points, *extra)
            out = f(*[q @ p + t for p in points], *extra)
            errors.append(float(np.max(abs(out - original @ q.T))))
            close(out, original @ q.T, atol=1e-10)
            close(out @ out.T, np.eye(3), atol=1e-10)
        self.measure(equivariance_errors=errors)

    def test_no_assumed_arm_or_bad_landmark(self):
        from segment_frames import arm_frame, forearm_frame, hand_frame
        with self.assertRaises(ValueError):
            arm_frame([0, 1, 0], [1, 0, 0], [-1, 0, 0], 'historical')
        with self.assertRaises(ValueError):
            hand_frame([0, 0, 0], [1, 0, 0], [2, 0, 0])
        with self.assertRaises(ValueError):
            forearm_frame([0, 1, 0], [0, 2, 0], [0, 0, 0], [np.nan, 0, 0], 'right')
        self.measure(rejections=3)


class JointRotation(Measured):
    def test_offsets_noncommuting(self):
        from joint_rotation import relative_rotation
        p = Rotation.from_euler('x', 30, degrees=True).as_matrix()
        d = Rotation.from_euler('y', 40, degrees=True).as_matrix()
        result = relative_rotation(p[None], d[None], p, d)
        close(result[0], np.eye(3), atol=1e-10)
        no = relative_rotation(p[None], d[None], None, None)
        close(no[0], p @ d.T)
        distal = relative_rotation(p[None], d[None], None, d)
        close(distal[0], d.T @ p @ d.T)
        self.measure(neutral_error=float(np.max(abs(result[0] - np.eye(3)))), raw=no[0].tolist())

    def test_global_rotation_and_rejections(self):
        from joint_rotation import relative_rotation
        p, d, q = Rotation.from_euler('xyz', [[10, 20, 30], [40, 50, 20], [3, 4, 5]], degrees=True).as_matrix()
        a = relative_rotation(p[None], d[None], None, None)
        b = relative_rotation((p @ q.T)[None], (d @ q.T)[None], None, None)
        close(a, b, atol=1e-10)
        with self.assertRaises(ValueError):
            relative_rotation(p[None], d[None], p, None)
        with self.assertRaises(ValueError):
            relative_rotation(np.zeros((1, 3, 3)), d[None], None, None)
        self.measure(global_invariance_error=float(np.max(abs(a - b))))


class KinematicAngles(Measured):
    def test_vectors_and_four_points(self):
        from kinematic_angles import angle_between
        a = [[1., 0, 0]] * 3
        out = angle_between(a, [[1, 0, 0], [0, 2, 0], [-1, 0, 0]])
        equal(out, [0, 90, 180])
        x0, x1, x2, x3 = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 2, 0]])
        four = angle_between((x1 - x0)[None], (x3 - x2)[None])
        self.assertEqual(four[0], 90)
        q = Rotation.from_euler('xyz', [10, 20, 30], degrees=True).as_matrix()
        close(angle_between(np.array(a) @ q.T * 3, np.array([[1, 0, 0], [0, 2, 0], [-1, 0, 0]]) @ q.T), out, atol=1e-6)
        with self.assertRaises(ValueError):
            angle_between([[0, 0, 0]], [[1, 0, 0]])
        self.measure(angles=out.tolist(), four_point=float(four[0]))

    def test_euler_reconstruct_and_singularity(self):
        from kinematic_angles import euler_angles
        errors = {}
        for sequence in ['xyz', 'zxy', 'zyx']:
            for convention in ['intrinsic', 'extrinsic']:
                seq = sequence.upper() if convention == 'intrinsic' else sequence
                matrix = Rotation.from_euler(seq, [20, 30, -10], degrees=True).as_matrix()
                out = euler_angles(matrix[None], sequence, convention)
                close(out[0], [20, 30, -10], atol=1e-9)
                recovered = Rotation.from_euler(seq, out[0], degrees=True).as_matrix()
                errors[seq] = float(np.max(abs(recovered - matrix)))
                close(recovered, matrix, atol=1e-9)
        with self.assertRaises(ValueError):
            euler_angles(Rotation.from_euler('XYZ', [0, 90, 0], degrees=True).as_matrix()[None], 'xyz', 'intrinsic')
        self.measure(reconstruction_errors=errors)


class Normalization(Measured):
    def test_exact_names_and_abs(self):
        from normalization import diagnostic_percent
        out = diagnostic_percent([[-2, 5], [8, -20]], [10, 4], ['a', 'b'], ['b', 'a'])
        equal(out['values'], [[50, 50], [200, 200]])
        self.assertFalse(out['formal_usable'])
        self.assertTrue(out['diagnostic_only'])
        self.measure(percent=out['values'].tolist(), formal_usable=out['formal_usable'])

    def test_invalid_reference(self):
        from normalization import diagnostic_percent
        for d, c, dc in [([0, 1], ['a', 'b'], ['a', 'b']), ([1, 2], ['a', 'a'], ['a', 'b']),
                          ([1, 2], ['a', 'b'], ['a', 'c']), ([np.nan, 1], ['a', 'b'], ['a', 'b'])]:
            with self.assertRaises(ValueError):
                diagnostic_percent([[1, 2]], d, c, dc)
        self.measure(rejections=4)


class PeakDetection(Measured):
    def test_ties_plateau_polarity(self):
        from peak_detection import local_peaks
        data = [0, 3, 0, 3, 3, 0, -4, 0]
        p = local_peaks(data, (0, 8), 'positive', 3)
        n = local_peaks(data, (0, 8), 'negative', 4)
        equal(p, [1, 3])
        equal(n, [6])
        self.measure(positive=p.tolist(), negative=n.tolist())

    def test_search_boundary_and_no_peak(self):
        from peak_detection import local_peaks
        p = local_peaks([8, 0, 5, 0, 7, 0, 9], (3, 7), 'positive', 0)
        equal(p, [4])
        equal(local_peaks([3, 2, 1], (0, 3), 'positive', 0), [])
        equal(local_peaks([0, -2, 0], (0, 3), 'positive', 0), [])
        for search in [(-1, 3), (0, 4), (2, 1)]:
            with self.assertRaises(ValueError):
                local_peaks([0, 1, 0], search, 'positive', 0)
        with self.assertRaises(ValueError):
            local_peaks([0, np.nan, 0], (0, 3), 'positive', 0)
        self.measure(search_peak=p.tolist(), monotonic_count=0)


class PeakWindows(Measured):
    def test_known_half_open_and_multiple_fs(self):
        from peak_windows import peak_windows
        times = np.arange(10) / 10
        out = peak_windows(np.arange(10), times, [.5, .5], .2, .2, 10, 1e-10)
        equal(out['indices'], [[3, 7], [3, 7]])
        close(out['mean'], [4.5, 4.5])
        equal(out['max'], [6, 6])
        summaries = []
        for fs in [10, 13, 25]:
            ts = 2 + np.arange(3 * fs) / fs
            data = np.arange(len(ts)) * 2
            result = peak_windows(data, ts, [3.03], .17, .24, fs, 1e-10)
            mask = (ts >= 3.03 - .17) & (ts < 3.03 + .24)
            chosen = np.flatnonzero(mask)
            equal(result['indices'][0], [chosen[0], chosen[-1] + 1])
            close(result['mean'][0], sum(data[mask]) / sum(mask))
            summaries.append(result['indices'][0].tolist())
        self.measure(indices=out['indices'].tolist(), different_fs_indices=summaries)

    def test_edge_support_and_clock_rejection(self):
        from peak_windows import peak_windows
        times = np.arange(8) / 8
        data = np.arange(8)
        out = peak_windows(data, times, [.5], .5, .5, 8, 1e-10)
        equal(out['indices'], [[0, 8]])
        for peak in [0, 1]:
            with self.assertRaises(ValueError):
                peak_windows(data, times, [peak], .2, .2, 8, 1e-10)
        for ts in [times[[0, 1, 2, 4, 5, 6, 7, 7]], times + [0, 0, 0, .02, 0, 0, 0, 0]]:
            with self.assertRaises(ValueError):
                peak_windows(data, ts, [.5], .1, .1, 8, 1e-10)
        with self.assertRaises(ValueError):
            peak_windows(data.astype(float) + np.nan, times, [.5], .1, .1, 8, 1e-10)
        with self.assertRaises(ValueError):
            peak_windows(data, times, [], .1, .1, 8, 1e-10)
        self.measure(exact_support_indices=out['indices'].tolist())


class SpectralMetrics(Measured):
    def test_distinguish_mass_and_grid(self):
        from spectral_metrics import spectral_median
        t = np.arange(64) / 64
        x = 3 * np.sin(2 * np.pi * 2 * t) + 2 * np.sin(2 * np.pi * 5 * t) + 2 * np.sin(2 * np.pi * 9 * t)
        amp = spectral_median(x, 64, 'amplitude', 'fft')
        power = spectral_median(x, 64, 'power', 'fft')
        self.assertEqual(amp, 5)
        self.assertEqual(power, 2)
        t2 = np.arange(30) / 30
        pure = np.sin(2 * np.pi * 3 * t2)
        correct = spectral_median(pure, 30, 'amplitude', 'fft')
        old = spectral_median(pure, 30, 'amplitude', 'candidate')
        close(correct, 3)
        close(old, 45 / 7)
        self.measure(amplitude=amp, power=power, fft_grid=correct, candidate_grid=old)

    def test_known_bins_slope_and_invalid(self):
        from spectral_metrics import spectral_median, linear_slope
        self.assertEqual(spectral_median(np.ones(8), 8, 'power', 'fft'), 0)
        self.assertEqual(spectral_median(np.array([1, -1] * 4), 8, 'power', 'fft'), 4)
        x = np.array([0., .5, 1.5, 3])
        slope = linear_slope(x, 2 * x + 1)
        close(slope, 2)
        close(linear_slope(x * 2, 2 * x + 1), 1)
        for d in [np.zeros(8), [1, 2, np.nan, 4], [1, 2]]:
            with self.assertRaises(ValueError):
                spectral_median(d, 8, 'power', 'fft')
        with self.assertRaises(ValueError):
            linear_slope([1, 1], [2, 4])
        self.measure(slope=slope, nyquist_bin=4, dc_bin=0)


class WindowSummary(Measured):
    def test_axis_population_std_and_groups(self):
        from window_summary import describe, group_means
        s = describe([[1, 4], [3, 8]])
        equal(s['mean'], [2, 6])
        equal(s['min'], [1, 4])
        equal(s['max'], [3, 8])
        equal(s['std'], [1, 2])
        g = group_means([[2], [4], [10]], ['g', 'g', 'h'])
        self.assertEqual(g['keys'], ['g', 'h'])
        equal(g['values'], [[3], [10]])
        equal(g['counts'], [2, 1])
        self.measure(mean=s['mean'].tolist(), std=s['std'].tolist(), groups=g['values'].tolist())

    def test_blocks_events_and_negatives(self):
        from window_summary import block_means, event_summary
        b = block_means(np.arange(7)[:, None], 4, .5, 'discard')
        close(b['values'][:, 0], [.5, 2.5, 4.5])
        equal(b['starts'], [0, 2, 4])
        self.assertEqual(b['discarded'], 1)
        with self.assertRaises(ValueError):
            block_means(np.arange(7)[:, None], 4, .5, 'reject')
        e = event_summary([[2], [6]], [[5], [9]])
        equal(e['mean'], [4])
        equal(e['max'], [9])
        n = event_summary([[-6], [-3]], [[-4], [-2]])
        equal(n['max'], [-2])
        self.measure(blocks=b['values'].tolist(), event_mean=e['mean'].tolist(), event_max=e['max'].tolist(), signed_negative_max=n['max'].tolist())

    def test_missing_and_no_implicit_group(self):
        from window_summary import describe, block_means, event_summary, group_means
        for x in [np.empty((0, 1)), [[np.nan]], [[np.inf]]]:
            with self.assertRaises(ValueError):
                describe(x)
        with self.assertRaises(ValueError):
            event_summary([[3]], [[2]])
        with self.assertRaises(ValueError):
            group_means([[1], [2]], ['g'])
        with self.assertRaises(ValueError):
            block_means([[1]], 10, .01, 'discard')
        self.measure(rejections=6)


class EllipseMetrics(Measured):
    def test_known_covariance_area_ratio(self):
        from ellipse_metrics import ellipse_metrics
        points = np.array([[np.sqrt(6), 0], [-np.sqrt(6), 0], [0, np.sqrt(1.5)], [0, -np.sqrt(1.5)]])
        s = ellipse_metrics(points, 5.99, 2.45, 'axes')
        close(s['eigenvalues'], [1, 4])
        close(s['area'], 5.99 * np.pi * 2)
        close(s['ratio'], 2)
        self.measure(area=s['area'], ratio=s['ratio'], eigenvalues=s['eigenvalues'].tolist())

    def test_invariance_scale_and_degenerate(self):
        from ellipse_metrics import ellipse_metrics
        points = np.array([[2., 0], [-2, 0], [0, 1], [0, -1]])
        q = np.array([[0, -1], [1, 0]])
        base = ellipse_metrics(points, 5.99, 2.45, 'axes')
        moved = ellipse_metrics(points @ q.T + [8, 4], 5.99, 2.45, 'axes')
        scaled = ellipse_metrics(points * 2, 5.99, 2.45, 'axes')
        close(moved['area'], base['area'])
        close(moved['ratio'], base['ratio'])
        close(scaled['area'], base['area'] * 4)
        with self.assertRaises(ValueError):
            ellipse_metrics([[0, 0], [1, 0], [2, 0]], 5.99, 2.45, 'axes')
        self.measure(area_ratio_after_scale=scaled['area'] / base['area'], rigid_area_error=abs(moved['area'] - base['area']))


CLASSES = dict(zip(['filtering', 'mvc_preprocess', 'calibration', 'segment_frames', 'joint_rotation',
                   'kinematic_angles', 'normalization', 'peak_detection', 'peak_windows',
                   'spectral_metrics', 'window_summary', 'ellipse_metrics'],
                  [Filtering, MvcPreprocess, Calibration, SegmentFrames, JointRotation,
                   KinematicAngles, Normalization, PeakDetection, PeakWindows, SpectralMetrics,
                   WindowSummary, EllipseMetrics]))


def run_checks(cls):
    result = unittest.TestResult()
    for test in unittest.defaultTestLoader.loadTestsFromTestCase(cls):
        f, e = len(result.failures), len(result.errors)
        test.run(result)
        state = 'ERROR' if len(result.errors) > e else 'FAIL' if len(result.failures) > f else 'PASS'
        print(state, test.id(), json.dumps(getattr(test, 'measurement', {}), sort_keys=True))
    return 0 if result.wasSuccessful() else 1
