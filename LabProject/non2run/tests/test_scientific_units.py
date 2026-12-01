"""Independent integration seams with invented values; no study files or drivers."""
from pathlib import Path
import sys
import unittest
import numpy as np
from numpy.testing import assert_allclose as close, assert_array_equal as equal
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import filtering
import mvc_preprocess
import calibration
import segment_frames
import joint_rotation
import kinematic_angles
import normalization
import peak_detection
import peak_windows
import spectral_metrics
import window_summary
import ellipse_metrics


class ScientificUnits(unittest.TestCase):
    def test_filtering(self):
        t = np.arange(4000) / 500
        x = np.cos(2 * np.pi * 25 * t)
        y = filtering.zero_phase(x, filtering.butter_sos(500, 2, 25, 'lowpass'), 'odd', 9)
        close(np.std(y[1000:-1000]) / np.std(x[1000:-1000]), .5, atol=1e-7)
        impulse = np.zeros(601); impulse[300] = 1
        out = filtering.zero_phase(impulse, filtering.butter_sos(500, 2, 25, 'lowpass'), 'odd', 9)
        self.assertEqual(int(np.argmax(out)), 300)
        with self.assertRaises(ValueError):
            filtering.butter_sos(1000, 2, [30, 550], 'bandpass')

    def test_mvc_preprocess(self):
        x = mvc_preprocess.rectify([[-6, 8], [2, -4], [-4, 0], [8, 2]])
        w = mvc_preprocess.moving_stats(x, 8, .25, 0)
        equal(w['mean'], [[4, 6], [6, 1]])
        close(w['rms'], np.sqrt([[20, 40], [40, 2]]))
        equal(mvc_preprocess.trial_maximum(x), [8, 8])
        equal(mvc_preprocess.across_trials([[8, 8], [10, 4]]), [10, 8])
        with self.assertRaises(ValueError):
            mvc_preprocess.moving_stats([[1]], 8, .25, 0)

    def test_calibration(self):
        o = np.array([4., -3, 2])
        basis = calibration.cluster_basis(o, o + [0, 1, 0], o + [0, 0, 1])
        local = calibration.transform_point(o + [2, 3, 5], o, basis, 'global_to_local')
        close(local, [3, 2, -5])
        close(calibration.transform_point(local, o, basis, 'local_to_global'), o + [2, 3, 5])
        equal(calibration.zup_to_yup([[7, 8, 9]]), [[7, 9, -8]])
        with self.assertRaises(ValueError):
            calibration.cluster_basis(o, o, o + [0, 1, 0])

    def test_segment_frames(self):
        a = segment_frames.arm_frame([0, 0, 3], [2, 0, 0], [-2, 0, 0], 'cross_product_proposal')
        close(a, [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        r = segment_frames.forearm_frame([2, 0, 3], [-2, 0, 3], [0, 0, 0], [1, 0, 0], 'right')
        close(r, a)
        close(segment_frames.hand_frame([-2, 0, 3], [2, 0, 3], [0, 0, 0]), a)
        with self.assertRaises(ValueError):
            segment_frames.arm_frame([0, 0, 3], [2, 0, 0], [-2, 0, 0], 'historical')

    def test_joint_rotation(self):
        p = Rotation.from_euler('z', 55, degrees=True).as_matrix()
        d = Rotation.from_euler('x', 15, degrees=True).as_matrix()
        close(joint_rotation.relative_rotation(p[None], d[None], p, d)[0], np.eye(3), atol=1e-10)
        close(joint_rotation.relative_rotation(p[None], d[None], None, None)[0], p @ d.T)
        with self.assertRaises(ValueError):
            joint_rotation.relative_rotation(p[None], d[None], p, None)

    def test_kinematic_angles(self):
        close(kinematic_angles.angle_between([[1, 0, 0]], [[1, 1, 0]]), [45])
        matrix = Rotation.from_euler('ZYX', [40, -20, 15], degrees=True).as_matrix()[None]
        close(kinematic_angles.euler_angles(matrix, 'zyx', 'intrinsic'), [[40, -20, 15]], atol=1e-10)
        matrix = Rotation.from_euler('zxy', [15, 5, -25], degrees=True).as_matrix()[None]
        close(kinematic_angles.euler_angles(matrix, 'zxy', 'extrinsic'), [[15, 5, -25]], atol=1e-10)
        with self.assertRaises(ValueError):
            kinematic_angles.angle_between([[0, 0, 0]], [[1, 1, 0]])

    def test_normalization(self):
        s = normalization.diagnostic_percent([[-9, 6]], [12, 3], ['v', 'u'], ['u', 'v'])
        equal(s['values'], [[300, 50]])
        self.assertFalse(s['formal_usable'])
        with self.assertRaises(ValueError):
            normalization.diagnostic_percent([[1]], [0], ['u'], ['u'])

    def test_peak_detection(self):
        x = [0, 2, 0, 5, 5, 5, 0, -6, 0, 3, 0]
        equal(peak_detection.local_peaks(x, (2, 11), 'positive', 3), [4, 9])
        equal(peak_detection.local_peaks(x, (0, 11), 'negative', 6), [7])
        equal(peak_detection.local_peaks([3, 2, 1], (0, 3), 'positive', 0), [])

    def test_peak_windows(self):
        t = 5 + np.arange(16) / 8
        s = peak_windows.peak_windows(np.arange(16) * 3, t, [6], .25, .375, 8, 1e-10)
        equal(s['indices'], [[6, 11]])
        close(s['mean'], [24])
        equal(s['max'], [30])
        with self.assertRaises(ValueError):
            peak_windows.peak_windows(np.arange(16), t, [5], .25, .25, 8, 1e-10)

    def test_spectral_metrics(self):
        t = np.arange(128) / 128
        x = sum(a * np.cos(2 * np.pi * f * t) for a, f in [(4, 4), (3, 12), (2, 20)])
        self.assertEqual(spectral_metrics.spectral_median(x, 128, 'amplitude', 'fft'), 12)
        self.assertEqual(spectral_metrics.spectral_median(x, 128, 'power', 'fft'), 4)
        self.assertAlmostEqual(spectral_metrics.linear_slope([2, 4, 8], [9, 15, 27]), 3)
        with self.assertRaises(ValueError):
            spectral_metrics.spectral_median(np.zeros(8), 128, 'power', 'fft')

    def test_window_summary(self):
        s = window_summary.describe([[2, -8], [6, -4]])
        equal(s['mean'], [4, -6]); equal(s['std'], [2, 2])
        b = window_summary.block_means([[2], [4], [6], [8]], 2, 1, 'reject')
        equal(b['values'], [[3], [7]])
        e = window_summary.event_summary([[3], [7]], [[4], [8]])
        equal(e['mean'], [5]); equal(e['max'], [8])
        g = window_summary.group_means([[5], [7], [12]], ['b', 'b', 'a'])
        equal(g['values'], [[6], [12]])
        with self.assertRaises(ValueError):
            window_summary.describe([[np.nan]])

    def test_ellipse_metrics(self):
        p = np.array([[3., 0], [-3, 0], [0, 1], [0, -1]])
        s = ellipse_metrics.ellipse_metrics(p, 5.99, 2.45, 'axes')
        close(s['ratio'], 3)
        close(s['area'], 5.99 * np.pi * 2)
        close(ellipse_metrics.ellipse_metrics(p + [4, -7], 5.99, 2.45, 'axes')['area'], s['area'])


if __name__ == '__main__':
    unittest.main()
