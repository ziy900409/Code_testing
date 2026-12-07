"""Synthetic geometry and an independent BA-filter/SVD-yaw oracle."""
import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from heading_duration import heading_window, analyse_heading_window, locate_heading
from mouse_frame_dispersion import cluster_window, analyse_mouse_frames
from finger_mr_angle import FILTER
from ellipse_metrics import ellipse_metrics


def moving_cluster(seconds=20, fs=50, start=1):
    n = int(seconds*fs)+start-1
    t = np.arange(n)/fs
    yaw = .1*t
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.zeros((n, 3, 3))
    rotation[:, 0, 0] = rotation[:, 1, 1] = c
    rotation[:, 1, 0] = s; rotation[:, 0, 1] = -s; rotation[:, 2, 2] = 1
    p = np.tile([[0., 0, 0], [20, 0, 0], [0, 15, 0], [15, 3, 2]], (n, 1, 1))
    p[:, 3, 0] += np.sin(t*2); p[:, 3, 1] += 2*np.cos(t*3)
    return np.einsum('nij,nkj->nki', rotation, p), np.zeros((n, 4))


class HeadingDurationTests(unittest.TestCase):
    def test_four_corners_known_area(self):
        xy = np.array([[0, 0], [2, 0], [0, 2], [2, 2]], float)
        np.testing.assert_allclose(np.cov(xy, rowvar=False), np.diag([4/3, 4/3]))
        self.assertAlmostEqual(ellipse_metrics(xy, 5.99, 2.45, 'axes')['area'], 5.99*np.pi*4/3)

    def test_twenty_seconds_legacy_arrays(self):
        p, r = moving_cluster(start=5)
        old = analyse_mouse_frames(cluster_window(p, r, 50, 5, 20), 50, FILTER,
                                   dict(area_factor=5.99, radius_factor=2.45))
        new = analyse_heading_window(heading_window(p, r, 50, 5, 20))
        for key in ('filtered', 'heading_theta', 'heading_xy', 'heading_area'):
            np.testing.assert_allclose(new[key], old[key], rtol=1e-9, atol=1e-9)
        self.assertEqual(new['raw_indices'], [4, 1004])

    def test_full_150_second_independent_oracle(self):
        p, r = moving_cluster(150, start=8)
        w = heading_window(p, r, 50, 8, 150)
        new = analyse_heading_window(w)
        self.assertEqual(w['raw_indices'], [7, 7507])
        b, a = butter(2, 10/.802, fs=50, btype='lowpass')
        filtered = filtfilt(b, a, p[7:7507], axis=0, padtype='odd', padlen=9)
        mouse = filtered[:, :3, :2] - filtered[:, :3, :2].mean(axis=1, keepdims=True)
        relative = filtered[:, 1, :2] - filtered[:, 3, :2]
        xy = []
        for frame, vector in zip(mouse, relative):
            u, _, vt = np.linalg.svd(mouse[0].T @ frame)
            row_rotation = u @ vt
            xy.append(vector @ row_rotation.T)
        xy = np.array(xy)
        covariance = (xy-xy.mean(axis=0)).T @ (xy-xy.mean(axis=0))/(len(xy)-1)
        area = 5.99*np.pi*np.sqrt(np.linalg.det(covariance))
        np.testing.assert_allclose(new['heading_xy'], xy, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(new['heading_area'], area, rtol=1e-9, atol=1e-9)

    def test_translation_rotation_and_unit_square(self):
        p, r = moving_cluster()
        def result(points, scale=1):
            return analyse_heading_window(heading_window(points, r, 50, 1, 20), scale)
        a = result(p)
        q = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        rotated = result(p @ q.T + [32, -40, 6])
        np.testing.assert_allclose(rotated['heading_xy'], a['heading_xy'] @ q[:2, :2].T, atol=1e-9)
        self.assertAlmostEqual(rotated['heading_area'], a['heading_area'], places=9)
        self.assertAlmostEqual(result(p*10)['heading_area']/a['heading_area'], 100, places=8)
        self.assertAlmostEqual(result(p/1000, 1000)['heading_area']/a['heading_area'], 1, places=8)
        self.assertAlmostEqual(result(p, 1000)['heading_area']/a['heading_area'], 1e6, places=2)

    def test_window_rejects_occlusion_not_outside(self):
        p, r = moving_cluster(start=3)
        p[:2] = np.nan
        self.assertEqual(len(heading_window(p, r, 50, 3, 20)['raw']), 1000)
        for points, residuals, start, duration in ((p[:-1], r[:-1], 3, 20),
                (p, r, 3, 150), (p, r, 0, 20), (p, r, 3, True)):
            with self.assertRaises(ValueError):
                heading_window(points, residuals, 50, start, duration)
        r[8, 1] = -1
        with self.assertRaises(ValueError): heading_window(p, r, 50, 3, 20)

    def test_plane_not_required_and_unique_native_mapping(self):
        p, r = moving_cluster()
        p[:, 2] = 2*p[:, 1]  # 3D plane is collinear; horizontal yaw remains identifiable.
        self.assertGreater(analyse_heading_window(heading_window(p, r, 50, 1, 20))['heading_area'], 0)
        self.assertEqual(locate_heading(['x:MOS1', 'MOS2', 'MOS3', 'RMD1'], 'Vicon'), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            locate_heading(['M1', 'MOS1', 'M2', 'M3', 'R.M.Finger1'], 'Vicon')
        with self.assertRaises(ValueError):
            locate_heading(['MOS1', 'MOS2', 'MOS3', 'RMD1'], 'Cortex')


if __name__ == '__main__': unittest.main()
