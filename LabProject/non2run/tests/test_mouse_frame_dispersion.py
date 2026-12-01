"""Mouse-following coordinate diagnostics on invented geometry only."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from calibration import cluster_basis
from mouse_frame_dispersion import (cluster_window, heading_angles, to_heading_frame, plane_frame,
                                    analyse_mouse_frames)
from reproduction_io import ReproductionError

MOUSE = np.array([[0, 0, 0], [18, 0, 0], [10, 44, 0]], float)  # invented M1, M2, M3 layout (mm)
FILTER = dict(order=2, cutoff_hz=10 / .802, padtype='odd', padlen=9)
ELLIPSE = dict(area_factor=5.99, radius_factor=2.45)


def yaw(angles):
    return Rotation.from_euler('z', np.asarray(angles)[:, None]).as_matrix()


def scene(n=2000, fs=100, tilt_deg=0.0, extra=None):
    """Mouse yaws +-0.6 rad slowly; finger wobbles in mouse frame with known covariance."""
    t = np.arange(n) / fs
    theta = 0.6 * np.sin(2 * np.pi * 0.25 * t)
    local_finger = np.column_stack([-100 + 4 * np.sin(2 * np.pi * 1.0 * t),
                                    30 + 2 * np.cos(2 * np.pi * 1.0 * t),
                                    np.full(n, 55.0)])
    tilt = Rotation.from_euler('x', tilt_deg, degrees=True).as_matrix()
    body = np.vstack([MOUSE @ tilt.T, [[0, 0, 0]]])  # mouse markers tilted; finger defined separately
    q = yaw(theta)
    markers = np.einsum('nij,mj->nmi', q, body[:3])
    finger = np.einsum('nij,nj->ni', q, MOUSE[1] - local_finger)  # M2 - finger = local_finger in yaw frame
    points = np.concatenate([markers, finger[:, None]], axis=1) + [300, -50, 20] + 40 * np.column_stack(
        [np.sin(2 * np.pi * .1 * t), np.cos(2 * np.pi * .1 * t), 0 * t])[:, None]
    if extra is not None:
        points = np.einsum('ij,nmj->nmi', extra[0], points) + extra[1]
    return points, theta, local_finger, t


def known_area(local_xy):
    return 5.99 * np.pi * np.sqrt(np.linalg.det(np.cov(local_xy, rowvar=False, ddof=1)))


class MouseFrameTests(unittest.TestCase):
    def test_heading_recovers_yaw_and_ignores_constant_tilt(self):
        q = yaw(np.radians([0, 30, 60, 90]))
        for tilt in (0, 40):
            shape = MOUSE @ Rotation.from_euler('x', tilt, degrees=True).as_matrix().T
            pts = np.einsum('nij,mj->nmi', q, shape) + [5, -3, 2]
            np.testing.assert_allclose(heading_angles(pts[:, :, :2]), np.radians([0, 30, 60, 90]), atol=1e-12)
        with self.assertRaises(ReproductionError):
            heading_angles(np.zeros((3, 3, 2)))

    def test_heading_unwraps_full_turns(self):
        angles = np.linspace(0, 4 * np.pi, 50)
        pts = np.einsum('nij,mj->nmi', yaw(angles), MOUSE)
        np.testing.assert_allclose(heading_angles(pts[:, :, :2]), angles, atol=1e-10)

    def test_to_heading_frame_inverts_rotation(self):
        theta = np.radians([0, 30, 90, 180])
        local = np.array([[1.5, -1.0]] * 4)
        global_xy = np.einsum('nij,nj->ni', yaw(theta)[:, :2, :2], local)
        np.testing.assert_allclose(to_heading_frame(global_xy, theta), local, atol=1e-12)

    def test_plane_frame_matches_cluster_basis(self):
        rng = np.random.default_rng(3)
        m1, m2, m3, v = (rng.normal(size=(20, 3)) * s for s in (5, 5, 5, 50))
        m2 += [18, 0, 0]; m3 += [10, 44, 0]
        local, normal = plane_frame(m1, m2, m3, v)
        for i in range(20):
            basis = cluster_basis(m1[i], m2[i], m3[i])
            np.testing.assert_allclose(local[i], basis @ v[i], atol=1e-10)
            np.testing.assert_allclose(normal[i], basis[1], atol=1e-12)
        with self.assertRaises(ReproductionError):
            plane_frame(m1, m1, m3, v)

    def test_known_local_area_survives_mouse_rotation_and_rigid_scene_change(self):
        points, theta, local_finger, t = scene()
        residuals = np.zeros(points.shape[:2])
        window = cluster_window(points, residuals, 100, 1, 20)
        result = analyse_mouse_frames(window, 100, FILTER, ELLIPSE)
        expected = known_area(local_finger[:, :2])
        # Filter passes 1 Hz and 0.25 Hz content almost unchanged; tolerance covers that attenuation only.
        self.assertAlmostEqual(result['heading_area'] / expected, 1, delta=2e-3)
        self.assertGreater(result['global_area'], 5 * result['heading_area'])
        np.testing.assert_allclose(result['heading_theta'], theta - theta[0], atol=2e-3)
        # Flat mouse: plane in-plane axes are a reflection of the heading axes; filtering keeps rigidity only to ~1e-5.
        np.testing.assert_allclose(result['plane_area'], result['heading_area'], rtol=1e-3)
        moved = scene(extra=(Rotation.from_euler('z', 1.1).as_matrix(), np.array([-40, 7, 3])))[0]
        other = analyse_mouse_frames(cluster_window(moved, residuals, 100, 1, 20), 100, FILTER, ELLIPSE)
        self.assertAlmostEqual(other['heading_area'], result['heading_area'], delta=1e-6 * result['heading_area'])
        self.assertAlmostEqual(other['plane_area'], result['plane_area'], delta=1e-6 * result['plane_area'])

    def test_tilted_marker_plane_changes_plane_area_but_not_heading_area(self):
        flat = scene()[0]
        tilted, _, local_finger, _ = scene(tilt_deg=40)
        residuals = np.zeros(flat.shape[:2])
        a = analyse_mouse_frames(cluster_window(flat, residuals, 100, 1, 20), 100, FILTER, ELLIPSE)
        b = analyse_mouse_frames(cluster_window(tilted, residuals, 100, 1, 20), 100, FILTER, ELLIPSE)
        self.assertAlmostEqual(b['heading_area'], a['heading_area'], delta=1e-6 * a['heading_area'])
        self.assertGreater(abs(b['plane_area'] / a['plane_area'] - 1), .1)
        self.assertAlmostEqual(float(np.median(b['plane_normal_abs_z'])), np.cos(np.radians(40)), delta=1e-4)

    def test_vertical_finger_motion_does_not_change_heading_area(self):
        points, _, _, t = scene()
        lifted = points.copy()
        lifted[:, 3, 2] += 15 * np.sin(2 * np.pi * .7 * t)
        residuals = np.zeros(points.shape[:2])
        a = analyse_mouse_frames(cluster_window(points, residuals, 100, 1, 20), 100, FILTER, ELLIPSE)
        b = analyse_mouse_frames(cluster_window(lifted, residuals, 100, 1, 20), 100, FILTER, ELLIPSE)
        self.assertAlmostEqual(b['heading_area'], a['heading_area'], delta=1e-9 * a['heading_area'])

    def test_global_area_equals_formal_two_marker_pipeline(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
        from task_dispersion import marker_window, analyse_window
        points, *_ = scene(n=2100)
        residuals = np.zeros(points.shape[:2])
        formal = analyse_window(marker_window(points[:, [1, 3]], residuals[:, [1, 3]], 100, 3, 20), 100, FILTER, ELLIPSE)
        mine = analyse_mouse_frames(cluster_window(points, residuals, 100, 3, 20), 100, FILTER, ELLIPSE)
        self.assertEqual(mine['global_area'], formal['reported_area'])
        np.testing.assert_array_equal(mine['relative_xyz'], formal['relative_xyz'])

    def test_window_rejects_occlusion_and_wrong_length(self):
        points, *_ = scene(n=2100)
        residuals = np.zeros(points.shape[:2])
        w = cluster_window(points, residuals, 100, 3, 20)
        self.assertEqual(w['raw_indices'], [2, 2002])
        bad = residuals.copy(); bad[500, 0] = -1
        with self.assertRaises(ReproductionError):
            cluster_window(points, bad, 100, 3, 20)
        with self.assertRaises(ReproductionError):
            cluster_window(points, residuals, 100, 3, 15)
        with self.assertRaises(ReproductionError):
            cluster_window(points[:, :3], residuals[:, :3], 100, 3, 20)


if __name__ == '__main__':
    unittest.main()
