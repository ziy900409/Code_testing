"""Rigid gap fill and within-subject intervals on invented data only."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from heading_analysis import kabsch_poses, rigid_fill, cousineau_morey
from reproduction_io import ReproductionError

BODY = np.array([[0, 0, 0], [18, 0, 0], [10, 44, 0], [25, 30, 8]], float)  # invented M1, M2, M3, M4


def moving_body(n=400, seed=7):
    rng = np.random.default_rng(seed)
    rot = Rotation.from_rotvec(np.cumsum(rng.normal(scale=.02, size=(n, 3)), axis=0)).as_matrix()
    shift = np.cumsum(rng.normal(scale=.5, size=(n, 3)), axis=0)
    return np.einsum('nij,kj->nki', rot, BODY) + shift[:, None]


class RigidFillTests(unittest.TestCase):
    def test_poses_reproduce_anchors(self):
        pts = moving_body()
        anchors = pts[:, [0, 2, 3]]
        r, c = kabsch_poses(anchors, anchors[0])
        template = anchors[0] - anchors[0].mean(axis=0)
        np.testing.assert_allclose(np.einsum('nij,kj->nki', r, template) + c[:, None], anchors, atol=1e-9)
        np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-12)

    def test_gap_recovered_exactly(self):
        pts = moving_body()
        truth = pts[:, 1].copy()
        invalid = np.zeros(len(pts), bool)
        invalid[120:170] = True
        invalid[300] = True
        damaged = truth.copy()
        damaged[invalid] = np.nan
        filled, audit = rigid_fill(damaged, pts[:, [0, 2, 3]], invalid)
        np.testing.assert_allclose(filled, truth, atol=1e-9)
        np.testing.assert_array_equal(filled[~invalid], truth[~invalid])
        self.assertEqual((audit['filled_frames'], audit['longest_gap']), (51, 50))
        self.assertLess(audit['rigidity_max'], 1e-9)

    def test_noisy_valid_frames_give_average_local_position(self):
        pts = moving_body()
        noise = np.random.default_rng(1).normal(scale=.1, size=(len(pts), 3))
        target = pts[:, 1] + noise
        invalid = np.zeros(len(pts), bool)
        invalid[50:60] = True
        filled, audit = rigid_fill(target, pts[:, [0, 2, 3]], invalid)
        self.assertLess(np.max(np.linalg.norm(filled[invalid] - pts[invalid, 1], axis=1)), .05)
        self.assertGreater(audit['rigidity_rms'], .1)

    def test_rejections(self):
        pts = moving_body()
        invalid = np.zeros(len(pts), bool)
        line = np.stack([pts[:, 0], pts[:, 0] + [1, 0, 0], pts[:, 0] + [2, 0, 0]], axis=1)
        with self.assertRaises(ReproductionError):
            rigid_fill(pts[:, 1], line, invalid)
        with self.assertRaises(ReproductionError):
            rigid_fill(pts[:, 1], pts[:, [0, 2]], invalid)
        bad = invalid.copy()
        bad[:350] = True
        with self.assertRaises(ReproductionError):
            rigid_fill(pts[:, 1], pts[:, [0, 2, 3]], bad)


class WithinSubjectIntervalTests(unittest.TestCase):
    def test_pure_subject_offsets_have_zero_width(self):
        base = np.array([3., 5, 4, 8])
        means, half = cousineau_morey(base + np.array([[0], [10], [-4], [7]]))
        np.testing.assert_allclose(means, base + 13 / 4)
        np.testing.assert_allclose(half, 0, atol=1e-12)

    def test_hand_answer(self):
        data = np.array([[1, 2, 3, 6], [2, 4, 4, 6], [3, 3, 5, 9]], float)
        means, half = cousineau_morey(data)
        np.testing.assert_allclose(means, [2, 3, 4, 7])
        w = 4.302652729749464 * 2 / 3  # t(.975, 2) * sqrt(4/3) / sqrt(3)
        np.testing.assert_allclose(half, [0, w, 0, w], atol=1e-9)


if __name__ == '__main__':
    unittest.main()
