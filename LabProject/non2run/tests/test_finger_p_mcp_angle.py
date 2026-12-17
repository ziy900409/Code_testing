"""Synthetic known-answer tests for the right little-finger MCP angle; no study files.

Expected numbers are derived by hand from the geometry in each docstring, never from the
code under test.  Runs under pytest or `python -m unittest`.
"""
from pathlib import Path
import math
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'tools')]
import finger_p_mcp_angle as pm
from reproduction_io import ReproductionError

SRC = 'a'*64


def pose(p1, p2, uln, rad):
    return np.array([p1, p2, uln, rad], dtype=float)


def static(frame, n):
    return np.repeat(frame[None], n, axis=0)


def window(points, fs=100.0, start=1, residuals=None):
    n = len(points)
    residuals = np.zeros((n, 4)) if residuals is None else residuals
    return pm.window_four(points, residuals, fs, start, pm.ROLES, [SRC]*4, SRC,
                          np.repeat(np.arange(n)[:, None], 4, axis=1))


# Uln=(0,-5,0), Rad=(0,5,0)  ->  W=(0,0,0); P1=(60,0,0)  ->  a=(60,0,0).
ULN, RAD, P1 = (0, -5, 0), (0, 5, 0), (60, 0, 0)
STRAIGHT = pose(P1, (90, 0, 0), ULN, RAD)            # b=(30,0,0): 0 deg
RIGHT = pose(P1, (60, 30, 0), ULN, RAD)              # b=(0,30,0): 90 deg
DEG45 = pose(P1, (90, 30, 0), ULN, RAD)              # b=(30,30,0): cos=1/sqrt2 -> 45 deg
DEG60 = pose(P1, (75, 15*math.sqrt(3), 0), ULN, RAD)  # b=(15,15*sqrt3,0): cos=1/2 -> 60 deg
DEG120 = pose(P1, (45, 15*math.sqrt(3), 0), ULN, RAD)  # b=(-15,15*sqrt3,0): cos=-1/2 -> 120 deg


def rotation():
    """Rz(30 deg) @ Rx(50 deg), written out by hand."""
    cz, sz, cx, sx = math.cos(math.radians(30)), math.sin(math.radians(30)), math.cos(math.radians(50)), math.sin(math.radians(50))
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return rz @ rx


class Geometry(unittest.TestCase):
    def angle(self, frame, n=2000, fs=100.0):
        return pm.analyse_four(window(static(frame, n), fs), pm.FILTER)

    def test_known_angles(self):
        for frame, expected in ((STRAIGHT, 0.0), (RIGHT, 90.0), (DEG45, 45.0), (DEG60, 60.0), (DEG120, 120.0)):
            r = self.angle(frame)
            self.assertAlmostEqual(r['mean_angle'], expected, delta=1e-6)
            self.assertAlmostEqual(r['sd_angle'], 0.0, delta=1e-6)
            np.testing.assert_allclose(r['angles'], expected, atol=1e-6)

    def test_included_equals_historical_vertex_angle(self):
        # Historical LittleFinger = angle at vertex P1 between (P2-P1) and (W-P1).
        # DEG45: P2-P1=(30,30,0), W-P1=(-60,0,0): cos=-1800/(30*sqrt2*60)=-1/sqrt2 -> 135 deg.
        # DEG60: P2-P1=(15,15sqrt3,0), W-P1=(-60,0,0): cos=-900/(30*60)=-1/2 -> 120 deg.
        for frame, theta, hist in ((DEG45, 45.0, 135.0), (DEG60, 60.0, 120.0), (STRAIGHT, 0.0, 180.0)):
            r = self.angle(frame)
            self.assertAlmostEqual(r['mean_included'], hist, delta=1e-6)
            np.testing.assert_allclose(r['included'], 180-r['angles'], atol=1e-12)
            self.assertAlmostEqual(r['mean_angle'], theta, delta=1e-6)

    def test_rigid_motion_and_positive_scale_invariance(self):
        R, t = rotation(), np.array([123.0, -45.5, 987.0])
        for scale in (1.0, 2.5, 0.01):
            frame = scale*(DEG45 @ R.T) + t
            self.assertAlmostEqual(self.angle(frame)['mean_angle'], 45.0, delta=1e-6)
            frame = scale*(DEG120 @ R.T) + t
            self.assertAlmostEqual(self.angle(frame)['mean_angle'], 120.0, delta=1e-6)

    def test_moving_wrist_midpoint_changes_angle(self):
        # Same P1,P2 as STRAIGHT (b=(30,0,0)); move Uln/Rad so W=(60,-60,0): a=(0,60,0) -> 90 deg.
        moved = pose(P1, (90, 0, 0), (55, -60, 0), (65, -60, 0))
        self.assertAlmostEqual(self.angle(STRAIGHT)['mean_angle'], 0.0, delta=1e-6)
        self.assertAlmostEqual(self.angle(moved)['mean_angle'], 90.0, delta=1e-6)
        # Only one wrist marker moved: Uln=(0,-125,0) -> W=(0,-60,0), a=(60,60,0), b=(30,0,0) -> 45 deg.
        one = pose(P1, (90, 0, 0), (0, -125, 0), RAD)
        self.assertAlmostEqual(self.angle(one)['mean_angle'], 45.0, delta=1e-6)

    def test_slow_sweep_tracks_hand_angle(self):
        # b rotates in the xy plane: theta(t) = 30 + 20 sin(2 pi 0.3 t); slow vs 12.47 Hz cutoff.
        fs, n = 200.0, 4000
        t = np.arange(n)/fs
        theta = 30 + 20*np.sin(2*np.pi*.3*t)
        p2 = np.stack([60+30*np.cos(np.radians(theta)), 30*np.sin(np.radians(theta)), np.zeros(n)], axis=1)
        pts = np.stack([np.tile(P1, (n, 1)), p2, np.tile(ULN, (n, 1)), np.tile(RAD, (n, 1))], axis=1).astype(float)
        r = pm.analyse_four(window(pts, fs), pm.FILTER)
        np.testing.assert_allclose(r['angles'][50:-50], theta[50:-50], atol=1e-3)
        self.assertAlmostEqual(r['mean_angle'], 30.0, delta=.05)

    def test_window_bounds(self):
        # fs=100, start_1based=11 -> [10, 10+2000); fs=200 -> [10, 4010).
        self.assertEqual(window(static(DEG45, 2100), 100.0, 11)['raw_indices'], [10, 2010])
        self.assertEqual(window(static(DEG45, 4100), 200.0, 11)['raw_indices'], [10, 4010])
        with self.assertRaises(ValueError):
            window(static(DEG45, 2005), 100.0, 11)  # window not covered; clipping forbidden


class Validity(unittest.TestCase):
    def test_label_resolution(self):
        self.assertEqual(pm.locate_four(['x', 'RLT1', 'RLT2', 'RUS', 'RRS'], 'Vicon'), [1, 2, 3, 4])
        self.assertEqual(pm.locate_four(['SUBJ:RRS', 'SUBJ:RUS', 'SUBJ:RLT2', 'SUBJ:RLT1'], 'Vicon'), [3, 2, 1, 0])
        self.assertEqual(pm.locate_four(list(pm.ROLES)+['R.R.Finger1'], 'Cortex'), [0, 1, 2, 3])
        self.assertEqual(pm.locate_four(['R.Wrist.Rad', 'R.P.Finger1', 'R.Wrist.Uln', 'R.P.Finger2'], 'Vicon'), [1, 3, 2, 0])

    def test_missing_or_ambiguous_roles_rejected(self):
        bad = [
            (['RLT1', 'RUS', 'RRS', 'RRG2'], 'Vicon'),                       # P2 missing; no fallback to ring finger
            (['RLT1', 'RLT2', 'RUS', 'RRS', 'R.P.Finger1'], 'Vicon'),        # P1 twice (native + canonical)
            (['a:RLT1', 'b:RLT1', 'RLT2', 'RUS', 'RRS'], 'Vicon'),           # P1 twice via prefixes
            (['RLT1', 'RLT2', 'RUS', 'RRS'], 'Cortex'),                      # Cortex must use canonical names
            (['R.P.Finger1', 'R.P.Finger2', 'R.Wrist.Uln'], 'Cortex'),       # Rad missing
            (['RLT1x', 'RLT2', 'RUS', 'RRS'], 'Vicon'),                      # no substring matching
            (list(pm.ROLES), 'Qualisys'),                                    # unknown instrument
        ]
        for labels, system in bad:
            with self.assertRaises(ReproductionError, msg=str(labels)):
                pm.locate_four(labels, system)

    def test_nan_or_negative_residual_in_window_rejected(self):
        pts = static(DEG45, 2100)
        for marker in range(4):
            p = pts.copy(); p[500, marker, 1] = np.nan
            with self.assertRaises(ReproductionError):
                window(p, 100.0, 11)
            res = np.zeros((2100, 4)); res[10, marker] = -1
            with self.assertRaises(ReproductionError):
                window(pts, 100.0, 11, res)
            res = np.zeros((2100, 4)); res[2009, marker] = np.nan
            with self.assertRaises(ReproductionError):
                window(pts, 100.0, 11, res)
        # Invalid samples outside [10, 2010) are irrelevant.
        p = pts.copy(); p[9, 0] = np.nan; p[2010, 3] = np.nan
        res = np.zeros((2100, 4)); res[5, 2] = -1
        self.assertEqual(window(p, 100.0, 11, res)['raw_indices'], [10, 2010])

    def test_invalid_mask_marks_exact_samples(self):
        pts = static(DEG45, 10); res = np.zeros((10, 4))
        pts[3, 1, 0] = np.inf; res[7, 2] = -1; res[8, 0] = np.nan
        mask = pm.invalid_mask(pts, res)
        self.assertEqual([np.flatnonzero(mask[:, k]).tolist() for k in range(4)], [[8], [3], [7], []])

    def test_zero_length_raw_vectors_rejected(self):
        pts = static(DEG45, 2000)
        p = pts.copy(); p[100, 0] = (p[100, 2]+p[100, 3])/2      # P1 == W -> |a| = 0
        with self.assertRaises(ReproductionError):
            window(p)
        p = pts.copy(); p[200, 1] = p[200, 0]                     # P2 == P1 -> |b| = 0
        with self.assertRaises(ReproductionError):
            window(p)

    def test_protocol_frozen(self):
        w = window(static(DEG45, 2000))
        with self.assertRaises(ReproductionError):
            pm.analyse_four(w, dict(pm.FILTER, cutoff_hz=6.0))
        with self.assertRaises(ReproductionError):
            pm.analyse_four(dict(w, roles=['R.R.Finger1', *pm.ROLES[1:]]), pm.FILTER)
        with self.assertRaises(ReproductionError):
            pm.window_four(static(DEG45, 2000), np.zeros((2000, 4)), 100.0, 1, pm.ROLES, [SRC, SRC, SRC, 'b'*64], SRC,
                           np.repeat(np.arange(2000)[:, None], 4, axis=1))

    def test_definition_constants(self):
        self.assertEqual(pm.ROLES, ('R.P.Finger1', 'R.P.Finger2', 'R.Wrist.Uln', 'R.Wrist.Rad'))
        self.assertEqual(pm.NATIVE, ('RLT1', 'RLT2', 'RUS', 'RRS'))
        self.assertEqual(pm.FILTER, dict(order=2, cutoff_hz=10/.802, padtype='odd', padlen=9))


if __name__ == '__main__':
    unittest.main()
