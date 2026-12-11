"""Pure-synthetic unit tests for GridShot 150 s kinematics covariate and JASA statistics.

Zero real participant IDs, source filenames, or study numeric values.
Cross-checks against independent brute-force and analytic oracles (SPEC.md §§5-7).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

import ezc3d
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

import gridshot_jasa_kinematics as gkin
import gridshot_jasa_stats as gstats


def _make_mouse_cluster(
    centroid_xy_mm: np.ndarray,
    z_mm: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3 rigid-body markers (M1, M2, M3) with exact centroid equal to centroid_xy_mm."""
    n_frames = len(centroid_xy_mm)
    if z_mm is None:
        z_mm = np.zeros(n_frames, dtype=float)
    # Offsets sum to (0, 0, 0) so the equal-weight XY centroid is exact.
    offsets = np.array(
        [
            [15.0, 0.0, 5.0],
            [-7.5, 13.0, -2.0],
            [-7.5, -13.0, -3.0],
        ],
        dtype=float,
    )
    points = np.zeros((n_frames, 3, 3), dtype=float)
    for m in range(3):
        points[:, m, 0] = centroid_xy_mm[:, 0] + offsets[m, 0]
        points[:, m, 1] = centroid_xy_mm[:, 1] + offsets[m, 1]
        points[:, m, 2] = z_mm + offsets[m, 2]
    residuals = np.zeros((n_frames, 3), dtype=float)
    return points, residuals


class TestGridshotJasaKinematics(unittest.TestCase):
    def test_constant_speed_and_z_axis_invariance(self):
        fs = 100.0
        seconds = 150
        n_frames = int(fs * seconds) + 20
        t = np.arange(n_frames, dtype=float) / fs
        v0 = 200.0  # mm/s along 3-4-5 diagonal
        xy = np.column_stack([0.6 * v0 * t, 0.8 * v0 * t])

        pts_flat, res = _make_mouse_cluster(xy, z_mm=np.zeros(n_frames))
        out_flat = gkin.compute_speed_slope(
            pts_flat, res, fs=fs, start_1based=1, length_to_mm=1.0, seconds=150, epoch_sec=10.0
        )
        self.assertEqual(out_flat['status'], 'VALID')
        self.assertIsNone(out_flat['reason'])
        self.assertEqual(out_flat['valid_epochs'], 15)
        self.assertEqual(out_flat['total_epochs'], 15)
        self.assertAlmostEqual(out_flat['speed_0_mm_s'], v0, delta=0.1)
        self.assertAlmostEqual(out_flat['mean_speed_mm_s'], v0, delta=0.1)
        self.assertAlmostEqual(out_flat['total_path_mm'], v0 * (150.0 - 1.0 / fs), delta=1.0)
        self.assertAlmostEqual(out_flat['slope_speed_pct_min'], 0.0, delta=0.05)
        self.assertAlmostEqual(out_flat['theilsen_speed_pct_min'], 0.0, delta=0.05)
        self.assertAlmostEqual(out_flat['slope_speed_mm_s_min'], 0.0, delta=0.05)

        # Massive Z-axis oscillation must not affect horizontal XY speed or slope.
        z_wild = 500.0 * np.sin(2.0 * np.pi * 2.0 * t) + 120.0 * t
        pts_z, res_z = _make_mouse_cluster(xy, z_mm=z_wild)
        out_z = gkin.compute_speed_slope(
            pts_z, res_z, fs=fs, start_1based=1, length_to_mm=1.0, seconds=150, epoch_sec=10.0
        )
        self.assertAlmostEqual(out_z['slope_speed_pct_min'], out_flat['slope_speed_pct_min'], places=10)
        self.assertAlmostEqual(out_z['mean_speed_mm_s'], out_flat['mean_speed_mm_s'], places=10)
        self.assertAlmostEqual(out_z['total_path_mm'], out_flat['total_path_mm'], places=10)

        # Meter input scaled with length_to_mm=1000.0 must match mm input.
        out_m = gkin.compute_speed_slope(
            pts_flat / 1000.0, res, fs=fs, start_1based=1, length_to_mm=1000.0, seconds=150, epoch_sec=10.0
        )
        self.assertAlmostEqual(out_m['slope_speed_pct_min'], out_flat['slope_speed_pct_min'], places=10)
        self.assertAlmostEqual(out_m['speed_0_mm_s'], out_flat['speed_0_mm_s'], places=10)

    def test_linearly_decelerating_minus_20_pct_per_min(self):
        # Baseline speed_0 is median of first 30 s epochs (center t = 15 s = 0.25 min).
        # Let v(t) = v_ref * (1 - 0.20 * (t/60 - 0.25)) = v_ref * (1.05 - 0.20 * t/60).
        # Integrating from 0 to t gives s(t) = v_ref * (1.05*t - 0.10*t^2/60).
        v_ref = 250.0  # mm/s at t = 15 s
        for fs in (100.0, 200.0):
            n_frames = int(fs * 150) + 50
            t = np.arange(n_frames, dtype=float) / fs
            s = v_ref * (1.05 * t - 0.10 * (t ** 2) / 60.0)
            xy = np.column_stack([0.8 * s, 0.6 * s])
            pts, res = _make_mouse_cluster(xy)

            out = gkin.compute_speed_slope(
                pts, res, fs=fs, start_1based=1, length_to_mm=1.0, seconds=150, epoch_sec=10.0
            )
            self.assertEqual(out['status'], 'VALID')
            self.assertEqual(out['valid_epochs'], 15)
            self.assertAlmostEqual(out['speed_0_mm_s'], v_ref, delta=0.5)
            self.assertLessEqual(abs(out['slope_speed_pct_min'] - (-20.0)), 0.5)
            self.assertLessEqual(abs(out['theilsen_speed_pct_min'] - (-20.0)), 0.5)
            self.assertLessEqual(abs(out['slope_speed_mm_s_min'] - (-0.20 * v_ref)), 1.0)

            # 5 s epoch sensitivity also recovers -20%/min.
            out_5s = gkin.compute_speed_slope(
                pts, res, fs=fs, start_1based=1, length_to_mm=1.0, seconds=150, epoch_sec=5.0
            )
            self.assertEqual(out_5s['valid_epochs'], 30)
            self.assertLessEqual(abs(out_5s['slope_speed_pct_min'] - (-20.0)), 0.5)

    def test_invalid_residual_nan_and_zero_baseline_unavailable(self):
        fs = 100.0
        n_frames = int(fs * 150) + 10
        t = np.arange(n_frames, dtype=float) / fs
        xy = np.column_stack([150.0 * t, np.zeros_like(t)])
        pts, res = _make_mouse_cluster(xy)

        # Negative residual inside window -> KINEMATICS_UNAVAILABLE.
        res_bad = res.copy()
        res_bad[5000, 1] = -1.0
        out_bad = gkin.compute_speed_slope(
            pts, res_bad, fs=fs, start_1based=1, length_to_mm=1.0, seconds=150, epoch_sec=10.0
        )
        self.assertEqual(out_bad['status'], 'KINEMATICS_UNAVAILABLE')
        self.assertEqual(out_bad['reason'], 'INVALID_MOUSE_MARKER_IN_WINDOW')
        self.assertEqual(out_bad['valid_epochs'], 0)
        self.assertEqual(out_bad['total_epochs'], 15)
        self.assertIsNone(out_bad['slope_speed_pct_min'])
        self.assertEqual(out_bad['epochs'], [])

        # NaN coordinate inside window -> KINEMATICS_UNAVAILABLE.
        pts_nan = pts.copy()
        pts_nan[100, 0, 0] = np.nan
        out_nan = gkin.compute_speed_slope(
            pts_nan, res, fs=fs, start_1based=1, length_to_mm=1.0, seconds=150, epoch_sec=10.0
        )
        self.assertEqual(out_nan['status'], 'KINEMATICS_UNAVAILABLE')

        # Zero motion -> NONPOSITIVE_SPEED_BASELINE.
        pts_zero, res_zero = _make_mouse_cluster(np.zeros((n_frames, 2), dtype=float))
        out_zero = gkin.compute_speed_slope(
            pts_zero, res_zero, fs=fs, start_1based=1, length_to_mm=1.0, seconds=150, epoch_sec=10.0
        )
        self.assertEqual(out_zero['status'], 'KINEMATICS_UNAVAILABLE')
        self.assertEqual(out_zero['reason'], 'NONPOSITIVE_SPEED_BASELINE')

    def test_read_c3d_mouse_points_vicon_cortex_and_unit_check(self):
        fs = 100.0
        n_frames = int(fs * 20) + 5
        t = np.arange(n_frames, dtype=float) / fs
        v0 = 180.0
        xy_mm = np.column_stack([v0 * t, np.zeros_like(t)])
        pts_mm, _ = _make_mouse_cluster(xy_mm)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) Vicon C3D in cm with MOS1/MOS2/MOS3 prefixed labels plus distractor marker.
            vicon_path = Path(tmpdir) / 'syn_vicon.c3d'
            c = ezc3d.c3d()
            c['parameters']['POINT']['RATE']['value'] = [fs]
            c['parameters']['POINT']['UNITS']['value'] = ['cm']
            c['parameters']['POINT']['LABELS']['value'] = ['Aux1', 'Sub:MOS1', 'Sub:MOS2', 'Sub:MOS3']
            arr = np.zeros((4, 4, n_frames), dtype=float)
            arr[:3, 1:4, :] = (pts_mm / 10.0).transpose(2, 1, 0)
            arr[3, :, :] = 1.0
            c['data']['points'] = arr
            c.write(str(vicon_path))

            read_v = gkin.read_c3d_mouse_points(vicon_path, system='Vicon')
            self.assertEqual(read_v['unit'], 'cm')
            self.assertEqual(read_v['length_to_mm'], 10.0)
            self.assertEqual(read_v['mouse_indices'], [1, 2, 3])
            self.assertEqual(read_v['labels'], ['Sub:MOS1', 'Sub:MOS2', 'Sub:MOS3'])
            self.assertEqual(read_v['points'].shape, (n_frames, 3, 3))
            self.assertEqual(read_v['residuals'].shape, (n_frames, 3))

            slope_v = gkin.compute_speed_slope(
                read_v['points'], read_v['residuals'], read_v['fs'],
                start_1based=1, length_to_mm=read_v['length_to_mm'], seconds=20, epoch_sec=5.0,
            )
            self.assertEqual(slope_v['status'], 'VALID')
            self.assertAlmostEqual(slope_v['mean_speed_mm_s'], v0, delta=0.5)

            # 2) Unsupported point unit must raise UNSUPPORTED_POINT_UNIT.
            bad_unit_path = Path(tmpdir) / 'syn_bad_unit.c3d'
            c_bad = ezc3d.c3d()
            c_bad['parameters']['POINT']['RATE']['value'] = [fs]
            c_bad['parameters']['POINT']['UNITS']['value'] = ['inch']
            c_bad['parameters']['POINT']['LABELS']['value'] = ['M1', 'M2', 'M3']
            arr_b = np.zeros((4, 3, 10), dtype=float)
            arr_b[3] = 1.0
            c_bad['data']['points'] = arr_b
            c_bad.write(str(bad_unit_path))

            with self.assertRaisesRegex(ValueError, 'UNSUPPORTED_POINT_UNIT'):
                gkin.read_c3d_mouse_points(bad_unit_path, system='Cortex')


class TestPairedContrastStats(unittest.TestCase):
    @staticmethod
    def _bruteforce_sign_flip_p(d: np.ndarray) -> float:
        obs = abs(float(np.mean(d)))
        total = 0
        extreme = 0
        for signs in itertools.product((-1.0, 1.0), repeat=len(d)):
            total += 1
            if abs(float(np.mean(np.asarray(signs) * d))) >= obs - 1e-12:
                extreme += 1
        return extreme / total

    def test_exact_2n_permutation_vs_bruteforce_and_direction_contract(self):
        b = np.array([-4.0, -2.0, -5.0, -1.0, -3.5, -2.5])
        c = np.array([-8.0, -6.0, -7.0, -5.0, -3.5, -9.5])
        d = b - c  # [4, 4, 2, 4, 0, 7] -> 5 positive, 0 negative, 1 tie
        sids = [f'SYN0{i + 1}' for i in range(len(b))]

        res_hi = gstats.paired_contrast_stats(
            b, c, direction='higher_better', family_size=18, subject_ids=sids
        )
        p_oracle = self._bruteforce_sign_flip_p(d)

        self.assertEqual(res_hi['status'], 'ESTIMATED')
        self.assertEqual(res_hi['n'], 6)
        self.assertEqual(res_hi['p_method'], 'exact_2n')
        self.assertAlmostEqual(res_hi['mean_diff'], float(np.mean(d)), places=12)
        self.assertAlmostEqual(res_hi['sd_diff'], float(np.std(d, ddof=1)), places=12)
        self.assertAlmostEqual(res_hi['median_diff'], float(np.median(d)), places=12)
        self.assertAlmostEqual(res_hi['q1_diff'], float(np.percentile(d, 25)), places=12)
        self.assertAlmostEqual(res_hi['q3_diff'], float(np.percentile(d, 75)), places=12)
        self.assertAlmostEqual(res_hi['min_diff'], 0.0, places=12)
        self.assertAlmostEqual(res_hi['max_diff'], 7.0, places=12)
        self.assertAlmostEqual(res_hi['paired_dz'], float(np.mean(d) / np.std(d, ddof=1)), places=12)
        self.assertAlmostEqual(res_hi['p'], p_oracle, places=12)
        self.assertAlmostEqual(res_hi['p_bonferroni'], min(1.0, p_oracle * 18), places=12)
        self.assertEqual(res_hi['family_size'], 18)
        self.assertEqual(res_hi['n_favorable'], 5)
        self.assertEqual(res_hi['n_unfavorable'], 0)
        self.assertEqual(res_hi['n_tied'], 1)
        self.assertAlmostEqual(res_hi['favorable_fraction'], 5.0 / 6.0, places=12)

        # Verify t(n-1) 95% CI manually.
        se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        half = float(stats.t.ppf(0.975, len(d) - 1) * se)
        self.assertAlmostEqual(res_hi['ci_low'], float(np.mean(d)) - half, places=12)
        self.assertAlmostEqual(res_hi['ci_high'], float(np.mean(d)) + half, places=12)

        # Swapping B and C must negate B - C differences (catches sign-flip mutation).
        res_rev = gstats.paired_contrast_stats(
            c, b, direction='higher_better', family_size=18
        )
        self.assertAlmostEqual(res_rev['mean_diff'], -res_hi['mean_diff'], places=12)
        self.assertEqual(res_rev['n_favorable'], 0)
        self.assertEqual(res_rev['n_unfavorable'], 5)

        # lower_better treats d < 0 as favorable.
        res_lo = gstats.paired_contrast_stats(
            c, b, direction='lower_better', family_size=None
        )
        self.assertEqual(res_lo['n_favorable'], 5)
        self.assertEqual(res_lo['n_unfavorable'], 0)
        self.assertIsNone(res_lo['p_bonferroni'])

        # two_sided leaves directional favorable counts None.
        res_two = gstats.paired_contrast_stats(b, c, direction='two_sided', family_size=None)
        self.assertIsNone(res_two['n_favorable'])
        self.assertIsNone(res_two['n_unfavorable'])
        self.assertEqual(res_two['n_tied'], 1)

    def test_n_lt_3_not_estimable_and_fixed_family_never_shrinks(self):
        for n in (0, 1, 2):
            b = np.arange(n, dtype=float) + 2.0
            c = np.arange(n, dtype=float)
            res = gstats.paired_contrast_stats(b, c, direction='higher_better', family_size=18)
            self.assertEqual(res['status'], 'NOT_ESTIMABLE_N_LT_3')
            self.assertEqual(res['n'], n)
            self.assertEqual(res['family_size'], 18)
            self.assertIsNone(res['p'])
            self.assertIsNone(res['p_bonferroni'])
            self.assertIsNone(res['ci_low'])
            self.assertIsNone(res['ci_high'])
            self.assertIsNone(res['paired_dz'])
            if n >= 1:
                self.assertAlmostEqual(res['mean_diff'], 2.0, places=12)
            else:
                self.assertIsNone(res['mean_diff'])

        # Strict Bonferroni x 18 verification for n = 6 all-positive non-tied (p = 2/64 = 1/32).
        b6 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        c6 = np.zeros(6)
        res6 = gstats.paired_contrast_stats(b6, c6, direction='higher_better', family_size=18)
        self.assertAlmostEqual(res6['p'], 2.0 / 64.0, places=12)
        self.assertAlmostEqual(res6['p_bonferroni'], 18.0 * (2.0 / 64.0), places=12)

    def test_loo_min_max_and_sign_flip(self):
        # Outlier-driven positive mean that flips negative when SYN01 is removed.
        b = np.array([10.0, -2.0, -2.0, -2.0])
        c = np.zeros(4)
        sids = ['SYN01', 'SYN02', 'SYN03', 'SYN04']
        res = gstats.paired_contrast_stats(b, c, direction='higher_better', family_size=18, subject_ids=sids)
        self.assertAlmostEqual(res['mean_diff'], 1.0, places=12)
        self.assertAlmostEqual(res['loo_min'], -2.0, places=12)
        self.assertAlmostEqual(res['loo_max'], 2.0, places=12)
        self.assertTrue(res['loo_sign_flip'])
        self.assertAlmostEqual(res['loo_by_subject']['SYN01'], -2.0, places=12)
        self.assertAlmostEqual(res['loo_by_subject']['SYN02'], 2.0, places=12)

        # Consistently positive differences: no sign flip.
        res_stable = gstats.paired_contrast_stats(
            [4.0, 5.0, 6.0, 7.0], [0.0, 0.0, 0.0, 0.0], direction='higher_better', family_size=18
        )
        self.assertFalse(res_stable['loo_sign_flip'])
        self.assertAlmostEqual(res_stable['loo_min'], 5.0, places=12)
        self.assertAlmostEqual(res_stable['loo_max'], 6.0, places=12)

        # All-zero differences: no sign flip, paired_dz is None, p == 1.0.
        res_zero = gstats.paired_contrast_stats([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
        self.assertFalse(res_zero['loo_sign_flip'])
        self.assertIsNone(res_zero['paired_dz'])
        self.assertAlmostEqual(res_zero['p'], 1.0, places=12)


class TestSpeedAdjustedContrast(unittest.TestCase):
    def test_fully_confounded_vs_true_residual_effect(self):
        delta_speed = np.array([2.0, 6.0, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0])

        # Case A: EMG difference is 100% explained by speed difference (true intercept = 0).
        delta_emg_confounded = 0.0 + 0.75 * delta_speed
        res_conf = gstats.speed_adjusted_contrast(delta_emg_confounded, delta_speed)
        self.assertEqual(res_conf['status'], 'ESTIMATED')
        self.assertEqual(res_conf['n'], 8)
        self.assertAlmostEqual(res_conf['intercept_adj_diff'], 0.0, places=10)
        self.assertAlmostEqual(res_conf['beta_speed'], 0.75, places=10)
        self.assertAlmostEqual(res_conf['r_squared'], 1.0, places=10)
        self.assertAlmostEqual(res_conf['intercept_p'], 1.0, places=10)

        # Case B: True residual effect (intercept = +5.0) + speed effect + orthogonal noise.
        # Construct noise orthogonal to both 1 and delta_speed so OLS recovers exact parameters.
        raw_noise = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0])
        X = np.column_stack([np.ones_like(delta_speed), delta_speed])
        orth_noise = raw_noise - X @ np.linalg.lstsq(X, raw_noise, rcond=None)[0]
        delta_emg_true = 5.0 + 0.75 * delta_speed + 0.5 * orth_noise

        res_true = gstats.speed_adjusted_contrast(delta_emg_true, delta_speed)
        self.assertEqual(res_true['status'], 'ESTIMATED')
        self.assertAlmostEqual(res_true['intercept_adj_diff'], 5.0, places=10)
        self.assertAlmostEqual(res_true['beta_speed'], 0.75, places=10)

        # Cross-check against scipy.stats.linregress oracle.
        lin = stats.linregress(delta_speed, delta_emg_true)
        self.assertAlmostEqual(res_true['intercept_adj_diff'], lin.intercept, places=10)
        self.assertAlmostEqual(res_true['intercept_se'], lin.intercept_stderr, places=10)
        self.assertAlmostEqual(res_true['beta_speed'], lin.slope, places=10)
        self.assertAlmostEqual(res_true['beta_speed_se'], lin.stderr, places=10)
        self.assertAlmostEqual(res_true['beta_speed_p'], lin.pvalue, places=10)
        self.assertAlmostEqual(res_true['r_squared'], lin.rvalue ** 2, places=10)
        self.assertLess(res_true['intercept_p'], 1e-4)

    def test_not_estimable_conditions(self):
        # n = 3 < 4
        res_small = gstats.speed_adjusted_contrast([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
        self.assertEqual(res_small['status'], 'NOT_ESTIMABLE')
        self.assertIsNone(res_small['intercept_adj_diff'])

        # Zero speed variance
        res_const = gstats.speed_adjusted_contrast([1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0])
        self.assertEqual(res_const['status'], 'NOT_ESTIMABLE')
        self.assertIsNone(res_const['beta_speed'])


class TestRunAllContrastsAndSensitivities(unittest.TestCase):
    def _build_synthetic_cohort(self):
        rng = np.random.default_rng(20261211)
        subjects = (
            [(f'SYN_V{i:02d}', 'Vicon') for i in range(1, 9)]
            + [(f'SYN_C{i:02d}', 'Cortex') for i in range(1, 5)]
        )
        conditions = ('B', 'I', 'DA', 'HS')
        all_muscles = gstats.PRIMARY_MUSCLES + gstats.SECONDARY_MUSCLES
        variants = ('primary_10s_notched', 'sens_10s_unnotched', 'sens_5s_notched')

        # Build kinematics_df (10s valid for all except SYN_V08 condition HS unavailable, plus 5s rows).
        kin_rows = []
        speed_lookup: dict[tuple[str, str], float] = {}
        for s_idx, (subj, sys_name) in enumerate(subjects):
            # Vary B - C speed difference across subjects so speed_adjusted OLS is well-conditioned.
            delta_b_speed = 2.0 + 0.5 * s_idx
            for cond in conditions:
                base_speed = -5.0 + 1.5 * s_idx + (delta_b_speed if cond == 'B' else 0.0)
                if subj == 'SYN_V08' and cond == 'HS':
                    kin_rows.append(
                        dict(
                            subject=subj, system=sys_name, condition=cond,
                            status='KINEMATICS_UNAVAILABLE', epoch_sec=10.0,
                            slope_speed_pct_min=np.nan,
                        )
                    )
                else:
                    speed_lookup[(subj, cond)] = base_speed
                    kin_rows.append(
                        dict(
                            subject=subj, system=sys_name, condition=cond,
                            status='VALID', epoch_sec=10.0,
                            slope_speed_pct_min=base_speed,
                        )
                    )
                # Extra 5 s row that must be ignored by 10 s speed_contrasts and speed_adjusted.
                kin_rows.append(
                    dict(
                        subject=subj, system=sys_name, condition=cond,
                        status='VALID', epoch_sec=5.0,
                        slope_speed_pct_min=base_speed + 999.0,
                    )
                )
        kinematics_df = pd.DataFrame(kin_rows)

        # Build Cortex metadata with known monotone order trend and flags.
        cortex_rows = []
        order_map: dict[tuple[str, str], int] = {}
        rest_map: dict[tuple[str, str], float] = {}
        for c_idx, (subj, sys_name) in enumerate(subjects):
            if sys_name != 'Cortex':
                continue
            for o_idx, cond in enumerate(conditions):
                order_idx = o_idx + 1
                rest_s = 120.0 * o_idx if o_idx > 0 else np.nan
                if subj == 'SYN_C04' and cond == 'HS':
                    rest_s = 30.0  # short rest
                order_map[(subj, cond)] = order_idx
                rest_map[(subj, cond)] = rest_s
                cortex_rows.append(
                    dict(
                        subject=subj,
                        condition=cond,
                        condition_order_index=order_idx,
                        rest_before_s=rest_s,
                        has_extra_retake_subject=(subj == 'SYN_C03'),
                        short_rest_flag=(subj == 'SYN_C04' and cond == 'HS'),
                    )
                )
        cortex_meta_df = pd.DataFrame(cortex_rows)

        # Build channel_df with planted effects and edge cases.
        chan_rows = []
        for s_idx, (subj, sys_name) in enumerate(subjects):
            for cond in conditions:
                spd = speed_lookup.get((subj, cond), 0.0)
                for m_idx, muscle in enumerate(all_muscles):
                    for variant in variants:
                        # Plant insufficient support on Extensor Indicis condition HS for 10/12 subjects
                        # leaving only n = 2 paired subjects -> NOT_ESTIMABLE_N_LT_3.
                        if (
                            muscle == 'Extensor Indicis'
                            and cond == 'HS'
                            and s_idx >= 2
                        ):
                            chan_rows.append(
                                dict(
                                    subject=subj, system=sys_name, condition=cond,
                                    muscle=muscle, variant=variant,
                                    status='INSUFFICIENT_CLEAN_SUPPORT',
                                    slope_mdf_pct_min=np.nan, slope_rms_pct_min=np.nan,
                                    slope_mnf_pct_min=np.nan,
                                    theilsen_mdf_pct_min=np.nan, theilsen_rms_pct_min=np.nan,
                                    jasa_fatigue_index=np.nan, jasa_quadrant=None,
                                    low_snr_flag=False,
                                )
                            )
                            continue

                        # Plant clean linear relationship for ECU across all 12 subjects:
                        # MDF_B - MDF_I = +4.0 + 0.5 * (speed_B - speed_I)
                        # RMS_B - RMS_I = -6.0 - 0.25 * (speed_B - speed_I)
                        if muscle == 'Extensor Carpi Ulnaris':
                            cond_shift_mdf = 4.0 if cond == 'B' else 0.0
                            cond_shift_rms = -6.0 if cond == 'B' else 0.0
                            mdf = -10.0 + cond_shift_mdf + 0.5 * spd
                            rms = 12.0 + cond_shift_rms - 0.25 * spd
                        elif muscle == 'Extensor Carpi Radialis':
                            cond_shift_mdf = 4.0 if cond == 'B' else 0.0
                            cond_shift_rms = -6.0 if cond == 'B' else 0.0
                            mdf = -10.0 + cond_shift_mdf + 0.5 * spd
                            rms = 12.0 + cond_shift_rms - 0.25 * spd
                            if sys_name == 'Cortex':
                                # Add clean positive order effect on Cortex for testing cortex_order_summary.
                                mdf = -15.0 + 2.0 * order_map[(subj, cond)]
                                rms = 18.0 - 1.5 * order_map[(subj, cond)]
                        else:
                            noise = float(rng.normal(0.0, 0.5))
                            mdf = -8.0 + (2.5 if cond == 'B' else 0.0) + 0.1 * m_idx + noise
                            rms = 10.0 + (-3.0 if cond == 'B' else 0.0) + 0.1 * m_idx - noise

                        if variant == 'sens_10s_unnotched':
                            mdf *= 0.8
                        elif variant == 'sens_5s_notched':
                            mdf += 0.2

                        mnf = mdf * 0.9
                        ts_mdf = mdf + 0.1
                        ts_rms = rms - 0.1
                        jasa_idx = rms - mdf
                        if rms > 0 and mdf < 0:
                            quad = 'Fatigue'
                        elif rms > 0 and mdf >= 0:
                            quad = 'Force_Increase'
                        elif rms <= 0 and mdf >= 0:
                            quad = 'Force_Decrease'
                        else:
                            quad = 'Recovery'

                        low_snr = (subj in ('SYN_V07', 'SYN_V08') and muscle == 'Flexor Carpi Radialis')

                        chan_rows.append(
                            dict(
                                subject=subj, system=sys_name, condition=cond,
                                muscle=muscle, variant=variant, status='VALID',
                                slope_mdf_pct_min=float(mdf),
                                slope_rms_pct_min=float(rms),
                                slope_mnf_pct_min=float(mnf),
                                theilsen_mdf_pct_min=float(ts_mdf),
                                theilsen_rms_pct_min=float(ts_rms),
                                jasa_fatigue_index=float(jasa_idx),
                                jasa_quadrant=quad,
                                low_snr_flag=bool(low_snr),
                            )
                        )
        channel_df = pd.DataFrame(chan_rows)
        return channel_df, kinematics_df, cortex_meta_df

    def test_end_to_end_pipeline_with_kinematics_and_cortex_meta(self):
        channel_df, kinematics_df, cortex_meta_df = self._build_synthetic_cohort()
        out = gstats.run_all_contrasts_and_sensitivities(
            channel_df, kinematics_df=kinematics_df, cortex_meta_df=cortex_meta_df
        )

        expected_keys = {
            'primary_f1_mdf', 'primary_f2_rms', 'secondary_proximal',
            'secondary_metrics', 'jasa_quadrant_counts', 'speed_contrasts',
            'sensitivities', 'cortex_order_summary',
        }
        self.assertEqual(set(out.keys()), expected_keys)

        # 1) Primary F1 MDF: 18 rows, fixed family_size=18 never shrinks even when EI B-HS has n=2.
        f1 = out['primary_f1_mdf']
        self.assertEqual(len(f1), 18)
        self.assertTrue((f1['family_size'] == 18).all())
        self.assertTrue((f1['direction'] == 'higher_better').all())
        ei_hs = f1[(f1['muscle'] == 'Extensor Indicis') & (f1['contrast'] == 'B-HS')].iloc[0]
        self.assertEqual(ei_hs['status'], 'NOT_ESTIMABLE_N_LT_3')
        self.assertEqual(ei_hs['n'], 2)
        self.assertEqual(ei_hs['family_size'], 18)
        self.assertTrue(pd.isna(ei_hs['p_bonferroni']))

        # Check LOO json parses cleanly on estimated rows.
        ecr_bi = f1[(f1['muscle'] == 'Extensor Carpi Radialis') & (f1['contrast'] == 'B-I')].iloc[0]
        self.assertEqual(ecr_bi['status'], 'ESTIMATED')
        self.assertEqual(ecr_bi['n'], 12)
        loo_dict = json.loads(ecr_bi['loo_by_subject_json'])
        self.assertEqual(len(loo_dict), 12)

        # 2) Primary F2 RMS: 18 rows, fixed family_size=18, lower_better.
        f2 = out['primary_f2_rms']
        self.assertEqual(len(f2), 18)
        self.assertTrue((f2['family_size'] == 18).all())
        self.assertTrue((f2['direction'] == 'lower_better').all())

        # 3) Secondary proximal (2 muscles * 3 contrasts * 2 metrics = 12 rows, family_size None).
        prox = out['secondary_proximal']
        self.assertEqual(len(prox), 12)
        self.assertTrue(prox['family_size'].isna().all())
        self.assertTrue(prox['p_bonferroni'].isna().all())

        # 4) Secondary metrics (6 primary * 3 contrasts * 2 metrics = 36 rows, family_size None).
        sec_m = out['secondary_metrics']
        self.assertEqual(len(sec_m), 36)
        self.assertTrue(sec_m['family_size'].isna().all())
        mnf_dirs = sec_m[sec_m['metric'] == 'slope_mnf_pct_min']['direction'].unique().tolist()
        jasa_dirs = sec_m[sec_m['metric'] == 'jasa_fatigue_index']['direction'].unique().tolist()
        self.assertEqual(mnf_dirs, ['higher_better'])
        self.assertEqual(jasa_dirs, ['lower_better'])

        # 5) JASA quadrant counts: proportions sum to 1.0 per (muscle, condition).
        qdf = out['jasa_quadrant_counts']
        self.assertFalse(qdf.empty)
        prop_sums = qdf.groupby(['muscle', 'condition'])['proportion'].sum()
        self.assertTrue(np.allclose(prop_sums.to_numpy(), 1.0, atol=1e-12))

        # 6) Speed contrasts: 9 rows (All, Vicon, Cortex x 3), only 10s VALID used.
        # mean(2.0 + 0.5 * s_idx for s_idx in 0..11) = 2.0 + 0.5 * 5.5 = 4.75
        sc = out['speed_contrasts']
        self.assertEqual(len(sc), 9)
        self.assertTrue((sc['direction'] == 'two_sided').all())
        all_bi = sc[(sc['system_scope'] == 'All') & (sc['contrast'] == 'B-I')].iloc[0]
        self.assertEqual(all_bi['n'], 12)
        self.assertAlmostEqual(all_bi['mean_diff'], 4.75, places=10)
        all_bhs = sc[(sc['system_scope'] == 'All') & (sc['contrast'] == 'B-HS')].iloc[0]
        self.assertEqual(all_bhs['n'], 11)  # SYN_V08 HS was KINEMATICS_UNAVAILABLE

        # 7) Sensitivities: 8 sensitivities * 36 rows = 288 rows.
        sens = out['sensitivities']
        expected_sens = {
            'system_vicon', 'system_cortex', 'unnotched', 'theilsen',
            'epoch_5s', 'exclude_low_snr', 'speed_adjusted',
            'exclude_retake_or_short_rest',
        }
        self.assertEqual(set(sens['sensitivity'].unique()), expected_sens)
        self.assertEqual(len(sens), 8 * 36)

        # Verify speed_adjusted recovers exact planted ECU intercept (+4.0 MDF, -6.0 RMS) & beta_speed.
        ecu_spd_mdf = sens[
            (sens['sensitivity'] == 'speed_adjusted')
            & (sens['muscle'] == 'Extensor Carpi Ulnaris')
            & (sens['contrast'] == 'B-I')
            & (sens['metric'] == 'MDF')
        ].iloc[0]
        self.assertEqual(ecu_spd_mdf['status'], 'ESTIMATED')
        self.assertEqual(ecu_spd_mdf['n'], 12)
        self.assertAlmostEqual(ecu_spd_mdf['intercept_adj_diff'], 4.0, places=10)
        self.assertAlmostEqual(ecu_spd_mdf['beta_speed'], 0.5, places=10)
        ecu_spd_rms = sens[
            (sens['sensitivity'] == 'speed_adjusted')
            & (sens['muscle'] == 'Extensor Carpi Ulnaris')
            & (sens['contrast'] == 'B-I')
            & (sens['metric'] == 'RMS')
        ].iloc[0]
        self.assertAlmostEqual(ecu_spd_rms['intercept_adj_diff'], -6.0, places=10)
        self.assertAlmostEqual(ecu_spd_rms['beta_speed'], -0.25, places=10)

        # Verify exclude_low_snr dropped exactly 2 subjects on FCR (12 -> 10).
        fcr_low = sens[
            (sens['sensitivity'] == 'exclude_low_snr')
            & (sens['muscle'] == 'Flexor Carpi Radialis')
            & (sens['contrast'] == 'B-I')
            & (sens['metric'] == 'MDF')
        ].iloc[0]
        self.assertEqual(fcr_low['n'], 10)

        # Verify exclude_retake_or_short_rest dropped SYN_C03 everywhere (12 -> 11 on B-I)
        # and also SYN_C04 on HS (12 -> 10 on B-HS).
        fcr_retake_bi = sens[
            (sens['sensitivity'] == 'exclude_retake_or_short_rest')
            & (sens['muscle'] == 'Flexor Carpi Radialis')
            & (sens['contrast'] == 'B-I')
            & (sens['metric'] == 'MDF')
        ].iloc[0]
        fcr_retake_bhs = sens[
            (sens['sensitivity'] == 'exclude_retake_or_short_rest')
            & (sens['muscle'] == 'Flexor Carpi Radialis')
            & (sens['contrast'] == 'B-HS')
            & (sens['metric'] == 'MDF')
        ].iloc[0]
        self.assertEqual(fcr_retake_bi['n'], 11)
        self.assertEqual(fcr_retake_bhs['n'], 10)

        # Verify system stratification counts.
        vicon_ecr = sens[
            (sens['sensitivity'] == 'system_vicon')
            & (sens['muscle'] == 'Extensor Carpi Radialis')
            & (sens['contrast'] == 'B-I')
            & (sens['metric'] == 'MDF')
        ].iloc[0]
        cortex_ecr = sens[
            (sens['sensitivity'] == 'system_cortex')
            & (sens['muscle'] == 'Extensor Carpi Radialis')
            & (sens['contrast'] == 'B-I')
            & (sens['metric'] == 'MDF')
        ].iloc[0]
        self.assertEqual(vicon_ecr['n'], 8)
        self.assertEqual(cortex_ecr['n'], 4)

        # 8) Cortex order summary: 6 muscles * 2 predictors * 2 metrics = 24 rows.
        cord = out['cortex_order_summary']
        self.assertEqual(len(cord), 24)
        ecr_ord_mdf = cord[
            (cord['muscle'] == 'Extensor Carpi Radialis')
            & (cord['predictor'] == 'condition_order_index')
            & (cord['metric'] == 'slope_mdf_pct_min')
        ].iloc[0]
        self.assertEqual(ecr_ord_mdf['status'], 'ESTIMATED')
        self.assertEqual(ecr_ord_mdf['n'], 16)
        self.assertAlmostEqual(ecr_ord_mdf['ols_slope'], 2.0, places=10)
        self.assertAlmostEqual(ecr_ord_mdf['spearman_rho'], 1.0, places=10)

    def test_optional_inputs_none_behavior(self):
        channel_df, _, _ = self._build_synthetic_cohort()
        out = gstats.run_all_contrasts_and_sensitivities(
            channel_df, kinematics_df=None, cortex_meta_df=None
        )
        self.assertTrue(out['speed_contrasts'].empty)
        self.assertTrue(out['cortex_order_summary'].empty)
        self.assertIn('spearman_rho', out['cortex_order_summary'].columns)
        self.assertIn('ols_slope', out['cortex_order_summary'].columns)
        # Without cortex_meta_df, 7 sensitivities * 36 rows = 252 rows.
        self.assertEqual(len(out['sensitivities']), 7 * 36)
        self.assertNotIn('exclude_retake_or_short_rest', set(out['sensitivities']['sensitivity']))
        spd_sens = out['sensitivities'][out['sensitivities']['sensitivity'] == 'speed_adjusted']
        self.assertTrue((spd_sens['status'] == 'NOT_ESTIMABLE').all())


if __name__ == '__main__':
    unittest.main()
