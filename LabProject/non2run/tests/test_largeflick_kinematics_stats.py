"""Pure-synthetic unit tests for LargeFlick 20 s biostatistics and reporting modules.

Covers known analytic answers and mutation-killing assertions (`M4`, `M5`, `M6`, `M7`):
- Unique trial-key validation, positive integer `capture_trial` normalization, duplicate
  rejection, and cross-system subject isolation.
- Unbalanced repeat-trial equal-weight condition averaging (no trial summing, no
  trial-number cross-condition pairing).
- `B - C` sign convention (`M4`), exact `2^n` sign-flip permutation, and non-shrinking
  fixed Bonferroni family sizes (`M5`) even when sibling muscles/contrasts are unestimable.
- Cross-channel gain cancellation (`< 1e-12`) in `F3` wrist stabilization balances (`M6`)
  and joint same-trial muscle validity enforcement.
- Speed-accuracy / speed-EMG trade-off synthetic counterexample (`M7a`) where slowing down
  induces raw `Delta log2_RMS < 0` while analytic OLS recovers `alpha(Delta speed = 0) = 0`.
- Trial-level `FE + within-subject centering + condition indicators + dynamic speed + CR1 /
  t(G-1)` recovery under between-subject Simpson's paradox + speed confounding + arbitrary
  subject-specific electrode gains (`M7b`), small-cluster `G < 6` gating, VIF gating, and
  independent matrix-projection CR1 oracle check.
- Full statistical suite and 6-figure (`PNG` + `SVG`) + Traditional Chinese `REPORT.md` /
  `REPORT.html` smoke test with zero `UserWarning` and full local HTML link resolution.
"""
from __future__ import annotations

from html.parser import HTMLParser
import math
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
from scipy import stats

_REPO_NON2RUN = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _REPO_NON2RUN / 'tools'
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import largeflick_report as lf_report  # noqa: E402
import largeflick_stats as lf_stats  # noqa: E402


SYNTHETIC_SUBJECTS: tuple[tuple[str, str], ...] = (
    ('SYN_V01', 'Vicon'),
    ('SYN_V02', 'Vicon'),
    ('SYN_V03', 'Vicon'),
    ('SYN_V04', 'Vicon'),
    ('SYN_V05', 'Vicon'),
    ('SYN_V06', 'Vicon'),
    ('SYN_V07', 'Vicon'),
    ('SYN_V08', 'Vicon'),
    ('SYN_C01', 'Cortex'),
    ('SYN_C02', 'Cortex'),
    ('SYN_C03', 'Cortex'),
    ('SYN_C04', 'Cortex'),
)


def _build_synthetic_cohort(seed: int = 20261211) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct a pure-synthetic 12-subject (8 Vicon + 4 Cortex) LargeFlick dataset."""
    rng = np.random.default_rng(seed)
    trial_rows: list[dict[str, object]] = []
    chan_rows: list[dict[str, object]] = []
    phase_rows: list[dict[str, object]] = []
    cortex_order_rows: list[dict[str, object]] = []

    cond_speed_shift = {'B': 4.0, 'I': 0.0, 'DA': -3.0, 'HS': 1.5}
    cond_acc_shift = {'B': 3.2, 'I': 0.4, 'DA': -0.8, 'HS': -1.6}
    cond_emg_log2 = {'B': -0.22, 'I': -0.04, 'DA': 0.08, 'HS': 0.14}

    for s_idx, (subj, sys_name) in enumerate(SYNTHETIC_SUBJECTS):
        subj_gain = 1.5 + 0.45 * s_idx
        base_speed = 310.0 + 14.0 * s_idx
        base_score = 78000.0 + 1800.0 * s_idx
        base_acc = 86.0 + 0.55 * s_idx

        for c_idx, cond in enumerate(lf_stats.CONDITIONS):
            if sys_name == 'Cortex':
                washout = 42.0 if (subj == 'SYN_C02' and cond == 'DA') else (95.0 + 15.0 * c_idx)
                cortex_order_rows.append(
                    dict(
                        subject=subj,
                        condition=cond,
                        planned_order=c_idx + 1,
                        actual_order=c_idx + 1,
                        washout_sec=washout,
                        short_washout_flag=bool(washout < 60.0),
                        has_extra_retake_subject=bool(subj == 'SYN_C04'),
                    )
                )

            for tr in (1, 2, 3):
                spd_noise = float(rng.normal(0.0, 9.0))
                mean_spd = base_speed + cond_speed_shift[cond] + spd_noise
                p95_spd = 2.45 * mean_spd + float(rng.normal(0.0, 14.0))
                ls50 = float(np.clip(0.38 - 0.00035 * (mean_spd - 300.0) + rng.normal(0.0, 0.015), 0.10, 0.75))
                acc = float(np.clip(base_acc + cond_acc_shift[cond] + 0.02 * spd_noise + rng.normal(0.0, 0.9), 60.0, 99.5))
                hits = int(round(36 + 0.25 * (acc - 85.0) + 0.015 * (mean_spd - 310.0)))
                score = float(base_score + 420.0 * (acc - 86.0) + 25.0 * spd_noise + rng.normal(0.0, 450.0))

                trial_rows.append(
                    dict(
                        subject=subj,
                        system=sys_name,
                        task='LargeFlick',
                        condition=cond,
                        capture_trial=tr,
                        kinematics_status='VALID',
                        Score=score,
                        accuracy=acc,
                        hittcount=float(hits),
                        mean_speed_mm_s=mean_spd,
                        peak_speed_p95_mm_s=p95_spd,
                        low_speed_fraction_50=ls50,
                        low_speed_fraction_25=float(np.clip(ls50 * 0.62, 0.05, 0.65)),
                        low_speed_fraction_100=float(np.clip(ls50 * 1.32, 0.15, 0.90)),
                        low_speed_fraction_150=float(np.clip(ls50 * 1.55, 0.20, 0.95)),
                    )
                )

                for m_idx, muscle in enumerate(lf_stats.ALL_MUSCLES):
                    is_prox = muscle in lf_stats.SECONDARY_MUSCLES
                    m_base = (4.2 if is_prox else (28.0 + 6.0 * m_idx)) * subj_gain
                    log2_mod = cond_emg_log2[cond] * (0.25 if is_prox else (1.0 - 0.06 * m_idx))
                    rms_primary = float(
                        m_base * (2.0 ** (log2_mod + 0.003 * spd_noise + float(rng.normal(0.0, 0.05))))
                    )
                    p50_env = rms_primary * float(0.68 + rng.uniform(-0.03, 0.03))
                    p90_env = rms_primary * float(1.62 + rng.uniform(-0.05, 0.05))
                    p95_env = rms_primary * float(1.95 + (0.08 if cond != 'B' else -0.04) + rng.uniform(-0.04, 0.04))
                    low_snr = bool(is_prox and (tr != 1 or s_idx % 2 == 0)) or bool(
                        not is_prox and s_idx == 10 and m_idx == 5 and tr == 3
                    )

                    for variant, v_mult in (('primary_notched', 1.0), ('sens_unnotched', 1.035)):
                        rms_v = rms_primary * v_mult
                        p95_v = p95_env * v_mult
                        p90_v = p90_env * v_mult
                        p50_v = p50_env * v_mult
                        mav_v = rms_v * 0.795
                        chan_rows.append(
                            dict(
                                subject=subj,
                                system=sys_name,
                                task='LargeFlick',
                                condition=cond,
                                capture_trial=tr,
                                muscle=muscle,
                                variant=variant,
                                status='VALID',
                                low_snr_flag=low_snr,
                                rms_uv=rms_v,
                                mav_uv=mav_v,
                                iemg_uv_s=20.0 * mav_v,
                                p95_env_uv=p95_v,
                                p90_env_uv=p90_v,
                                p50_env_uv=p50_v,
                                burst_tonic_ratio=p95_v / p50_v,
                            )
                        )

                    if sys_name == 'Vicon' and not is_prox:
                        flick_rms = rms_primary * (1.32 if cond != 'B' else 1.24)
                        settle_rms = rms_primary * (0.78 if cond != 'B' else 0.74)
                        phase_rows.append(
                            dict(
                                subject=subj,
                                system='Vicon',
                                task='LargeFlick',
                                condition=cond,
                                capture_trial=tr,
                                muscle=muscle,
                                status='VALID',
                                flick_rms_uv=flick_rms,
                                settle_rms_uv=settle_rms,
                                log2_flick_to_settle=float(np.log2(flick_rms / settle_rms)),
                            )
                        )

    return (
        pd.DataFrame(chan_rows),
        pd.DataFrame(trial_rows),
        pd.DataFrame(phase_rows),
        pd.DataFrame(cortex_order_rows),
    )


class _HtmlLinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.attrs_found: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for k, v in attrs:
            if k in ('src', 'href') and v is not None:
                self.attrs_found.append(v)


class TestLargeFlickKinematicsStats(unittest.TestCase):
    """Pure-synthetic known-answer and mutation-killing tests for LargeFlick biostatistics."""

    def test_01_validate_unique_trial_keys_normalizes_and_rejects_duplicates(self) -> None:
        df = pd.DataFrame(
            [
                dict(subject='SYN_V01', system='Vicon', task='LargeFlick', condition='B', capture_trial='1'),
                dict(subject='SYN_V01', system='Vicon', task='LargeFlick', condition='B', capture_trial=2.0),
                dict(subject='SYN_V01', system='Vicon', task='LargeFlick', condition='HS', capture_trial=1),
            ]
        )
        cleaned = lf_stats.validate_unique_trial_keys(df)
        self.assertEqual(cleaned['capture_trial'].tolist(), [1, 2, 1])
        self.assertTrue(np.issubdtype(cleaned['capture_trial'].dtype, np.integer))

        dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_TRIAL_KEY'):
            lf_stats.validate_unique_trial_keys(dup_df)

        quarantined = lf_stats.validate_unique_trial_keys(dup_df, quarantine=True)
        self.assertEqual(len(quarantined), 2)
        self.assertNotIn(
            ('SYN_V01', 'LargeFlick', 'B', 1),
            list(
                zip(
                    quarantined['subject'],
                    quarantined['task'],
                    quarantined['condition'],
                    quarantined['capture_trial'],
                )
            ),
        )

    def test_02_validate_unique_trial_keys_rejects_bool_zero_null_and_cross_system(self) -> None:
        for bad_trial in (True, False, 0, -2, 1.5, '0', 'abc'):
            bad_df = pd.DataFrame(
                [dict(subject='SYN_V01', system='Vicon', task='LargeFlick', condition='B', capture_trial=bad_trial)]
            )
            with self.assertRaisesRegex(ValueError, 'INVALID_CAPTURE_TRIAL'):
                lf_stats.validate_unique_trial_keys(bad_df)

        null_df = pd.DataFrame(
            [dict(subject=None, system='Vicon', task='LargeFlick', condition='B', capture_trial=1)]
        )
        with self.assertRaisesRegex(ValueError, 'NULL_TRIAL_KEY'):
            lf_stats.validate_unique_trial_keys(null_df)

        cross_sys = pd.DataFrame(
            [
                dict(subject='SYN_V01', system='Vicon', task='LargeFlick', condition='B', capture_trial=1),
                dict(subject='SYN_V01', system='Cortex', task='LargeFlick', condition='HS', capture_trial=1),
            ]
        )
        with self.assertRaisesRegex(ValueError, 'SUBJECT_CROSSES_SYSTEMS'):
            lf_stats.validate_unique_trial_keys(cross_sys)

    def test_03_unbalanced_repeat_trials_equal_weight_condition_mean(self) -> None:
        """Unbalanced repeats (3 vs 2 trials, mismatched trial numbers) must equal-weight condition means."""
        # Subject 1: B has trials 1, 2, 3 -> [16, 20, 24] (mean=20); HS has trials 1, 3 -> [35, 45] (mean=40)
        # log2(20 / 40) = -1.0 exactly! (If summed: log2(60/80) = -0.415 != -1.0; if paired on 1&3: mean_B=20, but check asymmetric Subject 2!)
        # Subject 2: B has trials 1, 2, 3 -> [10, 10, 40] (mean=20); HS has trials 1, 2 -> [40, 40] (mean=40)
        # Notice for Subject 2: if paired by trial #1 & #2 only, mean_B would be 10 -> log2(10/40) = -2.0 != -1.0!
        # Subject 3: B has trials 2, 3 -> [30, 30] (mean=30); HS has trials 1, 2, 3 -> [60, 60, 60] (mean=60) -> log2(30/60) = -1.0!
        muscle = lf_stats.PRIMARY_MUSCLES[0]
        chan_rows = [
            ('SYN_V01', 'B', 1, 16.0),
            ('SYN_V01', 'B', 2, 20.0),
            ('SYN_V01', 'B', 3, 24.0),
            ('SYN_V01', 'HS', 1, 35.0),
            ('SYN_V01', 'HS', 3, 45.0),
            ('SYN_V02', 'B', 1, 10.0),
            ('SYN_V02', 'B', 2, 10.0),
            ('SYN_V02', 'B', 3, 40.0),
            ('SYN_V02', 'HS', 1, 40.0),
            ('SYN_V02', 'HS', 2, 40.0),
            ('SYN_V03', 'B', 2, 30.0),
            ('SYN_V03', 'B', 3, 30.0),
            ('SYN_V03', 'HS', 1, 60.0),
            ('SYN_V03', 'HS', 2, 60.0),
            ('SYN_V03', 'HS', 3, 60.0),
        ]
        chan_df = pd.DataFrame(
            [
                dict(
                    subject=s,
                    system='Vicon',
                    task='LargeFlick',
                    condition=c,
                    capture_trial=tr,
                    muscle=muscle,
                    variant='primary_notched',
                    status='VALID',
                    low_snr_flag=False,
                    rms_uv=val,
                    p95_env_uv=val * 2.0,
                )
                for s, c, tr, val in chan_rows
            ]
        )
        trial_df = pd.DataFrame(
            [
                dict(
                    subject=s,
                    system='Vicon',
                    task='LargeFlick',
                    condition=c,
                    capture_trial=tr,
                    Score=100.0 + tr,
                    accuracy=90.0,
                    hittcount=40.0,
                    mean_speed_mm_s=300.0,
                    peak_speed_p95_mm_s=700.0,
                    low_speed_fraction_50=0.30,
                )
                for s, c, tr, _ in chan_rows
            ]
        )
        suite = lf_stats.run_largeflick_statistical_suite(chan_df, trial_df)
        f1 = suite['f1_df']
        hit = f1[
            (f1['entity'] == muscle)
            & (f1['contrast'] == 'B-HS')
            & (f1['system_scope'] == 'All')
        ].iloc[0]
        self.assertEqual(hit['status'], 'ESTIMATED')
        self.assertEqual(int(hit['n_pairs']), 3)
        self.assertAlmostEqual(float(hit['mean_diff']), -1.0, places=12)
        self.assertAlmostEqual(float(hit['sd_diff']), 0.0, places=12)

    def test_04_b_minus_c_sign_direction_and_exact_2n_permutation_m4_m5_killer(self) -> None:
        """Kill M4 (contrast sign flip) and M5 (shrunk Bonferroni family) with exact N=12 analytic p_perm."""
        # 12 subjects all strictly negative with mean exactly -0.35:
        offsets = np.linspace(-0.055, 0.055, 12)
        true_diffs = -0.35 + offsets  # all in [-0.405, -0.295] < 0
        self.assertTrue(np.all(true_diffs < 0.0))

        inf = lf_stats.compute_paired_inference(true_diffs, family_size=18)
        self.assertEqual(inf['status'], 'ESTIMATED')
        self.assertEqual(inf['n_pairs'], 12)
        self.assertEqual(inf['family_size'], 18)
        self.assertLess(inf['mean_diff'], 0.0)
        self.assertAlmostEqual(inf['mean_diff'], -0.35, places=12)
        self.assertEqual(inf['n_negative'], 12)
        self.assertEqual(inf['n_positive'], 0)
        self.assertEqual(inf['n_zero'], 0)

        # With all 12 diffs < 0, only all-(+1) and all-(-1) out of 2^12 = 4096 achieve |mean| >= 0.35:
        expected_p_perm = 2.0 / 4096.0
        expected_p_bonf = expected_p_perm * 18.0
        self.assertAlmostEqual(inf['p_perm'], expected_p_perm, places=15)
        self.assertAlmostEqual(inf['p_bonferroni'], expected_p_bonf, places=14)
        self.assertLess(inf['sim_ci95_low'], inf['ci95_low'])
        self.assertGreater(inf['sim_ci95_high'], inf['ci95_high'])
        self.assertFalse(inf['loo_sign_flip'])

        # Also verify end-to-end through run_largeflick_statistical_suite so M4 in pairing is killed!
        muscle = lf_stats.PRIMARY_MUSCLES[0]
        c_rows, t_rows = [], []
        for idx, (subj, sys_name) in enumerate(SYNTHETIC_SUBJECTS):
            d_i = float(true_diffs[idx])
            for cond, rms_val in (('B', 40.0 * (2.0 ** d_i)), ('HS', 40.0)):
                for tr in (1, 2):
                    t_rows.append(
                        dict(
                            subject=subj,
                            system=sys_name,
                            task='LargeFlick',
                            condition=cond,
                            capture_trial=tr,
                            Score=80000.0,
                            accuracy=91.0 if cond == 'B' else 88.0,
                            hittcount=40.0,
                            mean_speed_mm_s=320.0,
                            peak_speed_p95_mm_s=760.0,
                            low_speed_fraction_50=0.31,
                        )
                    )
                    c_rows.append(
                        dict(
                            subject=subj,
                            system=sys_name,
                            task='LargeFlick',
                            condition=cond,
                            capture_trial=tr,
                            muscle=muscle,
                            variant='primary_notched',
                            status='VALID',
                            low_snr_flag=False,
                            rms_uv=rms_val,
                            p95_env_uv=rms_val * 1.9,
                        )
                    )
        suite = lf_stats.run_largeflick_statistical_suite(pd.DataFrame(c_rows), pd.DataFrame(t_rows))
        row_f1 = suite['f1_df'][
            (suite['f1_df']['entity'] == muscle)
            & (suite['f1_df']['contrast'] == 'B-HS')
            & (suite['f1_df']['system_scope'] == 'All')
        ].iloc[0]
        self.assertAlmostEqual(float(row_f1['mean_diff']), -0.35, places=12)
        self.assertAlmostEqual(float(row_f1['p_perm']), expected_p_perm, places=15)
        self.assertAlmostEqual(float(row_f1['p_bonferroni']), expected_p_bonf, places=14)

        row_acc = suite['perf_contrasts_df'][
            (suite['perf_contrasts_df']['entity'] == 'accuracy')
            & (suite['perf_contrasts_df']['contrast'] == 'B-HS')
            & (suite['perf_contrasts_df']['system_scope'] == 'All')
        ].iloc[0]
        self.assertAlmostEqual(float(row_acc['mean_diff']), 3.0, places=12)

    def test_05_fixed_bonferroni_family_never_shrinks_when_sibling_non_estimable_m5_killer(self) -> None:
        """Kill M5: when 1 muscle and 1 comparator condition are unestimable, m stays 18 / 6 / 9 / 6!"""
        chan_df, trial_df, _, _ = _build_synthetic_cohort(seed=77)
        # Force strong deterministic B < HS effect on ECR so p_perm = 2 / 4096 (unclipped p_bonf = 18/4096)
        ecr_b = (chan_df['muscle'] == 'Extensor Carpi Radialis') & (chan_df['condition'] == 'B')
        ecr_hs = (chan_df['muscle'] == 'Extensor Carpi Radialis') & (chan_df['condition'] == 'HS')
        chan_df.loc[ecr_b, 'rms_uv'] = 20.0
        chan_df.loc[ecr_hs, 'rms_uv'] = 35.0
        chan_df.loc[ecr_b, 'p95_env_uv'] = 40.0
        chan_df.loc[ecr_hs, 'p95_env_uv'] = 70.0

        # Make 1 entire primary muscle ('Extensor Indicis') REJECTED/NaN and condition 'DA' missing
        ei_mask = chan_df['muscle'] == 'Extensor Indicis'
        chan_df.loc[ei_mask, 'status'] = 'INSUFFICIENT_CLEAN_SUPPORT'
        chan_df.loc[ei_mask, ['rms_uv', 'p95_env_uv']] = np.nan
        chan_df = chan_df[chan_df['condition'] != 'DA'].copy()
        trial_df = trial_df[trial_df['condition'] != 'DA'].copy()

        suite = lf_stats.run_largeflick_statistical_suite(chan_df, trial_df)

        for df_key, expected_m in (
            ('f1_df', 18),
            ('f2_df', 18),
            ('f3_df', 6),
            ('k1_df', 9),
        ):
            tbl = suite[df_key]
            self.assertTrue((tbl['family_size'] == expected_m).all(), f'{df_key} shrunk family_size!')

        ecr_row = suite['f1_df'][
            (suite['f1_df']['entity'] == 'Extensor Carpi Radialis')
            & (suite['f1_df']['contrast'] == 'B-HS')
            & (suite['f1_df']['system_scope'] == 'All')
        ].iloc[0]
        self.assertEqual(int(ecr_row['family_size']), 18)
        self.assertAlmostEqual(float(ecr_row['p_perm']), 2.0 / 4096.0, places=15)
        # Must multiply by 18 (giving 36/4096), NEVER by 15 or 10!
        self.assertAlmostEqual(float(ecr_row['p_bonferroni']), 18.0 * (2.0 / 4096.0), places=14)

        fe_f4a = suite['fe_models_df'][suite['fe_models_df']['family'] == 'F4a_fe_score']
        fe_f4b = suite['fe_models_df'][suite['fe_models_df']['family'] == 'F4b_fe_accuracy']
        self.assertTrue((fe_f4a['family_size'] == 6).all())
        self.assertTrue((fe_f4b['family_size'] == 6).all())

    def test_06_insufficient_pairs_n_lt_3_contract_and_loo_sign_flip(self) -> None:
        for diffs, exp_n in (([], 0), ([0.4], 1), ([-0.2, -0.4, np.nan], 2)):
            res = lf_stats.compute_paired_inference(diffs, family_size=18)
            self.assertEqual(res['status'], 'INSUFFICIENT_PAIRS')
            self.assertEqual(res['n_pairs'], exp_n)
            self.assertEqual(res['family_size'], 18)
            self.assertTrue(np.isnan(res['p_perm']))
            self.assertTrue(np.isnan(res['p_bonferroni']))
            self.assertFalse(res['loo_sign_flip'])

        flip_res = lf_stats.compute_paired_inference([1.2, -0.15, -0.15, -0.15], family_size=6)
        self.assertEqual(flip_res['status'], 'ESTIMATED')
        self.assertGreater(flip_res['mean_diff'], 0.0)
        self.assertLess(flip_res['loo_min'], 0.0)
        self.assertTrue(flip_res['loo_sign_flip'])

    def test_07_wrist_balance_cross_channel_gain_cancellation_m6_killer(self) -> None:
        """Kill M6: arbitrary subject-specific positive gains on ECR/ECU/FCR cancel to < 1e-12."""
        chan_df, _, _, _ = _build_synthetic_cohort(seed=107)
        sum_base, pairs_base = lf_stats.compute_wrist_balance_contrasts(chan_df)

        rng = np.random.default_rng(909)
        subj_gains: dict[tuple[str, str], float] = {}
        for subj, _ in SYNTHETIC_SUBJECTS:
            subj_gains[(subj, 'Extensor Carpi Radialis')] = 8.3 * float(rng.uniform(0.4, 3.5))
            subj_gains[(subj, 'Extensor Carpi Ulnaris')] = 0.4 * float(rng.uniform(0.3, 2.8))
            subj_gains[(subj, 'Flexor Carpi Radialis')] = 19.7 * float(rng.uniform(0.5, 4.2))

        scaled_df = chan_df.copy()
        mult = [
            subj_gains.get((str(s), str(m)), 1.0)
            for s, m in zip(scaled_df['subject'].tolist(), scaled_df['muscle'].tolist())
        ]
        scaled_df['rms_uv'] = scaled_df['rms_uv'].to_numpy(dtype=float) * np.array(mult, dtype=float)

        sum_scaled, pairs_scaled = lf_stats.compute_wrist_balance_contrasts(scaled_df)

        # Single-condition raw balance shifts substantially when channel gains change:
        self.assertGreater(
            float(np.max(np.abs(pairs_base['val_b'].to_numpy() - pairs_scaled['val_b'].to_numpy()))),
            1.0,
        )
        # B - C paired differences and all inferential statistics are invariant to < 1e-12!
        np.testing.assert_allclose(
            pairs_base['diff'].to_numpy(dtype=float),
            pairs_scaled['diff'].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-12,
        )
        for col in ('mean_diff', 'sd_diff', 'ci95_low', 'ci95_high', 'sim_ci95_low', 'sim_ci95_high', 'p_perm', 'p_bonferroni'):
            np.testing.assert_allclose(
                sum_base[col].to_numpy(dtype=float),
                sum_scaled[col].to_numpy(dtype=float),
                rtol=0.0,
                atol=1e-12,
            )

    def test_08_wrist_balance_requires_joint_same_trial_validity(self) -> None:
        """ext_flex_balance must only average trials where ECR, ECU, and FCR are simultaneously VALID."""
        rows = []
        for s_idx, (subj, sys_name) in enumerate(
            (('SYN_V01', 'Vicon'), ('SYN_V02', 'Vicon'), ('SYN_V03', 'Vicon'))
        ):
            # Trial 1 in B: ECR=100, ECU=100, FCR=50 (all 3 valid -> ext_flex = log2(100) - log2(50) = +1.0)
            # Trial 2 in B: ECR=4, ECU=4, FCR=REJECTED (excluded from ext_flex, included in rad_uln!)
            # Condition HS Trial 1: ECR=50, ECU=50, FCR=50 (all 3 valid -> ext_flex = 0.0, rad_uln = 0.0)
            rows.extend(
                [
                    dict(subject=subj, system=sys_name, task='LargeFlick', condition='B', capture_trial=1, muscle='Extensor Carpi Radialis', status='VALID', rms_uv=100.0 + s_idx * 0.0),
                    dict(subject=subj, system=sys_name, task='LargeFlick', condition='B', capture_trial=1, muscle='Extensor Carpi Ulnaris', status='VALID', rms_uv=100.0),
                    dict(subject=subj, system=sys_name, task='LargeFlick', condition='B', capture_trial=1, muscle='Flexor Carpi Radialis', status='VALID', rms_uv=50.0),
                    dict(subject=subj, system=sys_name, task='LargeFlick', condition='B', capture_trial=2, muscle='Extensor Carpi Radialis', status='VALID', rms_uv=4.0),
                    dict(subject=subj, system=sys_name, task='LargeFlick', condition='B', capture_trial=2, muscle='Extensor Carpi Ulnaris', status='VALID', rms_uv=16.0),
                    dict(subject=subj, system=sys_name, task='LargeFlick', condition='B', capture_trial=2, muscle='Flexor Carpi Radialis', status='REJECTED', rms_uv=50.0),
                    dict(subject=subj, system=sys_name, task='LargeFlick', condition='HS', capture_trial=1, muscle='Extensor Carpi Radialis', status='VALID', rms_uv=50.0),
                    dict(subject=subj, system=sys_name, task='LargeFlick', condition='HS', capture_trial=1, muscle='Extensor Carpi Ulnaris', status='VALID', rms_uv=50.0),
                    dict(subject=subj, system=sys_name, task='LargeFlick', condition='HS', capture_trial=1, muscle='Flexor Carpi Radialis', status='VALID', rms_uv=50.0),
                ]
            )
        sum_df, _ = lf_stats.compute_wrist_balance_contrasts(pd.DataFrame(rows))
        ef = sum_df[
            (sum_df['metric'] == 'ext_flex_balance')
            & (sum_df['contrast'] == 'B-HS')
            & (sum_df['system_scope'] == 'All')
        ].iloc[0]
        ru = sum_df[
            (sum_df['metric'] == 'rad_uln_balance')
            & (sum_df['contrast'] == 'B-HS')
            & (sum_df['system_scope'] == 'All')
        ].iloc[0]
        # ext_flex uses ONLY trial 1 in B: 0.5*(log2(100)+log2(100)) - log2(50) = 1.0; minus 0.0 = 1.0
        self.assertAlmostEqual(float(ef['mean_diff']), 1.0, places=12)
        # rad_uln uses BOTH trials 1 & 2 in B: mean_ECR = 52, mean_ECU = 58 -> log2(52/58) - 0
        self.assertAlmostEqual(float(ru['mean_diff']), float(np.log2(52.0 / 58.0)), places=12)

    def test_09_speed_tradeoff_counterexample_ols_intercept_m7a_killer(self) -> None:
        """Kill M7a: slowing down in B creates raw Δlog2_RMS < -0.2, but OLS intercept at Δspeed=0 is 0."""
        d_speed = np.linspace(-48.0, -16.0, 12)  # Mouse B is ~15% slower across all 12 subjects
        d_emg = 0.0 + 0.008 * d_speed  # Pure kinematic slowdown artifact; true intercept alpha = 0.0!

        raw_inf = lf_stats.compute_paired_inference(d_emg, family_size=18)
        self.assertLess(raw_inf['mean_diff'], -0.20)

        adj = lf_stats.compute_speed_adjusted_contrast(d_emg, d_speed)
        self.assertEqual(adj['status'], 'ESTIMATED')
        self.assertEqual(adj['n_pairs'], 12)
        self.assertLess(abs(adj['adj_intercept_at_zero_dspeed']), 1e-10)
        self.assertAlmostEqual(adj['slope_beta'], 0.008, places=12)
        self.assertAlmostEqual(adj['r_squared'], 1.0, places=12)
        self.assertGreater(adj['adj_p_t'], 0.99)

        # Verify end-to-end inside run_largeflick_statistical_suite
        muscle = lf_stats.PRIMARY_MUSCLES[0]
        c_rows, t_rows = [], []
        for idx, (subj, sys_name) in enumerate(SYNTHETIC_SUBJECTS):
            ds = float(d_speed[idx])
            de = float(d_emg[idx])
            for cond, spd_v, rms_v in (('B', 300.0 + ds, 50.0 * (2.0 ** de)), ('HS', 300.0, 50.0)):
                for tr in (1, 2):
                    t_rows.append(
                        dict(
                            subject=subj,
                            system=sys_name,
                            task='LargeFlick',
                            condition=cond,
                            capture_trial=tr,
                            Score=80000.0,
                            accuracy=90.0,
                            hittcount=40.0,
                            mean_speed_mm_s=spd_v,
                            peak_speed_p95_mm_s=2.4 * spd_v,
                            low_speed_fraction_50=0.30,
                        )
                    )
                    c_rows.append(
                        dict(
                            subject=subj,
                            system=sys_name,
                            task='LargeFlick',
                            condition=cond,
                            capture_trial=tr,
                            muscle=muscle,
                            variant='primary_notched',
                            status='VALID',
                            low_snr_flag=False,
                            rms_uv=rms_v,
                            p95_env_uv=rms_v * 1.8,
                        )
                    )
        suite = lf_stats.run_largeflick_statistical_suite(pd.DataFrame(c_rows), pd.DataFrame(t_rows))
        se_row = suite['speed_efficiency_and_adj_df'][
            (suite['speed_efficiency_and_adj_df']['muscle'] == muscle)
            & (suite['speed_efficiency_and_adj_df']['contrast'] == 'B-HS')
            & (suite['speed_efficiency_and_adj_df']['system_scope'] == 'All')
        ].iloc[0]
        self.assertLess(float(se_row['raw_dlog2_rms_mean']), -0.20)
        self.assertLess(abs(float(se_row['adj_mean_speed_intercept'])), 1e-10)

    def test_10_speed_adjusted_contrast_edge_cases_n_lt_4_and_zero_variance(self) -> None:
        r_small = lf_stats.compute_speed_adjusted_contrast([-0.1, -0.2, -0.3], [-10.0, -20.0, -30.0])
        self.assertEqual(r_small['status'], 'NOT_ESTIMABLE_SPEED_ADJ')
        self.assertEqual(r_small['n_pairs'], 3)

        r_const = lf_stats.compute_speed_adjusted_contrast(
            [-0.1, -0.2, -0.3, -0.4, -0.5], [-15.0, -15.0, -15.0, -15.0, -15.0]
        )
        self.assertEqual(r_const['status'], 'NOT_ESTIMABLE_SPEED_ADJ')

    def test_11_fe_cr1_simpsons_paradox_speed_confounding_and_gain_invariance_m7b_killer(self) -> None:
        """Kill M7b: recover beta_W = -4.5 under Simpson's paradox + speed confounding + arbitrary gains."""
        rng = np.random.default_rng(2026)
        rows = []
        cond_effects = {'B': 0.0, 'I': -1.2, 'DA': -2.1, 'HS': -3.0}
        baseline_gains = np.geomspace(1.0, 50.0, len(SYNTHETIC_SUBJECTS))

        for s_idx, (subj, sys_name) in enumerate(SYNTHETIC_SUBJECTS):
            g_base = float(baseline_gains[s_idx])
            # Between-subject Simpson's paradox: higher baseline electrode gain correlates with MUCH higher accuracy!
            subj_acc_base = 65.0 + 5.2 * np.log2(g_base)
            subj_spd_base = 260.0 + 12.0 * s_idx
            for cond in lf_stats.CONDITIONS:
                for tr in (1, 2, 3):
                    spd_dev = float(rng.normal(0.0, 28.0))
                    speed_it = subj_spd_base + spd_dev
                    # Within-subject speed increases log2_rms (+0.022 * spd_dev)
                    emg_indep = float(rng.normal(0.0, 0.35))
                    raw_rms = g_base * 20.0 * (2.0 ** (0.022 * spd_dev + emg_indep))
                    rows.append(
                        dict(
                            subject=subj,
                            system=sys_name,
                            task='LargeFlick',
                            condition=cond,
                            capture_trial=tr,
                            rms_uv=raw_rms,
                            log2_rms=float(np.log2(raw_rms)),
                            mean_speed_mm_s=speed_it,
                            subj_acc_base=subj_acc_base,
                            cond_eff=cond_effects[cond],
                        )
                    )

        panel = pd.DataFrame(rows).sort_values(
            ['subject', 'condition', 'capture_trial'], kind='mergesort'
        ).reset_index(drop=True)

        # Build exact within-subject centered terms and add realistic cluster-heteroskedastic noise orthogonal to X
        emg_w = panel['log2_rms'] - panel.groupby('subject')['log2_rms'].transform('mean')
        spd_w = panel['mean_speed_mm_s'] - panel.groupby('subject')['mean_speed_mm_s'].transform('mean')

        sorted_subjs = sorted(panel['subject'].unique().tolist())
        X_cols = [np.ones(len(panel), dtype=float)]
        for sid in sorted_subjs[1:]:
            X_cols.append((panel['subject'].to_numpy() == sid).astype(float))
        for c_name in ('I', 'DA', 'HS'):
            X_cols.append((panel['condition'].to_numpy() == c_name).astype(float))
        X_cols.append(spd_w.to_numpy(dtype=float))
        X_cols.append(emg_w.to_numpy(dtype=float))
        X_mat = np.column_stack(X_cols)

        raw_eps = rng.normal(0.0, 0.85, size=len(panel))
        orth_eps = raw_eps - X_mat @ np.linalg.lstsq(X_mat, raw_eps, rcond=None)[0]

        # True within-subject partial effect of log2_rms is beta_W = -4.5, while speed has +0.18 (> 0 confounding!)
        true_beta_w = -4.5
        true_theta_spd = 0.18
        panel['accuracy'] = (
            panel['subj_acc_base'].to_numpy(dtype=float)
            + panel['cond_eff'].to_numpy(dtype=float)
            + true_theta_spd * spd_w.to_numpy(dtype=float)
            + true_beta_w * emg_w.to_numpy(dtype=float)
            + orth_eps
        )

        # Verify naive pooled slope is POSITIVE (Simpson's paradox) and speed-omitted FE slope is severely biased!
        pooled_slope = float(stats.linregress(panel['log2_rms'], panel['accuracy']).slope)
        self.assertGreater(pooled_slope, 2.0)

        res_no_spd, _ = lf_stats.fit_fe_cr1_model(
            panel, outcome='accuracy', predictor_col='log2_rms', speed_col=None, family_size=6
        )
        self.assertGreater(abs(res_no_spd['beta_emg'] - true_beta_w), 2.5)

        # Full specified FE + within-subject centering + speed + CR1 / t(G-1) model recovers -4.5 to < 1e-10!
        res1, diag1 = lf_stats.fit_fe_cr1_model(
            panel,
            outcome='accuracy',
            predictor_col='log2_rms',
            speed_col='mean_speed_mm_s',
            family_size=6,
        )
        self.assertEqual(res1['status'], 'ESTIMATED')
        self.assertEqual(res1['n_subjects'], 12)
        self.assertEqual(res1['df_cluster'], 11)
        self.assertEqual(res1['family_size'], 6)
        self.assertLess(abs(res1['beta_emg'] - true_beta_w), 1e-10)
        self.assertLess(abs(res1['beta_speed'] - true_theta_spd), 1e-10)
        self.assertGreater(res1['se_emg'], 0.0)

        # Verify Frisch-Waugh-Lovell partial regression vectors reproduce exact beta_W
        fwl_slope = float(
            np.dot(diag1['emg_partial'], diag1['outcome_partial'])
            / np.dot(diag1['emg_partial'], diag1['emg_partial'])
        )
        self.assertLess(abs(fwl_slope - true_beta_w), 1e-10)

        # Verify within-subject centered emg_W has zero mean within EVERY subject
        max_subj_mean = float(diag1.groupby('subject')['emg_W'].mean().abs().max())
        self.assertLess(max_subj_mean, 1e-12)

        # Multiply each subject's raw rms_uv by arbitrary positive gains [0.1 .. 100.0]
        arb_gains = [0.1, 0.35, 0.8, 1.7, 3.3, 7.9, 14.2, 25.0, 41.5, 63.0, 82.4, 100.0]
        gain_map = {sid: g for sid, g in zip(sorted_subjs, arb_gains)}
        panel2 = panel.copy()
        panel2['rms_uv'] = panel2['rms_uv'] * panel2['subject'].map(gain_map).to_numpy(dtype=float)
        panel2['log2_rms'] = np.log2(panel2['rms_uv'].to_numpy(dtype=float))

        res2, diag2 = lf_stats.fit_fe_cr1_model(
            panel2,
            outcome='accuracy',
            predictor_col='log2_rms',
            speed_col='mean_speed_mm_s',
            family_size=6,
        )
        self.assertEqual(res2['status'], 'ESTIMATED')
        self.assertLess(abs(res1['beta_emg'] - res2['beta_emg']), 1e-11)
        self.assertLess(abs(res1['se_emg'] - res2['se_emg']), 1e-11)
        self.assertLess(abs(res1['p_bonferroni'] - res2['p_bonferroni']), 1e-11)
        np.testing.assert_allclose(
            diag1['emg_W'].to_numpy(dtype=float),
            diag2['emg_W'].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-11,
        )
        for col_name in res1['design_columns']:
            self.assertLess(
                abs(
                    res1['coefficients'][col_name]['estimate']
                    - res2['coefficients'][col_name]['estimate']
                ),
                1e-11,
            )

    def test_12_fe_cr1_small_cluster_gate_cortex_g4_not_estimable(self) -> None:
        chan_df, trial_df, _, _ = _build_synthetic_cohort(seed=312)
        suite = lf_stats.run_largeflick_statistical_suite(chan_df, trial_df)
        fe = suite['fe_models_df']

        cortex_f4a = fe[(fe['family'] == 'F4a_fe_score') & (fe['system_scope'] == 'Cortex')]
        self.assertEqual(len(cortex_f4a), 6)
        self.assertTrue((cortex_f4a['status'] == 'NOT_ESTIMABLE').all())
        self.assertTrue((cortex_f4a['family_size'] == 6).all())

        vicon_f4a = fe[(fe['family'] == 'F4a_fe_score') & (fe['system_scope'] == 'Vicon')]
        self.assertEqual(len(vicon_f4a), 6)
        self.assertTrue((vicon_f4a['status'] == 'ESTIMATED').all())
        self.assertTrue((vicon_f4a['df_cluster'] == 7).all())

    def test_13_fe_cr1_collinearity_gate_vif_ge_20(self) -> None:
        rng = np.random.default_rng(1313)
        rows = []
        for subj, sys_name in SYNTHETIC_SUBJECTS:
            for cond in lf_stats.CONDITIONS:
                for tr in (1, 2):
                    spd = 300.0 + float(rng.normal(0.0, 20.0))
                    # Nearly perfectly collinear with speed within subject (VIF >> 20)
                    log2_rms = 0.05 * spd + float(rng.normal(0.0, 0.002))
                    rows.append(
                        dict(
                            subject=subj,
                            system=sys_name,
                            task='LargeFlick',
                            condition=cond,
                            capture_trial=tr,
                            Score=80000.0 + float(rng.normal(0.0, 500.0)),
                            log2_rms=log2_rms,
                            mean_speed_mm_s=spd,
                        )
                    )
        res, _ = lf_stats.fit_fe_cr1_model(
            pd.DataFrame(rows),
            outcome='Score',
            predictor_col='log2_rms',
            speed_col='mean_speed_mm_s',
            family_size=6,
        )
        self.assertEqual(res['status'], 'NOT_ESTIMABLE')
        self.assertEqual(res['family_size'], 6)
        self.assertGreaterEqual(res['vif_emg'], 20.0)

    def test_14_independent_cr1_covariance_and_bonferroni_ci_oracle(self) -> None:
        rng = np.random.default_rng(1414)
        rows = []
        for s_idx, (subj, sys_name) in enumerate(SYNTHETIC_SUBJECTS[:8]):
            for cond in ('B', 'I', 'HS'):
                for tr in (1, 2):
                    spd = 290.0 + 10.0 * s_idx + float(rng.normal(0.0, 15.0))
                    lrms = 4.0 + 0.2 * s_idx + float(rng.normal(0.0, 0.4))
                    y = 85.0 + 0.5 * s_idx - 2.2 * lrms + 0.03 * spd + float(rng.normal(0.0, 1.1))
                    rows.append(
                        dict(
                            subject=subj,
                            system=sys_name,
                            task='LargeFlick',
                            condition=cond,
                            capture_trial=tr,
                            accuracy=y,
                            log2_rms=lrms,
                            mean_speed_mm_s=spd,
                        )
                    )
        df = pd.DataFrame(rows).sort_values(['subject', 'condition', 'capture_trial']).reset_index(drop=True)
        res, _ = lf_stats.fit_fe_cr1_model(
            df, outcome='accuracy', predictor_col='log2_rms', speed_col='mean_speed_mm_s', family_size=6
        )
        self.assertEqual(res['status'], 'ESTIMATED')

        # Independent manual matrix CR1 calculation
        subjs = sorted(df['subject'].unique().tolist())
        G = len(subjs)
        N = len(df)
        emg_w = (df['log2_rms'] - df.groupby('subject')['log2_rms'].transform('mean')).to_numpy(float)
        spd_w = (df['mean_speed_mm_s'] - df.groupby('subject')['mean_speed_mm_s'].transform('mean')).to_numpy(float)
        X = np.column_stack(
            [
                np.ones(N),
                *[(df['subject'].to_numpy() == s).astype(float) for s in subjs[1:]],
                (df['condition'].to_numpy() == 'I').astype(float),
                (df['condition'].to_numpy() == 'HS').astype(float),
                spd_w,
                emg_w,
            ]
        )
        y_vec = df['accuracy'].to_numpy(float)
        k = X.shape[1]
        beta_hat = np.linalg.solve(X.T @ X, X.T @ y_vec)
        e_hat = y_vec - X @ beta_hat
        meat = sum(
            np.outer(X[df['subject'].to_numpy() == s].T @ e_hat[df['subject'].to_numpy() == s],
                     X[df['subject'].to_numpy() == s].T @ e_hat[df['subject'].to_numpy() == s])
            for s in subjs
        )
        bread = np.linalg.inv(X.T @ X)
        cov_oracle = (G / (G - 1.0)) * ((N - 1.0) / (N - k)) * (bread @ meat @ bread)
        se_oracle = float(np.sqrt(cov_oracle[-1, -1]))
        b_oracle = float(beta_hat[-1])
        p_oracle = float(2.0 * stats.t.sf(abs(b_oracle / se_oracle), G - 1))
        sim_crit = float(stats.t.ppf(1.0 - 0.05 / 12.0, G - 1))

        self.assertAlmostEqual(res['beta_emg'], b_oracle, places=12)
        self.assertAlmostEqual(res['se_emg'], se_oracle, places=12)
        self.assertAlmostEqual(res['p_emg'], p_oracle, places=12)
        self.assertAlmostEqual(res['p_bonferroni'], min(1.0, p_oracle * 6.0), places=12)
        self.assertAlmostEqual(res['sim_ci95_low'], b_oracle - sim_crit * se_oracle, places=12)
        self.assertAlmostEqual(res['sim_ci95_high'], b_oracle + sim_crit * se_oracle, places=12)

    def test_15_full_suite_sensitivities_concordance_phases_and_repeatability(self) -> None:
        chan_df, trial_df, phase_df, cortex_order_df = _build_synthetic_cohort(seed=515)
        suite = lf_stats.run_largeflick_statistical_suite(
            chan_df, trial_df, phase_df=phase_df, cortex_order_df=cortex_order_df
        )

        self.assertEqual(len(suite['f1_df']), 6 * 3 * 3)
        self.assertEqual(len(suite['f2_df']), 6 * 3 * 3)
        self.assertEqual(len(suite['f3_df']), 2 * 3 * 3)
        self.assertEqual(len(suite['k1_df']), 3 * 3 * 3)
        self.assertEqual(len(suite['perf_contrasts_df']), 3 * 3 * 3)
        self.assertEqual(len(suite['speed_efficiency_and_adj_df']), 6 * 3 * 3)

        # Concordance quadrant counts must sum to n_pairs and carry DESCRIPTIVE_NON_CAUSAL
        conc = suite['joint_concordance_df']
        self.assertFalse(conc.empty)
        self.assertTrue((conc['claim_boundary'] == 'DESCRIPTIVE_NON_CAUSAL').all())
        quad_sum = (
            conc['q_xneg_ypos']
            + conc['q_xpos_ypos']
            + conc['q_xneg_yneg']
            + conc['q_xpos_yneg']
            + conc['n_tie_zero']
        )
        self.assertTrue((quad_sum == conc['n_pairs']).all())

        # Vicon phase split strictly restricted to Vicon
        sec = suite['secondary_appendix_df']
        ph_sec = sec[sec['family'] == 'SEC_vicon_phase_split']
        self.assertFalse(ph_sec.empty)
        self.assertEqual(set(ph_sec['system_scope'].unique().tolist()), {'Vicon'})

        # Repeatability SD and all 7 fixed sensitivity families present
        rep = suite['repeatability_sd_df']
        self.assertFalse(rep.empty)
        self.assertTrue(rep['complete_3_trials'].all())
        self.assertTrue(rep['within_condition_sd'].notna().all())

        sens = suite['sensitivities_summary_df']
        expected_sens_ids = {
            'S0_primary_all',
            'S1a_system_vicon',
            'S1b_system_cortex',
            'S2_loo_stability',
            'S3_sens_unnotched',
            'S4_excl_low_snr',
            'S5_complete_3_repeats_only',
            'S6a_adj_zero_dmean_speed',
            'S6b_adj_zero_dp95_speed',
            'S7_excl_cortex_order_washout_retake',
        }
        self.assertTrue(expected_sens_ids.issubset(set(sens['sensitivity_id'].unique().tolist())))

    def test_18_s6_speed_adjusted_joint_trials_and_unadjusted_fe_same_sample(self) -> None:
        """S6 reuses the §4.2(3) joint-trial definition (D007); unadjusted FE shares the primary sample (D008)."""
        chan_df, trial_df, _, _ = _build_synthetic_cohort(seed=1818)
        keys = ['subject', 'condition', 'capture_trial']
        # Three trials lose kinematics while their EMG stays VALID, so "all EMG-valid trials" and
        # "EMG-valid AND kinematics-valid trials" differ for B-I and B-HS.
        bad_kin = (
            ((trial_df['subject'] == 'SYN_V01') & (trial_df['condition'] == 'B') & (trial_df['capture_trial'] == 2))
            | ((trial_df['subject'] == 'SYN_V03') & (trial_df['condition'] == 'HS') & (trial_df['capture_trial'] == 1))
            | ((trial_df['subject'] == 'SYN_C02') & (trial_df['condition'] == 'I') & (trial_df['capture_trial'] == 3))
        )
        self.assertEqual(int(bad_kin.sum()), 3)
        trial_df.loc[bad_kin, 'kinematics_status'] = 'KINEMATICS_UNAVAILABLE'
        trial_df.loc[bad_kin, ['mean_speed_mm_s', 'peak_speed_p95_mm_s']] = np.nan

        suite = lf_stats.run_largeflick_statistical_suite(chan_df, trial_df)
        eff = suite['speed_efficiency_and_adj_df']
        sens = suite['sensitivities_summary_df']

        def _s6(s_id: str, family: str, entity: str, contrast: str) -> float:
            row = sens[
                (sens['sensitivity_id'] == s_id)
                & (sens['family'] == family)
                & (sens['entity'] == entity)
                & (sens['contrast'] == contrast)
            ]
            self.assertEqual(len(row), 1)
            return float(row.iloc[0]['estimate'])

        # (1) S6 F1 equals the §4.2(3) table for every muscle x contrast: one number per estimand.
        n_checked = 0
        for _, erow in eff[eff['system_scope'] == 'All'].iterrows():
            for s_id, col in (
                ('S6a_adj_zero_dmean_speed', 'adj_mean_speed_intercept'),
                ('S6b_adj_zero_dp95_speed', 'adj_p95_speed_intercept'),
            ):
                self.assertTrue(np.isfinite(erow[col]))
                self.assertAlmostEqual(
                    _s6(s_id, 'F1_distal_rms', erow['muscle'], erow['contrast']), float(erow[col]), delta=1e-12
                )
                n_checked += 1
        self.assertEqual(n_checked, 6 * 3 * 2)

        # (2) Independent hand recomputation on joint trials (F1 ECR B-HS and F3 ext/flex B-I).
        ecr, ecu, fcr = 'Extensor Carpi Radialis', 'Extensor Carpi Ulnaris', 'Flexor Carpi Radialis'
        kin_ok = trial_df.loc[trial_df['kinematics_status'] == 'VALID', keys + ['mean_speed_mm_s']]
        prim = chan_df[chan_df['variant'] == 'primary_notched']

        def _ols_intercept(y: list[float], x: list[float]) -> float:
            design = np.column_stack([np.ones(len(x)), np.asarray(x, dtype=float)])
            return float(np.linalg.lstsq(design, np.asarray(y, dtype=float), rcond=None)[0][0])

        j1 = prim[prim['muscle'] == ecr][keys + ['rms_uv']].merge(kin_ok, on=keys)
        c1 = j1.groupby(['subject', 'condition'])[['rms_uv', 'mean_speed_mm_s']].mean()
        subs = sorted(set(c1.xs('B', level='condition').index) & set(c1.xs('HS', level='condition').index))
        y1 = [math.log2(c1.loc[(s, 'B'), 'rms_uv'] / c1.loc[(s, 'HS'), 'rms_uv']) for s in subs]
        x1 = [c1.loc[(s, 'B'), 'mean_speed_mm_s'] - c1.loc[(s, 'HS'), 'mean_speed_mm_s'] for s in subs]
        self.assertAlmostEqual(
            _s6('S6a_adj_zero_dmean_speed', 'F1_distal_rms', ecr, 'B-HS'), _ols_intercept(y1, x1), delta=1e-10
        )

        piv = prim[prim['muscle'].isin([ecr, ecu, fcr])].pivot_table(
            index=keys, columns='muscle', values='rms_uv'
        ).reset_index()
        c3 = piv.merge(kin_ok, on=keys).groupby(['subject', 'condition'])[[ecr, ecu, fcr, 'mean_speed_mm_s']].mean()

        def _bal(s: str, c: str) -> float:
            return 0.5 * (math.log2(c3.loc[(s, c), ecr]) + math.log2(c3.loc[(s, c), ecu])) - math.log2(c3.loc[(s, c), fcr])

        subs3 = sorted(set(c3.xs('B', level='condition').index) & set(c3.xs('I', level='condition').index))
        y3 = [_bal(s, 'B') - _bal(s, 'I') for s in subs3]
        x3 = [c3.loc[(s, 'B'), 'mean_speed_mm_s'] - c3.loc[(s, 'I'), 'mean_speed_mm_s'] for s in subs3]
        self.assertAlmostEqual(
            _s6('S6a_adj_zero_dmean_speed', 'F3_wrist_balance', 'ext_flex_balance', 'B-I'),
            _ols_intercept(y3, x3),
            delta=1e-10,
        )

        # (3) Unadjusted-speed FE sensitivity uses exactly the primary model's estimation sample.
        fe = suite['fe_models_df']
        for out_col, prim_fam in (('score', 'F4a_fe_score'), ('accuracy', 'F4b_fe_accuracy')):
            for muscle in lf_stats.PRIMARY_MUSCLES:
                p_row = fe[(fe['family'] == prim_fam) & (fe['system_scope'] == 'All') & (fe['entity'] == muscle)]
                u_row = fe[(fe['family'] == f'SENS_fe_unadj_speed_{out_col}') & (fe['entity'] == muscle)]
                self.assertEqual(len(p_row), 1)
                self.assertEqual(len(u_row), 1)
                self.assertEqual(p_row.iloc[0]['status'], 'ESTIMATED')
                self.assertEqual(u_row.iloc[0]['status'], 'ESTIMATED')
                self.assertEqual(int(p_row.iloc[0]['n_obs']), 12 * 4 * 3 - 3)
                self.assertEqual(int(u_row.iloc[0]['n_obs']), int(p_row.iloc[0]['n_obs']))
                self.assertEqual(int(u_row.iloc[0]['n_subjects']), int(p_row.iloc[0]['n_subjects']))

    def test_16_report_and_figures_smoke_test_zero_warnings_and_valid_links(self) -> None:
        chan_df, trial_df, phase_df, cortex_order_df = _build_synthetic_cohort(seed=1616)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with warnings.catch_warnings():
                warnings.simplefilter('error', UserWarning)
                suite = lf_stats.run_largeflick_statistical_suite(
                    chan_df, trial_df, phase_df=phase_df, cortex_order_df=cortex_order_df
                )
                manifest = lf_report.generate_largeflick_report_and_figures(
                    out_dir=out_dir,
                    suite_results=suite,
                    run_metadata={'analysis_date': '2026-12-11', 'stage_tag': 'SYNTHETIC_SMOKE'},
                )

            expected_stems = (
                'fig01_performance_and_kinematics_contrasts',
                'fig02_f1_rms_and_f2_burst_forest',
                'fig03_f3_wrist_balance_and_speed_efficiency',
                'fig04_f4_within_subject_fe_partial',
                'fig05_joint_concordance_and_vicon_phases',
                'fig06_snr_loo_and_order_diagnostics',
            )
            for stem in expected_stems:
                png_file = out_dir / 'figures' / f'{stem}.png'
                svg_file = out_dir / 'figures' / f'{stem}.svg'
                self.assertTrue(png_file.is_file(), f'Missing {png_file}')
                self.assertTrue(svg_file.is_file(), f'Missing {svg_file}')
                self.assertGreater(png_file.stat().st_size, 1024)
                self.assertGreater(svg_file.stat().st_size, 1024)

            md_path = out_dir / 'REPORT.md'
            html_path = out_dir / 'REPORT.html'
            self.assertTrue(md_path.is_file())
            self.assertTrue(html_path.is_file())
            self.assertGreater(md_path.stat().st_size, 2048)
            self.assertGreater(html_path.stat().st_size, 2048)

            md_text = md_path.read_text(encoding='utf-8')
            html_text = html_path.read_text(encoding='utf-8')
            for doc_txt in (md_text, html_text):
                self.assertIn('PROVISIONAL', doc_txt)
                self.assertIn('ORDER_UNVERIFIED', doc_txt)
                self.assertIn('DESCRIPTIVE_NON_CAUSAL', doc_txt)

            # Independently parse every src / href in REPORT.html and verify local resolution
            collector = _HtmlLinkCollector()
            collector.feed(html_text)
            local_refs = [r for r in collector.attrs_found if not r.startswith('#')]
            self.assertEqual(len(local_refs), 12)  # 6 PNG <img> + 6 SVG <a>
            for rel in local_refs:
                resolved = (out_dir / rel).resolve()
                self.assertTrue(resolved.is_file(), f'Unresolved HTML asset: {rel}')
                self.assertGreater(resolved.stat().st_size, 1024)
            self.assertEqual(len(manifest['figures_png']), 6)
            self.assertEqual(len(manifest['figures_svg']), 6)

    def test_17_report_and_figures_without_optional_phase_or_order_dfs(self) -> None:
        chan_df, trial_df, _, _ = _build_synthetic_cohort(seed=1717)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with warnings.catch_warnings():
                warnings.simplefilter('error', UserWarning)
                suite = lf_stats.run_largeflick_statistical_suite(
                    chan_df, trial_df, phase_df=None, cortex_order_df=None
                )
                manifest = lf_report.generate_largeflick_report_and_figures(
                    out_dir=out_dir,
                    suite_results=suite,
                    run_metadata={'analysis_date': '2026-12-11'},
                )
            self.assertEqual(len(manifest['figures_png']), 6)
            self.assertEqual(len(manifest['figures_svg']), 6)
            self.assertEqual(len(manifest['verified_html_links']), 12)


if __name__ == '__main__':
    unittest.main()
