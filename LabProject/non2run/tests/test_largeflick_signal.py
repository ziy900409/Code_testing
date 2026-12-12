"""Pure-synthetic unit tests for largeflick_signal.py and largeflick_kinematics.py.

Covers SPEC.md §§2, 3, 4, 6 (LargeFlick 20s biomechanics branch):
- 7-digit slash Delsys .hpf RecordingDate parsing and microsecond truncation (kills M8)
- Float32-division CSV clock verification
- Gap / exact-zero (>=10) / flatline / +/-0.05s guard bad-sample masking (kills M1)
- Segmented zero-phase bandpass filtering without cross-gap ringing (kills M2)
- System-specific 50/60 Hz notch suppression and low-SNR invariance (kills M3)
- 50 ms 100%-clean sliding burst RMS envelope quantiles and gain-invariant burst/tonic ratio
- Rejection gates and LOW_SNR_FLAG diagnostics
- 20s horizontal mouse kinematics (M1-M3 / MOS1-3) and Vicon single-clock phase-split EMG

All waveforms, trajectories, timestamps, and C3D fixtures are 100% synthetic.
No real participant IDs, source filenames, or empirical study values exist in this file.
"""
from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import sys
import tempfile
import unittest

import ezc3d
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import largeflick_kinematics as lfk
import largeflick_signal as lfs


def _synth_safe_passband_emg(
    fs: float,
    total_sec: float = 20.0,
    target_rms_uv: float = 40.0,
    envelope: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize deterministic sEMG in flat passband [83..223 Hz], avoiding all Vicon/Cortex notches."""
    n = int(round(total_sec * fs))
    t = np.arange(n, dtype=np.float64) / float(fs)
    freqs_hz = (83.0, 113.0, 131.0, 163.0, 191.0, 223.0)
    phases = (0.15, 1.25, 2.35, 0.85, 3.75, 4.95)
    carrier = np.zeros(n, dtype=np.float64)
    for f_hz, ph in zip(freqs_hz, phases):
        carrier += np.cos(2.0 * np.pi * f_hz * t + ph)
    # Unit-RMS normalization for sum of M equal-amplitude cosines: sqrt(M / 2)
    carrier /= math.sqrt(len(freqs_hz) / 2.0)
    if envelope is not None:
        return envelope * carrier
    return float(target_rms_uv) * carrier


def _synth_ballistic_mouse_points(
    fs: float = 200.0,
    total_sec: float = 20.5,
    peak_flick_speed_mm_s: float = 420.0,
    settle_jitter_mm_s: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize smooth 3-marker rigid-body mouse trajectory alternating flicks and settles.

    Every 1.0 s cycle has a smooth raised-cosine speed pulse lasting 0.30 s (peak ~420 mm/s,
    well above 50 mm/s for >0.10 s) followed by 0.70 s of near-stationary terminal settling.
    Returns (points [N, 3, 3], residuals [N, 3], analytical_frame_speed [N]).
    """
    n = int(round(total_sec * fs))
    t = np.arange(n, dtype=np.float64) / float(fs)
    phase_in_cycle = np.mod(t, 1.0)
    flick_dur = 0.30

    inst_speed = np.zeros(n, dtype=np.float64)
    in_flick = phase_in_cycle < flick_dur
    # Smooth raised-cosine pulse: v(tau) = peak * 0.5 * (1 - cos(2*pi*tau / flick_dur))
    inst_speed[in_flick] = (
        peak_flick_speed_mm_s
        * 0.5
        * (1.0 - np.cos(2.0 * np.pi * phase_in_cycle[in_flick] / flick_dur))
    )
    # Tiny smooth micro-adjustment during settle (< 5 mm/s)
    inst_speed[~in_flick] = settle_jitter_mm_s * 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.0 * t[~in_flick]))

    # Alternate direction Left/Right across cycles so coordinates remain bounded on mousepad
    cycle_idx = np.floor(t).astype(int)
    direction = np.where((cycle_idx % 2) == 0, 1.0, -1.0)
    vx = direction * inst_speed
    vy = 0.15 * inst_speed * np.cos(2.0 * np.pi * t)

    cx = np.r_[0.0, np.cumsum(0.5 * (vx[:-1] + vx[1:]) / float(fs))]
    cy = np.r_[0.0, np.cumsum(0.5 * (vy[:-1] + vy[1:]) / float(fs))]
    cz = np.full(n, 18.0, dtype=np.float64)

    # Rigid mouse marker offsets whose centroid is exact (cx, cy, cz)
    offsets = np.array(
        [
            [30.0, 0.0, 0.0],
            [-15.0, 20.0, 2.0],
            [-15.0, -20.0, -2.0],
        ],
        dtype=np.float64,
    )
    centroid_3d = np.column_stack([cx, cy, cz])
    points = centroid_3d[:, None, :] + offsets[None, :, :]
    residuals = np.full((n, 3), 0.25, dtype=np.float64)
    return points, residuals, np.hypot(vx, vy)


class TestLargeFlickSignalAndKinematics(unittest.TestCase):
    """Comprehensive pure-synthetic unit tests for LargeFlick signal & kinematics modules."""

    def test_01_exported_contracts_and_spec_params(self) -> None:
        self.assertEqual(
            lfs.PRIMARY_MUSCLES,
            (
                'Extensor Carpi Radialis',
                'Extensor Carpi Ulnaris',
                'Flexor Carpi Radialis',
                '1st Dorsal Interosseous',
                'Abductor Digiti Quinti',
                'Extensor Indicis',
            ),
        )
        self.assertEqual(lfs.SECONDARY_MUSCLES, ('Biceps Brachii', 'Triceps Brachii'))
        self.assertEqual(lfs.ALL_MUSCLES, lfs.PRIMARY_MUSCLES + lfs.SECONDARY_MUSCLES)
        self.assertEqual(lfs.SPEC_PARAMS['total_sec'], 20.0)
        self.assertEqual(lfs.SPEC_PARAMS['burst_win_sec'], 0.050)
        self.assertEqual(lfs.SPEC_PARAMS['guard_s'], 0.05)
        self.assertEqual(lfs.SPEC_PARAMS['zero_min_samples'], 10)
        self.assertEqual(lfs.SPEC_PARAMS['const_min_s'], 0.01)
        self.assertEqual(lfs.SPEC_PARAMS['f32_tol_s'], 1e-4)
        self.assertEqual(lfs.SPEC_PARAMS['max_raw_bad_frac'], 0.05)
        self.assertEqual(lfs.SPEC_PARAMS['min_clean_frac'], 0.50)
        self.assertEqual(lfs.SPEC_PARAMS['min_clean_burst_win_frac'], 0.50)
        self.assertEqual(lfs.SPEC_PARAMS['low_snr_bp_frac'], 0.15)
        self.assertEqual(lfs.SPEC_PARAMS['low_snr_rms_uv'], 5.0)
        self.assertEqual(lfs.SPEC_PARAMS['filter_order'], 2)
        self.assertEqual(lfs.SPEC_PARAMS['padlen'], 15)
        self.assertEqual(lfs.SPEC_PARAMS['min_segment_samples'], 31)
        self.assertEqual(lfs.SPEC_PARAMS['method_status'], 'provisional')
        self.assertEqual(lfk.PRIMARY_SPEED_THRESHOLD_MM_S, 50.0)
        self.assertEqual(lfk.EXTRA_SPEED_THRESHOLDS_MM_S, (25.0, 100.0, 150.0))

    def test_02_hpf_recording_date_7digit_slash_and_truncation_kills_m8(self) -> None:
        dt_7 = lfs.parse_hpf_recording_date('2025/02/15 14:23:01.1234567')
        self.assertEqual(dt_7, datetime(2025, 2, 15, 14, 23, 1, 123456))

        info_7 = lfs.parse_hpf_recording_date_info('2025/02/15 14:23:01.1234567')
        self.assertEqual(info_7['dt'], datetime(2025, 2, 15, 14, 23, 1, 123456))
        self.assertEqual(info_7['sep'], '/')
        self.assertEqual(info_7['frac_digits'], 7)
        self.assertIsNotNone(info_7['fmt_kind'])

        # Sub-microsecond truncation of .9999999 must yield 999999 without overflow
        dt_9s = lfs.parse_hpf_recording_date('2025/02/15 14:23:01.9999999')
        self.assertEqual(dt_9s, datetime(2025, 2, 15, 14, 23, 1, 999999))

        # Chronological trial sorting and washout delta across 7-digit slash timestamps
        t_first = lfs.parse_hpf_recording_date('2025/02/15 14:23:01.2500007')
        t_second = lfs.parse_hpf_recording_date('2025/02/15 14:23:46.7500009')
        self.assertIsNotNone(t_first)
        self.assertIsNotNone(t_second)
        if t_first is not None and t_second is not None:
            self.assertAlmostEqual((t_second - t_first).total_seconds(), 45.5, places=6)

    def test_03_hpf_recording_date_iso_timezone_ampm_and_invalid(self) -> None:
        self.assertEqual(
            lfs.parse_hpf_recording_date('2025-02-15 14:23:01.123456'),
            datetime(2025, 2, 15, 14, 23, 1, 123456),
        )
        self.assertEqual(
            lfs.parse_hpf_recording_date('2025-02-15T14:23:01.5Z'),
            datetime(2025, 2, 15, 14, 23, 1, 500000),
        )
        self.assertEqual(
            lfs.parse_hpf_recording_date('2025-02-15T14:23:01.123456789+08:00'),
            datetime(2025, 2, 15, 14, 23, 1, 123456),
        )
        self.assertEqual(
            lfs.parse_hpf_recording_date('02/15/2025 02:23:01 PM'),
            datetime(2025, 2, 15, 14, 23, 1, 0),
        )
        self.assertEqual(
            lfs.parse_hpf_recording_date('02/15/2025 12:05:09.25 AM'),
            datetime(2025, 2, 15, 0, 5, 9, 250000),
        )
        self.assertIsNone(lfs.parse_hpf_recording_date(None))
        self.assertIsNone(lfs.parse_hpf_recording_date('   '))
        self.assertIsNone(lfs.parse_hpf_recording_date('invalid-timestamp'))
        self.assertIsNone(lfs.parse_hpf_recording_date('2025/02/30 14:00:00.1234567'))

    def test_04_float32_division_clock_exact_grid(self) -> None:
        for fs in (2000.0, 2148.1481, 2222.2222):
            n = int(round(25.0 * fs))
            rows = np.arange(n, dtype=np.float32)
            ts = (rows / np.float32(fs)).astype(np.float64)
            # Implant blank NaN rows representing non-sampled padding columns
            ts[500:515] = np.nan
            res = lfs.verify_float32_division_clock(ts, fs=fs)
            self.assertEqual(res['finite_rows'], n - 15)
            self.assertLessEqual(res['max_abs_err_s'], 1e-6)
            self.assertEqual(res['over_tol_count'], 0)
            self.assertEqual(res['first_valid_row'], 0)
            self.assertEqual(res['last_valid_row'], n - 1)

    def test_05_float32_division_clock_rejects_drift_and_nonmonotonic(self) -> None:
        fs = 2148.1481
        n = int(round(25.0 * fs))
        ts = (np.arange(n, dtype=np.float32) / np.float32(fs)).astype(np.float64)

        drifted = ts + np.linspace(0.0, 2.5e-4, n)
        with self.assertRaises(ValueError):
            lfs.verify_float32_division_clock(drifted, fs=fs)

        nonmono = ts.copy()
        nonmono[1200] = nonmono[1198]
        with self.assertRaises(ValueError):
            lfs.verify_float32_division_clock(nonmono, fs=fs)

        with self.assertRaises(ValueError):
            lfs.verify_float32_division_clock([0.0, 0.001], fs=fs)

    def test_06_bad_mask_zero_run_and_blank_ts_kills_m1(self) -> None:
        """15-sample exact-zero dropouts (>=10, < ceil(0.01*fs)=20) must be masked (kills M1)."""
        fs = 2000.0
        clean_emg = _synth_safe_passband_emg(fs=fs, total_sec=20.0, target_rms_uv=50.0)
        clean_ref = lfs.analyze_emg_channel(clean_emg, fs=fs, system='Vicon', unit='uV')
        self.assertEqual(clean_ref['status'], 'VALID')

        # Add realistic 2500 uV DC electrode baseline so unmasked 15-sample 0.0 dropouts
        # create huge cliffs if M1 omits the exact-zero (>=10) detector.
        corrupted = clean_emg + 2500.0
        blank_ts = np.zeros(corrupted.size, dtype=bool)

        # 1) Blank timestamp at sample 2000 + adjacent 15-sample exact 0.0 tail [2001:2016]
        blank_ts[2000] = True
        corrupted[2001:2016] = 0.0

        # 2) Sub-threshold 9-sample exact 0.0 run at [4000:4009] must NOT be flagged in raw_bad_mask
        short_zero_probe = clean_emg.copy()
        short_zero_probe[4000:4009] = 0.0
        bm_short = lfs.build_bad_mask(short_zero_probe, fs=fs)
        self.assertFalse(np.any(bm_short['raw_bad_mask'][4000:4009]))

        # 3) Fifteen standalone 15-sample exact 0.0 sensor dropouts (< 20-sample const threshold!)
        dropout_starts = [5000 + k * 2000 for k in range(15)]
        for s in dropout_starts:
            corrupted[s : s + 15] = 0.0

        bm = lfs.build_bad_mask(corrupted, fs=fs, blank_ts_mask=blank_ts)
        self.assertTrue(np.all(bm['raw_bad_mask'][2000:2016]))
        for s in dropout_starts:
            self.assertTrue(np.all(bm['raw_bad_mask'][s : s + 15]))
        self.assertEqual(bm['n_raw_bad_runs'], 1 + len(dropout_starts))

        res = lfs.analyze_emg_channel(
            corrupted,
            fs=fs,
            system='Vicon',
            unit='uV',
            blank_ts_mask=blank_ts,
        )
        self.assertEqual(res['status'], 'VALID')
        self.assertEqual(res['n_raw_bad_runs'], 1 + len(dropout_starts))
        self.assertAlmostEqual(res['rms_uv'], clean_ref['rms_uv'], delta=0.8)
        self.assertAlmostEqual(res['p95_env_uv'], clean_ref['p95_env_uv'], delta=1.2)

    def test_07_bad_mask_constant_flatline_run(self) -> None:
        fs = 2222.2222
        const_min = int(math.ceil(0.01 * fs - 1e-12))  # 23 samples
        sig = _synth_safe_passband_emg(fs=fs, total_sec=5.0, target_rms_uv=30.0)
        sig[1000 : 1000 + const_min] = 17.25  # exact constant run >= 0.01 s
        sig[3000 : 3000 + 12] = -9.50  # short nonzero constant run < 23 samples

        bm = lfs.build_bad_mask(sig, fs=fs)
        self.assertTrue(np.all(bm['raw_bad_mask'][1000 : 1000 + const_min]))
        self.assertFalse(np.any(bm['raw_bad_mask'][3000 : 3000 + 12]))
        guard = int(round(0.05 * fs))
        self.assertTrue(np.all(bm['guarded_bad_mask'][1000 - guard : 1000 + const_min + guard]))

    def test_08_segmented_filter_and_guard_buffer_prevent_cross_gap_ringing_kills_m2(self) -> None:
        """Segmented filter + +/-0.05s guard must eliminate cross-gap DC step & edge artifacts (kills M2)."""
        fs = 2000.0
        clean_emg = _synth_safe_passband_emg(fs=fs, total_sec=20.0, target_rms_uv=40.0)
        clean_ref = lfs.analyze_emg_channel(clean_emg, fs=fs, system='Vicon', unit='uV')

        corrupted = clean_emg.copy()
        # Massive DC offset step across a 30-sample dropout gap at 10.0 s (sample 20000):
        # +250,000 uV (+0.25 V) before gap, 0.0 inside gap, -250,000 uV (-0.25 V) after gap.
        # Unsegmented cross-gap filtering rings > 1000 uV even beyond 50 ms!
        gap_s, gap_e = 20000, 20030
        corrupted[:gap_s] += 250000.0
        corrupted[gap_s:gap_e] = 0.0
        corrupted[gap_e:] -= 250000.0

        # Also implant non-constant 6000 uV disconnect transients strictly inside the 50 ms
        # (100-sample) guard zones around multiple gaps so removing the +/-0.05 s guard
        # directly leaks huge non-constant edge spikes into clean_mask and p95_env_uv!
        extra_gaps = [(6000, 6025), (12000, 12025), (28000, 28025), (34000, 34025)]
        ramp = np.linspace(500.0, 6500.0, 60)
        corrupted[gap_s - 60 : gap_s] += ramp
        for gs, ge in extra_gaps:
            corrupted[gs - 60 : gs] += ramp
            corrupted[gs:ge] = 0.0

        # Also verify short clean span (< 31 samples) between twin gaps is excluded
        corrupted[15000:15015] = 0.0
        corrupted[15035:15050] = 0.0  # 20-sample span [15015:15035] < 31 samples

        bm = lfs.build_bad_mask(corrupted, fs=fs)
        _, _, short_mask = lfs.segmented_filter(corrupted, bm['raw_bad_mask'], fs=fs, system='Vicon')
        self.assertTrue(np.all(short_mask[15015:15035]))
        self.assertGreater(bm['guarded_bad_fraction'], bm['raw_bad_fraction'] + 0.02)

        res = lfs.analyze_emg_channel(corrupted, fs=fs, system='Vicon', unit='uV')
        self.assertEqual(res['status'], 'VALID')
        self.assertAlmostEqual(res['rms_uv'], clean_ref['rms_uv'], delta=0.8)
        self.assertAlmostEqual(res['p95_env_uv'], clean_ref['p95_env_uv'], delta=1.0)

    def test_09_system_specific_notch_vicon_50hz_and_cortex_60hz_kills_m3(self) -> None:
        """Default analyze_emg_channel must apply system-specific 50/60 Hz notch (kills M3)."""
        cases = (
            ('Vicon', 2000.0, (50.0, 150.0)),
            ('Cortex', 2148.1481, (60.0, 180.0)),
        )
        for system, fs, mains_freqs in cases:
            clean = _synth_safe_passband_emg(fs=fs, total_sec=20.0, target_rms_uv=35.0)
            clean_ref = lfs.analyze_emg_channel(clean, fs=fs, system=system, unit='uV')

            t = np.arange(clean.size, dtype=np.float64) / fs
            hum = (
                150.0 * math.sqrt(2.0) * np.sin(2.0 * np.pi * mains_freqs[0] * t + 0.3)
                + 80.0 * math.sqrt(2.0) * np.cos(2.0 * np.pi * mains_freqs[1] * t + 1.1)
            )
            contaminated = clean + hum

            # Call WITHOUT explicit apply_notch kwarg so default main-analysis path is tested
            res_notched = lfs.analyze_emg_channel(contaminated, fs=fs, system=system, unit='uV')
            res_unnotched = lfs.analyze_emg_channel(
                contaminated,
                fs=fs,
                system=system,
                unit='uV',
                apply_notch=False,
            )

            self.assertEqual(res_notched['status'], 'VALID')
            self.assertTrue(res_notched['apply_notch'])
            self.assertFalse(res_unnotched['apply_notch'])

            # Notched output recovers ground-truth sEMG tightly; unnotched remains elevated
            self.assertAlmostEqual(res_notched['rms_uv'], clean_ref['rms_uv'], delta=0.8)
            self.assertAlmostEqual(res_notched['p95_env_uv'], clean_ref['p95_env_uv'], delta=1.2)
            self.assertGreater(res_unnotched['rms_uv'], 160.0)

            # notch_rms_uv and low_snr_flag must remain invariant across apply_notch=True/False
            self.assertAlmostEqual(res_notched['notch_rms_uv'], res_unnotched['notch_rms_uv'], places=10)
            self.assertEqual(res_notched['low_snr_flag'], res_unnotched['low_snr_flag'])

    def test_10_sliding_50ms_burst_envelope_oracle_and_strict_clean_windows(self) -> None:
        """compute_sliding_rms_envelope matches brute-force loop and excludes any partial-bad window."""
        fs = 1000.0
        rng = np.random.default_rng(20261211)
        z = rng.normal(0.0, 25.0, size=600)
        clean_mask = np.ones(600, dtype=bool)
        clean_mask[250] = False  # single bad sample invalidates w=50 windows overlapping index 250
        z_with_bad_nan = z.copy()
        z_with_bad_nan[250] = np.nan

        env = lfs.compute_sliding_rms_envelope(z_with_bad_nan, clean_mask, fs=fs, win_sec=0.050)
        w = 50
        oracle_vals = [
            math.sqrt(float(np.mean(z[i : i + w] ** 2)))
            for i in range(len(z) - w + 1)
            if np.all(clean_mask[i : i + w])
        ]
        self.assertEqual(len(env), len(oracle_vals))
        self.assertEqual(len(env), (600 - 50 + 1) - 50)
        np.testing.assert_allclose(env, np.asarray(oracle_vals), rtol=1e-12, atol=1e-12)

        with self.assertRaises(ValueError):
            lfs.compute_sliding_rms_envelope(z[:20], clean_mask[:20], fs=fs, win_sec=0.050)

    def test_11_ballistic_burst_quantiles_and_gain_unit_invariance(self) -> None:
        """Ballistic flick bursts satisfy P95_env >> RMS > P50_env and scale-invariant Burst_Tonic_Ratio."""
        fs = 2000.0
        n = int(round(20.0 * fs))
        t = np.arange(n, dtype=np.float64) / fs
        # 150 ms high-amplitude bursts (88 uV) every 1.0 s over a quiet 22 uV tonic baseline
        in_burst = np.mod(t, 1.0) < 0.15
        env_profile = np.where(in_burst, 88.0, 22.0)
        sig_uv = _synth_safe_passband_emg(fs=fs, total_sec=20.0, envelope=env_profile)

        res_base = lfs.analyze_emg_channel(sig_uv, fs=fs, system='Vicon', unit='uV')
        self.assertEqual(res_base['status'], 'VALID')
        self.assertFalse(res_base['low_snr_flag'])
        self.assertGreater(res_base['p95_env_uv'], 2.0 * res_base['rms_uv'])
        self.assertGreater(res_base['rms_uv'], 1.5 * res_base['p50_env_uv'])
        self.assertAlmostEqual(
            res_base['iemg_uv_s'],
            20.0 * res_base['mav_uv'],
            places=10,
        )

        # Multiply signal by arbitrary channel gain x12.5: ratio must be invariant to < 1e-12
        gain = 12.5
        res_scaled = lfs.analyze_emg_channel(sig_uv * gain, fs=fs, system='Vicon', unit='uV')
        rel_err_ratio = abs(res_scaled['burst_tonic_ratio'] - res_base['burst_tonic_ratio']) / res_base['burst_tonic_ratio']
        self.assertLess(rel_err_ratio, 1e-12)
        self.assertLess(
            abs(math.log2(res_scaled['burst_tonic_ratio']) - math.log2(res_base['burst_tonic_ratio'])),
            1e-12,
        )
        self.assertLess(abs(res_scaled['rms_uv'] / res_base['rms_uv'] - gain) / gain, 1e-12)
        self.assertLess(abs(res_scaled['p95_env_uv'] / res_base['p95_env_uv'] - gain) / gain, 1e-12)

        # Verify unit conversions ('V', 'mV', 'µV', 'μV') yield identical microvolt metrics
        res_v = lfs.analyze_emg_channel(sig_uv * 1e-6, fs=fs, system='Vicon', unit='V')
        res_mv = lfs.analyze_emg_channel(sig_uv * 1e-3, fs=fs, system='Vicon', unit='mV')
        res_mu = lfs.analyze_emg_channel(sig_uv, fs=fs, system='Vicon', unit='µV')
        res_greek_mu = lfs.analyze_emg_channel(sig_uv, fs=fs, system='Vicon', unit='μV')
        for alt in (res_v, res_mv, res_mu, res_greek_mu):
            self.assertAlmostEqual(alt['rms_uv'], res_base['rms_uv'], delta=1e-9)
            self.assertAlmostEqual(alt['p95_env_uv'], res_base['p95_env_uv'], delta=1e-9)

    def test_12_rejection_gates_and_low_snr_flags(self) -> None:
        fs = 2000.0
        base = _synth_safe_passband_emg(fs=fs, total_sec=20.0, target_rms_uv=30.0)

        # 1) Unknown unit -> REJECTED / UNKNOWN_SIGNAL_UNIT
        res_unit = lfs.analyze_emg_channel(base, fs=fs, system='Vicon', unit='raw_counts')
        self.assertEqual(res_unit['status'], 'REJECTED')
        self.assertEqual(res_unit['reason'], 'UNKNOWN_SIGNAL_UNIT')
        self.assertFalse(res_unit['low_snr_flag'])
        self.assertTrue(math.isnan(res_unit['rms_uv']))

        # 2) Gate 1: > 5% raw bad fraction -> RAW_BAD_FRACTION_GE_5PCT
        sig_6pct = base.copy()
        sig_6pct[5000:7500] = 0.0  # 2500 / 40000 = 6.25% >= 5%
        res_g1 = lfs.analyze_emg_channel(sig_6pct, fs=fs, system='Vicon', unit='uV')
        self.assertEqual(res_g1['status'], 'INSUFFICIENT_CLEAN_SUPPORT')
        self.assertEqual(res_g1['reason'], 'RAW_BAD_FRACTION_GE_5PCT')

        # 3) Gate 2: raw_bad < 5%, but +/-50ms guard buffers reduce clean_fraction < 50%
        blank_dense = np.zeros(base.size, dtype=bool)
        blank_dense[150::300] = True  # 133 samples = 0.33% raw bad, each expands to 201 samples -> ~67% guarded
        res_g2 = lfs.analyze_emg_channel(base, fs=fs, system='Vicon', unit='uV', blank_ts_mask=blank_dense)
        self.assertEqual(res_g2['status'], 'INSUFFICIENT_CLEAN_SUPPORT')
        self.assertEqual(res_g2['reason'], 'CLEAN_FRACTION_BELOW_50PCT')

        # 4) Envelope gate: raw_bad < 5% and clean_fraction >= 50%, but clean 50ms windows < 50%.
        # SPEC §3.2(2): ONLY the envelope metrics become NaN; the channel passed §3.1(4) and stays
        # VALID with RMS / MAV / iEMG / LOW_SNR intact (DECISIONS D005).
        blank_med = np.zeros(base.size, dtype=bool)
        blank_med[220::440] = True  # ~91 pulses -> ~54.3% clean samples, but ~32% clean 50ms windows
        res_g3 = lfs.analyze_emg_channel(base, fs=fs, system='Vicon', unit='uV', blank_ts_mask=blank_med)
        res_ok = lfs.analyze_emg_channel(base, fs=fs, system='Vicon', unit='uV')
        w_g3 = int(round(0.050 * fs))
        self.assertGreaterEqual(res_g3['clean_fraction'], 0.50)
        self.assertLess(
            res_g3['n_clean_burst_windows'],
            max(10, math.ceil(0.50 * (base.size - w_g3 + 1))),
        )
        self.assertEqual(res_g3['status'], 'VALID')
        self.assertEqual(res_g3['reason'], 'OK')
        self.assertEqual(res_g3['envelope_status'], 'INSUFFICIENT_CLEAN_BURST_WINDOWS')
        self.assertEqual(res_ok['envelope_status'], 'OK')
        for env_key in ('p95_env_uv', 'p90_env_uv', 'p50_env_uv', 'burst_tonic_ratio'):
            self.assertTrue(math.isnan(res_g3[env_key]), env_key)
        self.assertTrue(math.isfinite(res_g3['rms_uv']))
        self.assertLess(abs(res_g3['rms_uv'] / res_ok['rms_uv'] - 1.0), 0.03)
        self.assertAlmostEqual(res_g3['iemg_uv_s'], 20.0 * res_g3['mav_uv'], places=10)
        self.assertFalse(res_g3['low_snr_flag'])
        self.assertTrue(math.isfinite(res_g3['notch_rms_uv']))

        # 5) Low-SNR flag from amplitude < 5.0 uV
        quiet = _synth_safe_passband_emg(fs=fs, total_sec=20.0, target_rms_uv=2.4)
        res_quiet = lfs.analyze_emg_channel(quiet, fs=fs, system='Vicon', unit='uV')
        self.assertEqual(res_quiet['status'], 'VALID')
        self.assertTrue(res_quiet['low_snr_flag'])
        self.assertLess(res_quiet['notch_rms_uv'], 5.0)

        # 6) Low-SNR flag from bandpass_power_fraction < 0.15 (large 3 Hz out-of-band drift)
        t = np.arange(base.size, dtype=np.float64) / fs
        drifty = _synth_safe_passband_emg(fs=fs, total_sec=20.0, target_rms_uv=15.0) + (
            120.0 * np.sin(2.0 * np.pi * 3.0 * t)
        )
        res_drift = lfs.analyze_emg_channel(drifty, fs=fs, system='Vicon', unit='uV')
        self.assertEqual(res_drift['status'], 'VALID')
        self.assertLess(res_drift['bandpass_power_fraction'], 0.15)
        self.assertTrue(res_drift['low_snr_flag'])

    def test_13_largeflick_kinematics_20s_ballistic_trajectory(self) -> None:
        fs = 200.0
        pts_mm, res_ok, _ = _synth_ballistic_mouse_points(fs=fs, total_sec=20.5)

        kin = lfk.compute_largeflick_kinematics(
            pts_mm,
            res_ok,
            fs=fs,
            start_1based=1,
            length_to_mm=1.0,
            seconds=20,
            return_arrays=True,
        )
        self.assertEqual(kin['status'], 'VALID_KINEMATICS')
        self.assertEqual(kin['reason'], 'OK')
        self.assertAlmostEqual(kin['fs_hz'], fs, places=9)
        self.assertAlmostEqual(kin['exposure_s'], 3999.0 / 200.0, places=9)
        self.assertAlmostEqual(
            kin['total_path_mm'],
            kin['mean_speed_mm_s'] * kin['exposure_s'],
            places=6,
        )
        self.assertGreater(kin['peak_speed_p95_mm_s'], 300.0)
        self.assertGreater(kin['peak_speed_p95_mm_s'], kin['mean_speed_mm_s'])
        self.assertGreater(kin['low_speed_fraction_50'], 0.55)
        self.assertLess(kin['low_speed_fraction_50'], 0.85)
        self.assertLessEqual(kin['low_speed_fraction_25'], kin['low_speed_fraction_50'])
        self.assertLessEqual(kin['low_speed_fraction_50'], kin['low_speed_fraction_100'])
        self.assertLessEqual(kin['low_speed_fraction_100'], kin['low_speed_fraction_150'])
        self.assertEqual(len(kin['speed']), 3999)
        self.assertEqual(len(kin['moving_mask_50']), 3999)

        # Unit scaling equivalence: cm points with length_to_mm=10.0 match mm points identically
        kin_cm = lfk.compute_largeflick_kinematics(
            pts_mm / 10.0,
            res_ok,
            fs=fs,
            start_1based=1,
            length_to_mm=10.0,
            seconds=20,
        )
        self.assertAlmostEqual(kin_cm['mean_speed_mm_s'], kin['mean_speed_mm_s'], places=9)
        self.assertAlmostEqual(kin_cm['peak_speed_p95_mm_s'], kin['peak_speed_p95_mm_s'], places=9)

    def test_14_largeflick_kinematics_rejects_nan_negative_residual_and_short_duration(self) -> None:
        fs = 200.0
        pts, res, _ = _synth_ballistic_mouse_points(fs=fs, total_sec=20.5)

        pts_nan = pts.copy()
        pts_nan[1200, 1, 0] = np.nan
        out_nan = lfk.compute_largeflick_kinematics(pts_nan, res, fs=fs, start_1based=1, length_to_mm=1.0)
        self.assertEqual(out_nan['status'], 'KINEMATICS_UNAVAILABLE')
        self.assertTrue(math.isnan(out_nan['mean_speed_mm_s']))

        res_neg = res.copy()
        res_neg[800, 2] = -1.0
        out_neg = lfk.compute_largeflick_kinematics(pts, res_neg, fs=fs, start_1based=1, length_to_mm=1.0)
        self.assertEqual(out_neg['status'], 'KINEMATICS_UNAVAILABLE')
        self.assertTrue(math.isnan(out_neg['peak_speed_p95_mm_s']))

        # Recording shorter than 20.0 s window
        out_short = lfk.compute_largeflick_kinematics(
            pts[:3000],
            res[:3000],
            fs=fs,
            start_1based=1,
            length_to_mm=1.0,
            return_arrays=True,
        )
        self.assertEqual(out_short['status'], 'KINEMATICS_UNAVAILABLE')
        self.assertEqual(len(out_short['speed']), 0)

    def test_15_read_c3d_mouse_points_synthetic_vicon_and_cortex(self) -> None:
        pts, res, _ = _synth_ballistic_mouse_points(fs=200.0, total_sec=1.0)
        n_frames = pts.shape[0]
        with tempfile.TemporaryDirectory() as tmpdir:
            for system, labels in (
                ('Vicon', ['Subj:WRIST', 'Subj:MOS1', 'Subj:MOS2', 'Subj:MOS3']),
                ('Cortex', ['M1', 'OTHER', 'M2', 'M3']),
            ):
                c = ezc3d.c3d()
                c['parameters']['POINT']['RATE']['value'] = [200.0]
                c['parameters']['POINT']['UNITS']['value'] = ['mm']
                c['parameters']['POINT']['LABELS']['value'] = labels
                data_pts = np.ones((4, 4, n_frames), dtype=np.float64)
                mouse_idx = [1, 2, 3] if system == 'Vicon' else [0, 2, 3]
                for m_k, col in enumerate(mouse_idx):
                    data_pts[:3, col, :] = pts[:, m_k, :].T
                c['data']['points'] = data_pts
                c['data']['meta_points']['residuals'] = np.full((1, 4, n_frames), 0.2, dtype=np.float64)

                c3d_file = Path(tmpdir) / f'synth_{system.lower()}.c3d'
                c.write(str(c3d_file))

                loaded = lfk.read_c3d_mouse_points(c3d_file, system=system)
                self.assertEqual(loaded['fs'], 200.0)
                self.assertEqual(loaded['length_to_mm'], 1.0)
                self.assertEqual(loaded['mouse_indices'], mouse_idx)
                np.testing.assert_allclose(loaded['points'], pts, rtol=1e-5, atol=1e-5)
                self.assertTrue(np.all(loaded['residuals'] >= 0.0))

    def test_16_vicon_phase_split_emg_flick_vs_settle(self) -> None:
        fm = 200.0
        fa = 2000.0
        ratio = 10
        pts, res, _ = _synth_ballistic_mouse_points(fs=fm, total_sec=20.0)
        kin = lfk.compute_largeflick_kinematics(
            pts,
            res,
            fs=fm,
            start_1based=1,
            length_to_mm=1.0,
            seconds=20,
            return_arrays=True,
        )
        self.assertEqual(kin['status'], 'VALID_KINEMATICS')

        # Build synchronized 20.0 s analog sEMG: 160 uV during core high-speed flick [0.05, 0.25) s,
        # 20 uV during terminal settle
        n_analog = int(round(20.0 * fa))
        t_analog = np.arange(n_analog, dtype=np.float64) / fa
        phase_mod = np.mod(t_analog, 1.0)
        in_flick_analog = (phase_mod >= 0.05) & (phase_mod < 0.25)
        env_analog = np.where(in_flick_analog, 160.0, 20.0)
        raw_emg = _synth_safe_passband_emg(fs=fa, total_sec=20.0, envelope=env_analog)

        emg_res = lfs.analyze_emg_channel(
            raw_emg,
            fs=fa,
            system='Vicon',
            unit='uV',
            return_arrays=True,
        )
        self.assertEqual(emg_res['status'], 'VALID')

        phase = lfk.compute_vicon_phase_emg(
            z_uv=emg_res['z_uv'],
            clean_mask=emg_res['clean_mask'],
            fa=fa,
            fm=fm,
            ratio=ratio,
            moving_mask_50=kin['moving_mask_50'],
            min_phase_sec=0.5,
        )
        self.assertEqual(phase['status'], 'VALID_PHASE')
        self.assertEqual(phase['reason'], 'OK')
        self.assertGreater(phase['flick_clean_s'], 3.0)
        self.assertGreater(phase['settle_clean_s'], 10.0)
        self.assertGreater(phase['flick_rms_uv'], 125.0)
        self.assertLess(phase['settle_rms_uv'], 45.0)
        self.assertGreater(phase['log2_flick_to_settle'], 1.8)

        # Insufficient phase support when flick mask has < 0.5 s clean duration
        tiny_moving = np.zeros_like(kin['moving_mask_50'], dtype=bool)
        tiny_moving[:40] = True  # 40 / 200 Hz = 0.20 s < 0.50 s
        phase_short = lfk.compute_vicon_phase_emg(
            z_uv=emg_res['z_uv'],
            clean_mask=emg_res['clean_mask'],
            fa=fa,
            fm=fm,
            ratio=ratio,
            moving_mask_50=tiny_moving,
            min_phase_sec=0.5,
        )
        self.assertEqual(phase_short['status'], 'INSUFFICIENT_PHASE_SUPPORT')
        self.assertEqual(phase_short['reason'], 'PHASE_CLEAN_DURATION_BELOW_MIN')
        self.assertTrue(math.isnan(phase_short['log2_flick_to_settle']))

        # Clock ratio mismatch raises ValueError
        with self.assertRaises(ValueError):
            lfk.compute_vicon_phase_emg(
                z_uv=emg_res['z_uv'],
                clean_mask=emg_res['clean_mask'],
                fa=2148.1481,
                fm=fm,
                ratio=ratio,
                moving_mask_50=kin['moving_mask_50'],
            )


if __name__ == '__main__':
    unittest.main()
