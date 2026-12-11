"""Pure-synthetic unit tests for gridshot_jasa_signal.py (SPEC.md §§2, 3, 4, 7).

All signals, timestamps, gaps, and interference waveforms are 100% synthetic.
No real participant IDs, filenames, or study values are read or referenced.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import integrate, signal, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import gridshot_jasa_signal as gjs


def _synth_fatigue_bandpass_noise(
    fs: float,
    total_sec: float = 150.0,
    f0_hz: float = 136.0,
    mdf_slope_pct_min: float = -10.0,
    rms_slope_pct_min: float = 15.0,
    base_rms_v: float = 1.0e-4,
    half_bw_hz: float = 8.0,
    seed: int = 20261211,
) -> np.ndarray:
    """Synthesize 150s stochastic bandpass noise with linear MDF and RMS trajectories.

    Trajectories are anchored at t0 = 0.25 min (median center of first 30s baseline epochs),
    so baseline-normalized OLS slopes equal mdf_slope_pct_min and rms_slope_pct_min.
    """
    n = int(round(total_sec * fs))
    t_s = np.arange(n, dtype=np.float64) / fs
    t_min = t_s / 60.0
    t0_min = 0.25

    rng = np.random.default_rng(seed)
    lp_sos = signal.butter(4, half_bw_hz, btype='lowpass', fs=fs, output='sos')
    w_i = signal.sosfiltfilt(lp_sos, rng.standard_normal(n))
    w_q = signal.sosfiltfilt(lp_sos, rng.standard_normal(n))
    # Normalize quadrature baseband noise so instantaneous RMS is ~1.0.
    base_std = math.sqrt(0.5 * (float(np.mean(w_i * w_i)) + float(np.mean(w_q * w_q))))
    w_i /= base_std
    w_q /= base_std

    # Instantaneous center frequency f(t) = f0 * (1 + s_f * (t_min - t0_min))
    # Phase integral: 2*pi * int_0^t f(tau) d tau
    s_f_per_s = (mdf_slope_pct_min / 100.0) / 60.0
    f_at_0 = f0_hz * (1.0 - (mdf_slope_pct_min / 100.0) * t0_min)
    phase = 2.0 * np.pi * (f_at_0 * t_s + 0.5 * f0_hz * s_f_per_s * t_s * t_s)

    carrier = w_i * np.cos(phase) - w_q * np.sin(phase)
    env = base_rms_v * (1.0 + (rms_slope_pct_min / 100.0) * (t_min - t0_min))
    return env * carrier


def _synth_deterministic_multitone_fatigue(
    fs: float,
    total_sec: float = 150.0,
    f0_hz: float = 138.0,
    mdf_slope_pct_min: float = -10.0,
    rms_slope_pct_min: float = 15.0,
    base_rms_v: float = 1.0e-4,
) -> np.ndarray:
    """Rate-independent continuous analytical multitone cluster for cross-fs testing."""
    n = int(round(total_sec * fs))
    t_s = np.arange(n, dtype=np.float64) / fs
    t_min = t_s / 60.0
    t0_min = 0.25

    s_f_per_s = (mdf_slope_pct_min / 100.0) / 60.0
    f_at_0 = f0_hz * (1.0 - (mdf_slope_pct_min / 100.0) * t0_min)
    base_phase = 2.0 * np.pi * (f_at_0 * t_s + 0.5 * f0_hz * s_f_per_s * t_s * t_s)

    offsets_hz = np.array([-4.0, -2.5, -1.0, 0.0, 1.0, 2.5, 4.0], dtype=np.float64)
    phases0 = np.array([0.1, 1.3, 2.4, 0.7, 3.9, 5.1, 4.2], dtype=np.float64)
    sig = np.zeros(n, dtype=np.float64)
    for df, ph0 in zip(offsets_hz, phases0):
        sig += np.cos(base_phase + 2.0 * np.pi * df * t_s + ph0)
    # Unit-RMS scaling for sum of M equal-amplitude cosines: sqrt(M / 2)
    sig /= math.sqrt(len(offsets_hz) / 2.0)
    env = base_rms_v * (1.0 + (rms_slope_pct_min / 100.0) * (t_min - t0_min))
    return env * sig


def _oracle_epoch_welch_mdf_mnf(
    seg: np.ndarray,
    fs: float,
    welch_sec: float = 1.0,
    welch_step_sec: float = 0.5,
    psd_band_hz: tuple[float, float] = (20.0, 450.0),
) -> tuple[float, float, float]:
    """Independent oracle using scipy.signal.welch and manual linear-interpolated MDF."""
    n_seg = int(round(welch_sec * fs))
    step = int(round(welch_step_sec * fs))
    noverlap = n_seg - step
    f, pxx = signal.welch(
        seg,
        fs=fs,
        window='hann',
        nperseg=n_seg,
        noverlap=noverlap,
        detrend='constant',
        return_onesided=True,
        scaling='density',
    )
    mask = (f >= psd_band_hz[0]) & (f <= psd_band_hz[1])
    fb = f[mask]
    pb = pxx[mask]
    mnf = float(np.sum(fb * pb) / np.sum(pb))
    cum = np.concatenate(([0.0], integrate.cumulative_trapezoid(pb, fb)))
    half = 0.5 * float(cum[-1])
    mdf = float(np.interp(half, cum, fb))
    rms = float(np.sqrt(np.mean(seg * seg)))
    return rms, mdf, mnf


class GridShotJasaSignalTests(unittest.TestCase):
    def test_constants_and_spec_params(self) -> None:
        self.assertEqual(len(gjs.PRIMARY_MUSCLES), 6)
        self.assertEqual(len(gjs.SECONDARY_MUSCLES), 2)
        self.assertEqual(gjs.ALL_MUSCLES, gjs.PRIMARY_MUSCLES + gjs.SECONDARY_MUSCLES)
        self.assertEqual(gjs.SPEC_PARAMS['total_sec'], 150.0)
        self.assertEqual(gjs.SPEC_PARAMS['epoch_sec_primary'], 10.0)
        self.assertEqual(gjs.SPEC_PARAMS['epoch_sec_sens'], 5.0)
        self.assertEqual(gjs.SPEC_PARAMS['welch_sec'], 1.0)
        self.assertEqual(gjs.SPEC_PARAMS['welch_step_sec'], 0.5)
        self.assertEqual(gjs.SPEC_PARAMS['guard_s'], 0.05)
        self.assertEqual(gjs.SPEC_PARAMS['zero_min_samples'], 10)
        self.assertEqual(gjs.SPEC_PARAMS['const_min_s'], 0.01)
        self.assertEqual(gjs.SPEC_PARAMS['f32_tol_s'], 1e-4)
        self.assertEqual(gjs.SPEC_PARAMS['max_raw_bad_frac'], 0.05)
        self.assertEqual(gjs.SPEC_PARAMS['min_epoch_valid_frac'], 0.50)
        self.assertEqual(gjs.SPEC_PARAMS['min_epoch_welch_frac'], 0.50)
        self.assertEqual(gjs.SPEC_PARAMS['min_valid_epochs_10s'], 10)
        self.assertEqual(gjs.SPEC_PARAMS['min_end_epochs_10s'], 2)
        self.assertEqual(gjs.SPEC_PARAMS['low_snr_bp_frac'], 0.15)
        self.assertEqual(gjs.SPEC_PARAMS['low_snr_rms_uv'], 5.0)
        self.assertEqual(gjs.SPEC_PARAMS['psd_band_hz'], (20.0, 450.0))
        self.assertEqual(gjs.SPEC_PARAMS['bandpass_hz'], [20.0 / 0.802, 450.0 / 0.802])
        self.assertEqual(gjs.SPEC_PARAMS['filter_order'], 2)
        self.assertEqual(gjs.SPEC_PARAMS['padlen'], 15)
        self.assertEqual(gjs.SPEC_PARAMS['min_segment_samples'], 31)
        self.assertEqual(gjs.SPEC_PARAMS['method_status'], 'provisional')

    def test_verify_float32_division_clock_187s_pass_and_drift_reject(self) -> None:
        # Scenario 4: Legal 187s float32_division timestamps (including blanks & trailing NaNs)
        for fs in (2148.15, 2222.22):
            n = int(round(187.0 * fs))
            rows = np.arange(n, dtype=np.float32)
            ts = (rows / np.float32(fs)).astype(np.float64)
            # Add small float32 decimal-rounding jitter (~2e-5 s < 1e-4 s) plus internal & trailing NaNs
            ts_rounded = np.round(ts, 5)
            ts_rounded[1000:1016] = np.nan
            ts_rounded[50000:50044] = np.nan
            ts_rounded[-25:] = np.nan

            out = gjs.verify_float32_division_clock(ts_rounded, fs=fs)
            self.assertEqual(out['finite_rows'], n - 16 - 44 - 25)
            self.assertEqual(out['over_tol_count'], 0)
            self.assertLessEqual(out['max_abs_err_s'], 1e-4)
            self.assertEqual(out['first_valid_row'], 0)
            self.assertEqual(out['last_valid_row'], n - 26)

            # Real linear clock drift (> 1e-4 s at 187 s) MUST be rejected
            drifted = (rows / np.float32(fs)).astype(np.float64) * (1.0 + 2.0e-6)  # ~3.74e-4 s at 187 s
            with self.assertRaisesRegex(ValueError, 'CLOCK_EXCEEDS_FLOAT32_TOLERANCE'):
                gjs.verify_float32_division_clock(drifted, fs=fs)

        # Non-monotonic timestamps
        bad_mono = np.array([0.0, 0.0005, 0.0010, 0.0009, 0.0020], dtype=np.float64)
        with self.assertRaisesRegex(ValueError, 'NON_MONOTONIC_TIMESTAMPS'):
            gjs.verify_float32_division_clock(bad_mono, fs=2000.0)

        # Invalid clock inputs (<3 finite or fs<=0)
        with self.assertRaisesRegex(ValueError, 'INVALID_CLOCK_INPUT'):
            gjs.verify_float32_division_clock(np.array([0.0, 0.0005, np.nan]), fs=2000.0)
        with self.assertRaisesRegex(ValueError, 'INVALID_CLOCK_INPUT'):
            gjs.verify_float32_division_clock(np.array([0.0, 0.0005, 0.0010]), fs=0.0)

    def test_build_bad_mask_components_and_guard_clamping(self) -> None:
        fs = 2000.0
        n = 4000
        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 1e-4, size=n)
        # Ensure no accidental exact zeros or equal adjacent samples
        x[x == 0.0] = 1e-6

        # 9 exact zeros -> below zero_min_samples=10, must NOT be masked
        x[200:209] = 0.0
        # 10 exact zeros -> MUST be masked
        x[500:510] = 0.0
        # 19 identical non-zero samples -> below ceil(0.01*2000)=20, must NOT be masked
        x[1000:1019] = 7.5e-5
        # 20 identical non-zero samples -> MUST be masked
        x[1500:1520] = 7.5e-5
        # Nonfinite sample near right boundary to test clamping
        x[n - 10] = np.nan
        # Blank timestamp mask near left boundary to test clamping
        blank = np.zeros(n, dtype=bool)
        blank[5:12] = True

        res = gjs.build_bad_mask(x, fs=fs, blank_ts_mask=blank)
        raw = res['raw_bad_mask']
        guarded = res['guarded_bad_mask']

        self.assertFalse(np.any(raw[200:209]))
        self.assertTrue(np.all(raw[500:510]))
        self.assertFalse(np.any(raw[1000:1019]))
        self.assertTrue(np.all(raw[1500:1520]))
        self.assertTrue(raw[n - 10])
        self.assertTrue(np.all(raw[5:12]))

        self.assertEqual(res['raw_bad_runs'], [(5, 12), (500, 510), (1500, 1520), (n - 10, n - 9)])
        self.assertEqual(res['n_raw_bad_runs'], 4)
        self.assertAlmostEqual(res['max_raw_bad_run_ms'], 20.0 * 1000.0 / fs, places=12)

        # Guard = round(0.05 * 2000) = 100 samples each side, clamped to [0, n]
        self.assertTrue(np.all(guarded[0:112]))
        self.assertFalse(guarded[112])
        self.assertTrue(np.all(guarded[400:610]))
        self.assertFalse(guarded[399])
        self.assertFalse(guarded[610])
        self.assertTrue(np.all(guarded[1400:1620]))
        self.assertTrue(np.all(guarded[n - 110 : n]))

    def test_segmented_filter_isolation_and_short_span_mask(self) -> None:
        fs = 2000.0
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1e-4, size=2000)
        raw_bad = np.zeros(2000, dtype=bool)
        # Gap 1: [500, 520), then short clean span of length 30: [520, 550), then Gap 2: [550, 570)
        # Then clean span of length 31: [570, 601), then Gap 3: [601, 620)
        raw_bad[500:520] = True
        raw_bad[550:570] = True
        raw_bad[601:620] = True
        # Inject extreme NaN/huge values inside bad gaps to prove filter NEVER touches bad gaps
        x[500:520] = np.nan
        x[550:570] = 1.0e9
        x[601:620] = -1.0e9

        bp, fin, short_mask = gjs.segmented_filter(x, raw_bad, fs=fs, system='Vicon', apply_notch=True)

        # Short span [520, 550) (len 30) marked short and left 0.0
        self.assertTrue(np.all(short_mask[520:550]))
        self.assertFalse(np.any(short_mask[:520]))
        self.assertFalse(np.any(short_mask[550:]))
        np.testing.assert_array_equal(bp[520:550], np.zeros(30))
        np.testing.assert_array_equal(fin[520:550], np.zeros(30))
        # Bad spans stay 0.0
        np.testing.assert_array_equal(fin[raw_bad], np.zeros(int(np.sum(raw_bad))))

        # Clean span [570, 601) (len 31) IS filtered and matches standalone filtering to machine precision
        bp_ref, fin_ref, short_ref = gjs.segmented_filter(
            x[570:601], np.zeros(31, dtype=bool), fs=fs, system='Vicon', apply_notch=True
        )
        self.assertFalse(np.any(short_ref))
        np.testing.assert_allclose(bp[570:601], bp_ref, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(fin[570:601], fin_ref, rtol=1e-13, atol=1e-15)

        # Clean span [620, 2000) matches standalone filtering with zero cross-gap contamination
        bp_tail, fin_tail, _ = gjs.segmented_filter(
            x[620:], np.zeros(2000 - 620, dtype=bool), fs=fs, system='Vicon', apply_notch=True
        )
        np.testing.assert_allclose(bp[620:], bp_tail, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(fin[620:], fin_tail, rtol=1e-13, atol=1e-15)

        # Finite-only zero-step gap (no NaNs): segmented filtering must not ring across exact-zero gap
        x_zero_gap = 1.0e-3 + rng.normal(0.0, 1e-4, size=2000)
        x_zero_gap[800:830] = 0.0
        raw_zero = np.zeros(2000, dtype=bool)
        raw_zero[800:830] = True
        bp_zg, fin_zg, _ = gjs.segmented_filter(x_zero_gap, raw_zero, fs=fs, system='Cortex', apply_notch=True)
        bp_right, fin_right, _ = gjs.segmented_filter(
            x_zero_gap[830:], np.zeros(2000 - 830, dtype=bool), fs=fs, system='Cortex', apply_notch=True
        )
        np.testing.assert_allclose(bp_zg[830:], bp_right, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(fin_zg[830:], fin_right, rtol=1e-13, atol=1e-15)

        with self.assertRaises(ValueError):
            gjs.segmented_filter(x, raw_bad, fs=fs, system='UnknownSystem')
        with self.assertRaises(ValueError):
            gjs.segmented_filter(x, raw_bad, fs=1000.0, system='Vicon')

    def test_welch_psd_mdf_mnf_exact_oracle_even_and_odd_nseg(self) -> None:
        # Scenario 6: Independent scipy.signal.welch oracle match (rtol=1e-9, atol=1e-9)
        for fs in (2000.0, 2149.0):  # even n_seg=2000 and odd n_seg=2149
            total_sec = 30.0
            n = int(round(total_sec * fs))
            rng = np.random.default_rng(int(fs))
            bp_sos = signal.butter(2, [20.0 / 0.802, 450.0 / 0.802], btype='bandpass', fs=fs, output='sos')
            z = signal.sosfiltfilt(bp_sos, rng.normal(0.0, 1e-4, size=n))
            bad = np.zeros(n, dtype=bool)

            epochs = gjs.compute_epoch_metrics(z, bad, fs=fs, total_sec=total_sec, epoch_sec=10.0)
            self.assertEqual(len(epochs), 3)
            for k, ep in enumerate(epochs):
                w_lo = int(round(k * 10.0 * fs))
                w_hi = min(n, int(round((k + 1) * 10.0 * fs)))
                o_rms, o_mdf, o_mnf = _oracle_epoch_welch_mdf_mnf(z[w_lo:w_hi], fs=fs)
                self.assertTrue(ep['valid_epoch'])
                self.assertEqual(ep['n_total_welch'], 19)
                self.assertEqual(ep['n_clean_welch'], 19)
                np.testing.assert_allclose(ep['rms'], o_rms, rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(ep['mdf_hz'], o_mdf, rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(ep['mnf_hz'], o_mnf, rtol=1e-9, atol=1e-9)

        # Boundary check on epoch clean Welch count (10/19 valid vs 9/19 invalid) and RMS valid fraction
        fs = 2000.0
        n = int(20.0 * fs)
        rng = np.random.default_rng(123)
        z = rng.normal(0.0, 1e-4, size=n)
        bad = np.zeros(n, dtype=bool)
        # In epoch 0 [0, 20000): corrupt sample 9000 -> kills Welch starts from 7001..9000 ->
        # starts 0,1000,...,7000 (8 clean) + 10000,...,18000 (9 clean) = 17 clean.
        # To leave exactly 9 clean Welch segments (< ceil(0.5*19)=10), corrupt 5.5s..10.0s?
        # Even cleaner: corrupt [0, 9500) -> 47.5% bad (valid_sample_frac=0.525 >= 0.50),
        # clean starts are 10000, 11000, ..., 18000 -> 9 clean Welch segments (< 10)!
        bad[0:9500] = True
        # In epoch 1 [20000, 40000): corrupt [20000, 29000) -> 45% bad (valid_sample_frac=0.55 >= 0.50),
        # clean starts are 29000, 30000, ..., 38000 -> 10 clean Welch segments (>= 10)!
        # Put huge values inside masked region to prove RMS strictly excludes guarded_bad_mask samples.
        bad[20000:29000] = True
        z[20000:29000] = 10.0

        epochs = gjs.compute_epoch_metrics(z, bad, fs=fs, total_sec=20.0, epoch_sec=10.0)
        self.assertTrue(epochs[0]['valid_rms'])
        self.assertEqual(epochs[0]['n_clean_welch'], 9)
        self.assertFalse(epochs[0]['valid_spectral'])
        self.assertIsNone(epochs[0]['mdf_hz'])
        self.assertFalse(epochs[0]['valid_epoch'])

        self.assertTrue(epochs[1]['valid_rms'])
        expected_rms_1 = float(np.sqrt(np.mean(z[29000:40000] ** 2)))
        np.testing.assert_allclose(epochs[1]['rms'], expected_rms_1, rtol=1e-12, atol=1e-15)
        self.assertEqual(epochs[1]['n_clean_welch'], 10)
        self.assertTrue(epochs[1]['valid_spectral'])
        self.assertTrue(epochs[1]['valid_epoch'])

    def test_classify_jasa_quadrant_all_cases(self) -> None:
        self.assertEqual(gjs.classify_jasa_quadrant(5.0, -3.0), 'Fatigue')
        self.assertEqual(gjs.classify_jasa_quadrant(5.0, 3.0), 'Force_Increase')
        self.assertEqual(gjs.classify_jasa_quadrant(-5.0, 3.0), 'Force_Decrease')
        self.assertEqual(gjs.classify_jasa_quadrant(-5.0, -3.0), 'Recovery')
        self.assertEqual(gjs.classify_jasa_quadrant(0.0, -3.0), 'Boundary')
        self.assertEqual(gjs.classify_jasa_quadrant(5.0, 0.0), 'Boundary')
        self.assertEqual(gjs.classify_jasa_quadrant(float('nan'), -3.0), 'Boundary')
        self.assertEqual(gjs.classify_jasa_quadrant(None, -3.0), 'Boundary')

    def test_synthetic_fatigue_minus10_mdf_plus15_rms_and_slope_oracle(self) -> None:
        # Scenario 1: Synthetic 150s bandpass noise (-10%/min MDF, +15%/min RMS)
        fs = 2000.0
        x = _synth_fatigue_bandpass_noise(
            fs=fs,
            total_sec=150.0,
            f0_hz=136.0,
            mdf_slope_pct_min=-10.0,
            rms_slope_pct_min=15.0,
            base_rms_v=1.0e-4,
            half_bw_hz=8.0,
            seed=20261211,
        )
        res = gjs.fit_jasa_channel(x, fs=fs, system='Vicon', apply_notch=True, epoch_sec=10.0, unit='V')

        self.assertEqual(res['status'], 'VALID')
        self.assertIsNone(res['reason'])
        self.assertFalse(res['low_snr_flag'])
        self.assertEqual(res['n_epochs'], 15)
        self.assertEqual(res['n_valid_epochs'], 15)
        self.assertAlmostEqual(res['slope_mdf_pct_min'], -10.0, delta=1.0)
        self.assertAlmostEqual(res['slope_rms_pct_min'], 15.0, delta=1.5)
        self.assertAlmostEqual(res['theilsen_mdf_pct_min'], -10.0, delta=1.0)
        self.assertAlmostEqual(res['theilsen_rms_pct_min'], 15.0, delta=1.5)
        self.assertEqual(res['jasa_quadrant'], 'Fatigue')
        self.assertAlmostEqual(
            res['jasa_fatigue_index'],
            res['slope_rms_pct_min'] - res['slope_mdf_pct_min'],
            places=12,
        )

        # Independent OLS + Theil-Sen oracle on the epoch values (rtol=1e-9, atol=1e-9)
        valid_eps = [ep for ep in res['epochs'] if ep['valid_epoch']]
        t = np.array([ep['t_mid_min'] for ep in valid_eps], dtype=np.float64)
        rms_vals = np.array([ep['rms'] for ep in valid_eps], dtype=np.float64)
        mdf_vals = np.array([ep['mdf_hz'] for ep in valid_eps], dtype=np.float64)
        mnf_vals = np.array([ep['mnf_hz'] for ep in valid_eps], dtype=np.float64)
        rms_0 = float(np.median(rms_vals[:3]))
        mdf_0 = float(np.median(mdf_vals[:3]))
        mnf_0 = float(np.median(mnf_vals[:3]))
        rms_pct = 100.0 * (rms_vals - rms_0) / rms_0
        mdf_pct = 100.0 * (mdf_vals - mdf_0) / mdf_0
        mnf_pct = 100.0 * (mnf_vals - mnf_0) / mnf_0
        rms_log2 = np.log2(rms_vals / rms_0)

        np.testing.assert_allclose(res['slope_rms_pct_min'], np.polyfit(t, rms_pct, 1)[0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(res['slope_mdf_pct_min'], np.polyfit(t, mdf_pct, 1)[0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(res['slope_mnf_pct_min'], np.polyfit(t, mnf_pct, 1)[0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(res['slope_mdf_hz_min'], np.polyfit(t, mdf_vals, 1)[0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(res['slope_rms_log2_min'], np.polyfit(t, rms_log2, 1)[0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            res['theilsen_rms_pct_min'], stats.theilslopes(rms_pct, t)[0], rtol=1e-9, atol=1e-9
        )
        np.testing.assert_allclose(
            res['theilsen_mdf_pct_min'], stats.theilslopes(mdf_pct, t)[0], rtol=1e-9, atol=1e-9
        )

    def test_implanted_blanks_extended_zeros_and_powerline_interference(self) -> None:
        # Scenario 2: Implant 15/16/44-sample blank timestamps + adjacent 14-sample extended zeros
        # + strong 50 Hz (Vicon) / 60 Hz (Cortex) sine interference.
        for system, fs, mains_hz in (('Vicon', 2000.0, 50.0), ('Cortex', 2148.15, 60.0)):
            clean = _synth_fatigue_bandpass_noise(
                fs=fs,
                total_sec=150.0,
                f0_hz=136.0,
                mdf_slope_pct_min=-10.0,
                rms_slope_pct_min=15.0,
                base_rms_v=1.0e-4,
                half_bw_hz=8.0,
                seed=99 if system == 'Vicon' else 101,
            )
            ref = gjs.fit_jasa_channel(clean, fs=fs, system=system, apply_notch=True)
            self.assertEqual(ref['status'], 'VALID')

            n = clean.size
            t_s = np.arange(n, dtype=np.float64) / fs
            # Strong powerline sine interference (3x EMG amplitude) + 3rd harmonic
            interference = 3.0e-4 * np.sin(2.0 * np.pi * mains_hz * t_s + 0.4) + 1.0e-4 * np.sin(
                2.0 * np.pi * (3.0 * mains_hz) * t_s + 1.1
            )
            corrupted = clean + interference
            blank_ts = np.zeros(n, dtype=bool)

            # Implant 15-, 16-, and 44-sample blank timestamp gaps, each immediately followed by
            # a 14-sample extended exact-zero run (NOT marked in blank_ts!)
            gap_specs = [
                (int(round(25.0 * fs)), 15),
                (int(round(65.0 * fs)), 16),
                (int(round(115.0 * fs)), 44),
            ]
            for start, blank_len in gap_specs:
                blank_ts[start : start + blank_len] = True
                corrupted[start : start + blank_len + 14] = 0.0

            mask_info = gjs.build_bad_mask(corrupted, fs=fs, blank_ts_mask=blank_ts)
            guard_n = int(round(0.05 * fs))
            for start, blank_len in gap_specs:
                # Raw mask MUST cover both blank run AND adjacent 14-sample extended zero run
                self.assertTrue(np.all(mask_info['raw_bad_mask'][start : start + blank_len + 14]))
                # Guarded mask MUST cover ±0.05s around the combined raw bad run
                self.assertTrue(
                    np.all(mask_info['guarded_bad_mask'][start - guard_n : start + blank_len + 14 + guard_n])
                )

            rec = gjs.fit_jasa_channel(
                corrupted, fs=fs, system=system, blank_ts_mask=blank_ts, apply_notch=True
            )
            self.assertEqual(rec['status'], 'VALID')
            self.assertEqual(rec['jasa_quadrant'], 'Fatigue')
            self.assertAlmostEqual(rec['slope_mdf_pct_min'], ref['slope_mdf_pct_min'], delta=1.0)
            self.assertAlmostEqual(rec['slope_rms_pct_min'], ref['slope_rms_pct_min'], delta=1.0)

            # Without notch, strong 50/60 Hz interference locks MDF down and breaks recovery
            unnotched = gjs.fit_jasa_channel(
                corrupted, fs=fs, system=system, blank_ts_mask=blank_ts, apply_notch=False
            )
            self.assertEqual(unnotched['status'], 'VALID')
            self.assertLess(unnotched['mdf_0'], mains_hz + 10.0)
            self.assertGreater(abs(unnotched['slope_mdf_pct_min'] - ref['slope_mdf_pct_min']), 4.0)

    def test_rejection_gates_gap_fraction_valid_epochs_and_end_windows(self) -> None:
        # Scenario 3: Reject >5% raw gap, <10 valid epochs, <2 start epochs, <2 end epochs
        fs = 2000.0
        base = _synth_fatigue_bandpass_noise(fs=fs, seed=555)

        # 1) Raw bad fraction > 5% (6% contiguous zero gap in middle epochs)
        x_over5 = base.copy()
        gap_len = int(round(0.06 * x_over5.size))
        mid = x_over5.size // 2
        x_over5[mid : mid + gap_len] = 0.0
        r1 = gjs.fit_jasa_channel(x_over5, fs=fs, system='Vicon')
        self.assertEqual(r1['status'], 'REJECTED')
        self.assertEqual(r1['reason'], 'INSUFFICIENT_CLEAN_SUPPORT')
        self.assertGreaterEqual(r1['raw_bad_fraction'], 0.05)
        self.assertIsNone(r1['slope_mdf_pct_min'])

        # 2) Raw bad fraction < 5%, yet < 10 valid 10s epochs (6 middle epochs fail Welch clean count)
        x_low_ep = base.copy()
        for ep_idx in range(3, 9):  # 6 epochs -> leaves only 9 valid epochs (< 10)
            ep_start = int(round(ep_idx * 10.0 * fs))
            # Drop 12 samples every 0.8s across the epoch -> raw gap < 0.08% per epoch,
            # but every 1.0s Welch window hits a gap + guard!
            for offset_s in np.arange(0.4, 9.8, 0.8):
                idx = ep_start + int(round(offset_s * fs))
                x_low_ep[idx : idx + 12] = 0.0
        r2 = gjs.fit_jasa_channel(x_low_ep, fs=fs, system='Vicon')
        self.assertLess(r2['raw_bad_fraction'], 0.05)
        self.assertLess(r2['n_valid_epochs'], 10)
        self.assertEqual(r2['status'], 'REJECTED')
        self.assertEqual(r2['reason'], 'INSUFFICIENT_CLEAN_SUPPORT')

        # 3) First 30s has < 2 valid epochs (corrupt epochs 0 and 1 via periodic 12-sample drops)
        x_bad_start = base.copy()
        for ep_idx in (0, 1):
            ep_start = int(round(ep_idx * 10.0 * fs))
            for offset_s in np.arange(0.4, 9.8, 0.8):
                idx = ep_start + int(round(offset_s * fs))
                x_bad_start[idx : idx + 12] = 0.0
        r3 = gjs.fit_jasa_channel(x_bad_start, fs=fs, system='Vicon')
        self.assertLess(r3['raw_bad_fraction'], 0.05)
        self.assertGreaterEqual(r3['n_valid_epochs'], 10)
        self.assertEqual(r3['n_start_valid_epochs'], 1)
        self.assertEqual(r3['status'], 'REJECTED')
        self.assertEqual(r3['reason'], 'INSUFFICIENT_CLEAN_SUPPORT')

        # 4) Last 30s has < 2 valid epochs (corrupt epochs 13 and 14)
        x_bad_end = base.copy()
        for ep_idx in (13, 14):
            ep_start = int(round(ep_idx * 10.0 * fs))
            for offset_s in np.arange(0.4, 9.8, 0.8):
                idx = ep_start + int(round(offset_s * fs))
                x_bad_end[idx : idx + 12] = 0.0
        r4 = gjs.fit_jasa_channel(x_bad_end, fs=fs, system='Vicon')
        self.assertLess(r4['raw_bad_fraction'], 0.05)
        self.assertGreaterEqual(r4['n_valid_epochs'], 10)
        self.assertEqual(r4['n_end_valid_epochs'], 1)
        self.assertEqual(r4['status'], 'REJECTED')
        self.assertEqual(r4['reason'], 'INSUFFICIENT_CLEAN_SUPPORT')

        # 5) Sensitivity 5.0s epochs: min_valid=20, min_end=4
        r5_ok = gjs.fit_jasa_channel(base, fs=fs, system='Vicon', epoch_sec=5.0)
        self.assertEqual(r5_ok['status'], 'VALID')
        self.assertEqual(r5_ok['n_epochs'], 30)
        self.assertEqual(r5_ok['n_valid_epochs'], 30)

        x_5s_bad_start = base.copy()
        for ep_idx in (0, 1, 2):  # 3 of 6 start 5s epochs corrupted -> 3 left (< 4)
            ep_start = int(round(ep_idx * 5.0 * fs))
            for offset_s in np.arange(0.4, 4.8, 0.8):
                idx = ep_start + int(round(offset_s * fs))
                x_5s_bad_start[idx : idx + 12] = 0.0
        r5_rej = gjs.fit_jasa_channel(x_5s_bad_start, fs=fs, system='Vicon', epoch_sec=5.0)
        self.assertEqual(r5_rej['n_start_valid_epochs'], 3)
        self.assertEqual(r5_rej['status'], 'REJECTED')
        self.assertEqual(r5_rej['reason'], 'INSUFFICIENT_CLEAN_SUPPORT')

    def test_low_snr_flag_thresholds_and_unnotched_consistency(self) -> None:
        fs = 2000.0
        t_s = np.arange(int(150.0 * fs), dtype=np.float64) / fs

        # Low amplitude (< 5 uV) -> low_snr_flag=True, still VALID if clean support ok
        tiny = _synth_fatigue_bandpass_noise(fs=fs, base_rms_v=2.0e-6, seed=303)
        r_tiny = gjs.fit_jasa_channel(tiny, fs=fs, system='Vicon', unit='V')
        self.assertEqual(r_tiny['status'], 'VALID')
        self.assertLess(r_tiny['notch_rms_uv'], 5.0)
        self.assertTrue(r_tiny['low_snr_flag'])

        # Heavy DC/low-frequency drift -> bandpass_power_fraction < 0.15 -> low_snr_flag=True
        normal = _synth_fatigue_bandpass_noise(fs=fs, base_rms_v=5.0e-5, seed=304)
        drifty = normal + 5.0e-4  # DC power dominates raw power -> bp_frac << 0.15
        r_drift = gjs.fit_jasa_channel(drifty, fs=fs, system='Vicon', unit='V')
        self.assertEqual(r_drift['status'], 'VALID')
        self.assertLess(r_drift['bandpass_power_fraction'], 0.15)
        self.assertTrue(r_drift['low_snr_flag'])

        # Strong 50 Hz interference over tiny 2 uV EMG:
        # Both notched and unnotched runs MUST report consistent notch_rms_uv (<5 uV) and low_snr_flag=True
        tiny_plus_mains = tiny + 2.0e-4 * np.sin(2.0 * np.pi * 50.0 * t_s)
        r_notched = gjs.fit_jasa_channel(tiny_plus_mains, fs=fs, system='Vicon', apply_notch=True, unit='V')
        r_unnotched = gjs.fit_jasa_channel(tiny_plus_mains, fs=fs, system='Vicon', apply_notch=False, unit='V')
        self.assertTrue(r_notched['low_snr_flag'])
        self.assertTrue(r_unnotched['low_snr_flag'])
        np.testing.assert_allclose(r_notched['notch_rms_uv'], r_unnotched['notch_rms_uv'], rtol=1e-12, atol=1e-12)
        self.assertGreater(r_unnotched['rms_uv'], 50.0)
        self.assertLess(r_unnotched['notch_rms_uv'], 5.0)

    def test_gain_invariance_10x_and_multirate_consistency(self) -> None:
        # Scenario 5/6: 10x gain invariance and 2000 / 2148.15 / 2222.22 Hz consistency
        fs0 = 2000.0
        x1 = _synth_deterministic_multitone_fatigue(fs=fs0)
        x10 = 10.0 * x1

        r1 = gjs.fit_jasa_channel(x1, fs=fs0, system='Vicon', apply_notch=True)
        r10 = gjs.fit_jasa_channel(x10, fs=fs0, system='Vicon', apply_notch=True)
        self.assertEqual(r1['status'], 'VALID')
        self.assertEqual(r10['status'], 'VALID')

        for key in (
            'slope_rms_pct_min',
            'slope_mdf_pct_min',
            'slope_mnf_pct_min',
            'slope_mdf_hz_min',
            'slope_rms_log2_min',
            'theilsen_rms_pct_min',
            'theilsen_mdf_pct_min',
            'jasa_fatigue_index',
            'mdf_0',
            'mnf_0',
        ):
            np.testing.assert_allclose(r10[key], r1[key], rtol=1e-12, atol=1e-12)
        self.assertEqual(r10['jasa_quadrant'], r1['jasa_quadrant'])
        np.testing.assert_allclose(r10['rms_0'], 10.0 * r1['rms_0'], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(r10['rms_uv'], 10.0 * r1['rms_uv'], rtol=1e-12, atol=1e-12)

        # Multi-rate consistency across Vicon 2000 Hz and Cortex 2148.15 / 2222.22 Hz
        rate_results = []
        for fs, system in ((2000.0, 'Vicon'), (2148.15, 'Cortex'), (2222.22, 'Cortex')):
            xm = _synth_deterministic_multitone_fatigue(fs=fs)
            rm = gjs.fit_jasa_channel(xm, fs=fs, system=system, apply_notch=True)
            self.assertEqual(rm['status'], 'VALID')
            self.assertEqual(rm['jasa_quadrant'], 'Fatigue')
            self.assertAlmostEqual(rm['slope_mdf_pct_min'], -10.0, delta=0.5)
            self.assertAlmostEqual(rm['slope_rms_pct_min'], 15.0, delta=0.5)
            rate_results.append(rm)

        mdf_slopes = [r['slope_mdf_pct_min'] for r in rate_results]
        rms_slopes = [r['slope_rms_pct_min'] for r in rate_results]
        self.assertLess(max(mdf_slopes) - min(mdf_slopes), 0.25)
        self.assertLess(max(rms_slopes) - min(rms_slopes), 0.25)


if __name__ == '__main__':
    unittest.main()
