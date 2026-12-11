"""Pure-synthetic verification suite for the GridShot 150 s JASA fatigue branch.

Implements SPEC.md §7:
1. Runs all 3 Wave 1 unit test suites (`test_gridshot_jasa_signal`,
   `test_gridshot_jasa_kinematics_stats`, `test_gridshot_jasa_pipeline`).
2. Cross-checks `gridshot_jasa_signal`, `gridshot_jasa_kinematics`, and
   `gridshot_jasa_stats` directly against all 4 independent oracle functions in
   `gridshot_jasa_validate.py` (`rtol=1e-9, atol=1e-9`).
3. Exercises `gridshot_jasa_validate.validate_report_archive` end-to-end on a
   100% synthetic sealed archive (including synthetic Vicon C3D + Cortex HPF/CSV
   and seal-mismatch rejection).
4. Writes pure-synthetic `CHECKS.json` (zero real participant IDs, filenames,
   user paths, or study values).
"""
from __future__ import annotations

import importlib.metadata
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from typing import Any

import ezc3d
import numpy as np
import pandas as pd
from scipy import signal

VERIF_DIR = Path(__file__).resolve().parent
UNIT_DIR = VERIF_DIR.parents[1]
TOOLS_DIR = UNIT_DIR / 'tools'
TESTS_DIR = UNIT_DIR / 'tests'

for p in (str(TOOLS_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gridshot_jasa_kinematics as gkin
import gridshot_jasa_report as grep
import gridshot_jasa_signal as gjs
import gridshot_jasa_stats as gstats
import gridshot_jasa_validate as gval
from reproduction_io import ReproductionError, new_archive, seal, sha

RTOL = 1e-9
ATOL = 1e-9


def _run_unittest_module(module_name: str) -> dict[str, Any]:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName(module_name)
    buf = io.StringIO()
    runner = unittest.TextTestRunner(stream=buf, verbosity=1)
    result = runner.run(suite)
    return dict(
        module=module_name,
        tests_run=int(result.testsRun),
        failures=len(result.failures),
        errors=len(result.errors),
        skipped=len(result.skipped),
        passed=bool(result.wasSuccessful() and result.testsRun > 0),
    )


def _synth_multitone(
    fs: float,
    total_sec: float = 150.0,
    f0_hz: float = 136.0,
    mdf_slope: float = -10.0,
    rms_slope: float = 15.0,
    base_rms_v: float = 1.0e-4,
) -> np.ndarray:
    n = int(round(total_sec * fs))
    t_s = np.arange(n, dtype=np.float64) / fs
    t_min = t_s / 60.0
    t0_min = 0.25
    s_f_per_s = (mdf_slope / 100.0) / 60.0
    f_at_0 = f0_hz * (1.0 - (mdf_slope / 100.0) * t0_min)
    base_phase = 2.0 * np.pi * (f_at_0 * t_s + 0.5 * f0_hz * s_f_per_s * t_s * t_s)
    offsets = (-4.0, -2.0, 0.0, 2.0, 4.0)
    phases = (0.2, 1.1, 2.3, 3.7, 4.9)
    sig = np.zeros(n, dtype=np.float64)
    for df, ph in zip(offsets, phases):
        sig += np.cos(base_phase + 2.0 * np.pi * df * t_s + ph)
    sig /= math.sqrt(len(offsets) / 2.0)
    env = base_rms_v * (1.0 + (rms_slope / 100.0) * (t_min - t0_min))
    return env * sig


def _check_close(a: float | None, b: float | None, rtol: float = RTOL, atol: float = ATOL) -> tuple[bool, float]:
    if a is None and b is None:
        return True, 0.0
    if a is None or b is None:
        return False, float('inf')
    diff = abs(float(a) - float(b))
    ok = bool(math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol))
    return ok, diff


def _check_oracle_welch_psd_mdf_mnf() -> dict[str, Any]:
    max_diff_rms = 0.0
    max_diff_mdf = 0.0
    max_diff_mnf = 0.0
    epochs_checked = 0
    all_ok = True

    for fs in (2000.0, 2149.0):  # even and odd n_seg
        total_sec = 30.0
        n = int(round(total_sec * fs))
        rng = np.random.default_rng(int(fs) + 77)
        bp_sos = signal.butter(2, [20.0 / 0.802, 450.0 / 0.802], btype='bandpass', fs=fs, output='sos')
        z = signal.sosfiltfilt(bp_sos, rng.normal(0.0, 1e-4, size=n))
        bad = np.zeros(n, dtype=bool)
        # Inject masked bad span in epoch 1 (leaving >= 10 clean 1s segments) with huge artifact inside mask
        gap_lo = int(round(12.2 * fs))
        gap_hi = int(round(13.1 * fs))
        bad[gap_lo:gap_hi] = True
        z[gap_lo:gap_hi] = 5.0

        prod_epochs = gjs.compute_epoch_metrics(z, bad, fs=fs, total_sec=total_sec, epoch_sec=10.0)
        for k, ep in enumerate(prod_epochs):
            w_lo = int(round(k * 10.0 * fs))
            w_hi = min(n, int(round((k + 1) * 10.0 * fs)))
            ora = gval.oracle_welch_psd_mdf_mnf(z, bad, fs=fs, epoch_lo=w_lo, epoch_hi=w_hi)
            epochs_checked += 1

            if (
                ep['valid_epoch'] != ora['valid_epoch']
                or ep['n_clean_welch'] != ora['n_clean_welch']
                or ep['n_total_welch'] != ora['n_total_welch']
            ):
                all_ok = False

            ok_r, d_r = _check_close(ep['rms'], ora['rms'])
            ok_d, d_d = _check_close(ep['mdf_hz'], ora['mdf_hz'])
            ok_n, d_n = _check_close(ep['mnf_hz'], ora['mnf_hz'])
            max_diff_rms = max(max_diff_rms, d_r)
            max_diff_mdf = max(max_diff_mdf, d_d)
            max_diff_mnf = max(max_diff_mnf, d_n)
            if not (ok_r and ok_d and ok_n):
                all_ok = False

    return dict(
        check='oracle_welch_psd_mdf_mnf',
        epochs_checked=epochs_checked,
        rtol=RTOL,
        atol=ATOL,
        max_abs_diff_rms=max_diff_rms,
        max_abs_diff_mdf_hz=max_diff_mdf,
        max_abs_diff_mnf_hz=max_diff_mnf,
        passed=all_ok,
    )


def _check_oracle_ols_and_theilsen() -> dict[str, Any]:
    fs = 2000.0
    x = _synth_multitone(fs=fs, total_sec=150.0, f0_hz=138.0, mdf_slope=-10.0, rms_slope=15.0)
    res = gjs.fit_jasa_channel(x, fs=fs, system='Vicon', apply_notch=True, epoch_sec=10.0)
    valid_eps = [ep for ep in res['epochs'] if ep['valid_epoch']]
    t = [ep['t_mid_min'] for ep in valid_eps]

    comparisons = [
        ('rms_pct', [ep['rms_pct'] for ep in valid_eps], res['slope_rms_pct_min'], res['theilsen_rms_pct_min']),
        ('mdf_pct', [ep['mdf_pct'] for ep in valid_eps], res['slope_mdf_pct_min'], res['theilsen_mdf_pct_min']),
        ('mnf_pct', [ep['mnf_pct'] for ep in valid_eps], res['slope_mnf_pct_min'], res['theilsen_mnf_pct_min']),
    ]

    max_ols_diff = 0.0
    max_ts_diff = 0.0
    all_ok = res['status'] == 'VALID'
    for _, y_vals, prod_ols, prod_ts in comparisons:
        ora = gval.oracle_ols_and_theilsen(t, y_vals)
        ok_o, d_o = _check_close(prod_ols, ora['ols_slope'])
        ok_t, d_t = _check_close(prod_ts, ora['theilsen_slope'])
        max_ols_diff = max(max_ols_diff, d_o)
        max_ts_diff = max(max_ts_diff, d_t)
        if not (ok_o and ok_t):
            all_ok = False

    return dict(
        check='oracle_ols_and_theilsen',
        series_checked=len(comparisons),
        rtol=RTOL,
        atol=ATOL,
        max_abs_diff_ols=max_ols_diff,
        max_abs_diff_theilsen=max_ts_diff,
        passed=all_ok,
    )


def _check_oracle_paired_sign_flip_and_ci() -> dict[str, Any]:
    cases = [
        ('n6_with_tie_f18', [-4.0, -2.0, -5.0, -1.0, -3.5, -2.5], [-8.0, -6.0, -7.0, -5.0, -3.5, -9.5], 18),
        (
            'n12_mixed_f18',
            [-6.2, -7.1, -5.5, -8.4, -4.9, -6.0, -9.2, -5.1, -7.8, -6.4, -4.3, -8.0],
            [-10.1, -9.5, -8.8, -7.9, -9.0, -8.4, -8.5, -9.7, -10.2, -9.1, -8.6, -11.3],
            18,
        ),
        ('n4_zero_var_f18', [2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0], 18),
        ('n2_not_estimable_f18', [1.0, 2.0], [0.0, 0.5], 18),
        ('n8_no_bonferroni', [1.2, 0.8, 2.1, -0.4, 1.5, 0.9, 1.8, 0.3], [0.0] * 8, None),
    ]

    max_diff = 0.0
    all_ok = True
    for _, b_vals, c_vals, fam in cases:
        prod = gstats.paired_contrast_stats(b_vals, c_vals, direction='higher_better', family_size=fam)
        ora = gval.oracle_paired_sign_flip_and_ci(b_vals, c_vals, family_size=fam)
        if prod['status'] != ora['status'] or prod['n'] != ora['n'] or prod['family_size'] != ora['family_size']:
            all_ok = False
        for key in ('mean_diff', 'sd_diff', 'median_diff', 'ci_low', 'ci_high', 'paired_dz', 'p', 'p_bonferroni'):
            ok, d = _check_close(prod[key], ora[key])
            max_diff = max(max_diff, d)
            if not ok:
                all_ok = False

    return dict(
        check='oracle_paired_sign_flip_and_ci',
        cases_checked=len(cases),
        rtol=RTOL,
        atol=ATOL,
        max_abs_diff=max_diff,
        passed=all_ok,
    )


def _check_oracle_mouse_speed_ba() -> dict[str, Any]:
    offsets = np.array([[15.0, 0.0, 5.0], [-7.5, 13.0, -2.0], [-7.5, -13.0, -3.0]], dtype=np.float64)
    max_speed_diff = 0.0
    max_slope_diff = 0.0
    all_ok = True
    trajectories_checked = 0

    for fs in (100.0, 200.0):
        n_frames = int(fs * 150) + 40
        t = np.arange(n_frames, dtype=np.float64) / fs
        v_ref = 250.0
        s = v_ref * (1.05 * t - 0.10 * (t ** 2) / 60.0)
        xy = np.column_stack([0.8 * s, 0.6 * s])
        z_noise = 300.0 * np.sin(2.0 * np.pi * 1.7 * t)
        pts = np.zeros((n_frames, 3, 3), dtype=np.float64)
        for m in range(3):
            pts[:, m, 0] = xy[:, 0] + offsets[m, 0]
            pts[:, m, 1] = xy[:, 1] + offsets[m, 1]
            pts[:, m, 2] = z_noise + offsets[m, 2]
        res = np.zeros((n_frames, 3), dtype=np.float64)

        prod = gkin.compute_speed_slope(pts, res, fs=fs, start_1based=1, length_to_mm=1.0, seconds=150, epoch_sec=10.0)
        n_win = int(round(150.0 * fs))
        ora_spd = gval.oracle_mouse_speed_ba(pts[:n_win], fs=fs)
        speed = ora_spd['speed']
        ep_means = [
            float(np.mean(speed[int(round(k * 10.0 * fs)) : min(len(speed), int(round((k + 1) * 10.0 * fs)))]))
            for k in range(15)
        ]
        speed_0 = float(np.median(ep_means[:3]))
        speed_pct = [100.0 * (v - speed_0) / speed_0 for v in ep_means]
        t_mid = [((k + 0.5) * 10.0) / 60.0 for k in range(15)]
        ora_fit = gval.oracle_ols_and_theilsen(t_mid, speed_pct)
        trajectories_checked += 1

        for p_val, o_val, bucket in (
            (prod['speed_0_mm_s'], speed_0, 'speed'),
            (prod['mean_speed_mm_s'], ora_spd['mean_speed_mm_s'], 'speed'),
            (prod['total_path_mm'], ora_spd['total_path_mm'], 'speed'),
            (prod['slope_speed_pct_min'], ora_fit['ols_slope'], 'slope'),
            (prod['theilsen_speed_pct_min'], ora_fit['theilsen_slope'], 'slope'),
        ):
            ok, d = _check_close(p_val, o_val)
            if bucket == 'speed':
                max_speed_diff = max(max_speed_diff, d)
            else:
                max_slope_diff = max(max_slope_diff, d)
            if not ok:
                all_ok = False

    return dict(
        check='oracle_mouse_speed_ba',
        trajectories_checked=trajectories_checked,
        rtol=RTOL,
        atol=ATOL,
        max_abs_diff_speed_or_path=max_speed_diff,
        max_abs_diff_slope=max_slope_diff,
        passed=all_ok,
    )


def _write_synthetic_hpf(path: Path, channel_name: str, fs: float, values: np.ndarray, unit: str = 'V') -> None:
    """Write a minimal valid datx 0x10001 HPF file decodable by hpf_export.decode_hpf."""
    header_xml = b'<HeaderInfoV1><RecordingDate>2026-01-01 10:00:00</RecordingDate></HeaderInfoV1>'
    header_payload = b'datx' + struct.pack('<qq', 0x10001, 0) + header_xml
    header_chunk = struct.pack('<IIq', 0x1000, 0, 16 + len(header_payload)) + header_payload

    ch_xml = (
        f'<ChannelInformationData><Channel>'
        f'<Name>{channel_name}</Name>'
        f'<DataIndex>0</DataIndex>'
        f'<PerChannelSampleRate>{fs}</PerChannelSampleRate>'
        f'<DataType>Float</DataType>'
        f'<ChannelType>RandomDataChannel</ChannelType>'
        f'<Unit>{unit}</Unit>'
        f'</Channel></ChannelInformationData>'
    ).encode('ascii')
    info_payload = struct.pack('<ii', 1, 1) + ch_xml
    info_chunk = struct.pack('<IIq', 0x2000, 0, 16 + len(info_payload)) + info_payload

    f32_bytes = np.asarray(values, dtype='<f4').tobytes()
    rel_off = 32 + 8 * 1
    data_payload = struct.pack('<iqiii', 1, 0, 1, rel_off, len(f32_bytes)) + f32_bytes
    data_chunk = struct.pack('<IIq', 0x3000, 0, 16 + len(data_payload)) + data_payload

    path.write_bytes(header_chunk + info_chunk + data_chunk)


def _check_synthetic_post_seal_validator() -> dict[str, Any]:
    """End-to-end synthetic check of gridshot_jasa_validate.validate_report_archive."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / 'syn_root'
        raw_dir = root / 'raw'
        raw_dir.mkdir(parents=True)

        # 1) Create 1 synthetic Vicon C3D (150s @ 100 Hz motion, 2000 Hz analog)
        fs_m = 100.0
        ratio = 20
        fs_v = fs_m * ratio
        n_frames = int(fs_m * 150) + 10
        n_analog = n_frames * ratio
        t_m = np.arange(n_frames, dtype=np.float64) / fs_m
        s_m = 200.0 * (1.05 * t_m - 0.08 * (t_m ** 2) / 60.0)
        xy = np.column_stack([0.8 * s_m, 0.6 * s_m])
        offsets = np.array([[15.0, 0.0, 5.0], [-7.5, 13.0, -2.0], [-7.5, -13.0, -3.0]], dtype=np.float64)

        v_emg = _synth_multitone(fs=fs_v, total_sec=n_analog / fs_v, f0_hz=138.0, mdf_slope=-9.0, rms_slope=14.0)
        vicon_c3d_path = raw_dir / 'syn_vicon.c3d'
        c = ezc3d.c3d()
        c['parameters']['POINT']['RATE']['value'] = [fs_m]
        c['parameters']['POINT']['UNITS']['value'] = ['mm']
        c['parameters']['POINT']['LABELS']['value'] = ['Sub:MOS1', 'Sub:MOS2', 'Sub:MOS3']
        pts_arr = np.zeros((4, 3, n_frames), dtype=np.float64)
        for m in range(3):
            pts_arr[0, m, :] = xy[:, 0] + offsets[m, 0]
            pts_arr[1, m, :] = xy[:, 1] + offsets[m, 1]
            pts_arr[2, m, :] = offsets[m, 2]
        pts_arr[3, :, :] = 1.0
        c['data']['points'] = pts_arr
        c['parameters']['ANALOG']['RATE']['value'] = [fs_v]
        c['parameters']['ANALOG']['LABELS']['value'] = ['ExtRad:EMG1']
        c['parameters']['ANALOG']['UNITS']['value'] = ['V']
        c['data']['analogs'] = v_emg.reshape(1, 1, n_analog)
        c.write(str(vicon_c3d_path))

        # 2) Create 1 synthetic Cortex HPF + CSV (2148.15 Hz, with 16-sample blank ts + extended zero gap)
        fs_c = 2148.15
        n_c = int(round(150.0 * fs_c))
        c_emg = _synth_multitone(fs=fs_c, total_sec=150.0, f0_hz=134.0, mdf_slope=-11.0, rms_slope=16.0).astype(np.float32)
        c_emg[30000:30030] = np.float32(0.0)
        ch_name = 'Mini sensor 1: EMG 1'
        cortex_hpf = raw_dir / 'syn_cortex.hpf'
        cortex_csv = raw_dir / 'syn_cortex.csv'
        _write_synthetic_hpf(cortex_hpf, ch_name, fs_c, c_emg, unit='V')
        ts_c = (np.arange(n_c, dtype=np.float32) / np.float32(fs_c)).astype(np.float64)
        ts_c[30000:30016] = np.nan
        pd.DataFrame({'X[s]': ts_c, ch_name: c_emg.astype(np.float64)}).to_csv(cortex_csv, index=False)

        # 3) Compute production channel + kinematics outputs on the synthetic files
        v_read = ezc3d.c3d(str(vicon_c3d_path))
        v_seg = np.asarray(v_read['data']['analogs'][0, 0][: int(round(150.0 * fs_v))], dtype=np.float64)
        v_res = gjs.fit_jasa_channel(v_seg, fs=fs_v, system='Vicon', apply_notch=True, epoch_sec=10.0, unit='V')
        c_res = gjs.fit_jasa_channel(
            c_emg.astype(np.float64),
            fs=fs_c,
            system='Cortex',
            blank_ts_mask=~np.isfinite(ts_c),
            apply_notch=True,
            epoch_sec=10.0,
            unit='V',
        )
        pts_v = gkin.read_c3d_mouse_points(vicon_c3d_path, system='Vicon')
        k_res = gkin.compute_speed_slope(
            pts_v['points'], pts_v['residuals'], pts_v['fs'], start_1based=1, length_to_mm=pts_v['length_to_mm']
        )

        # 4) Build a minimal sealed synthetic report archive with 4 subjects so primary F1/F2 & speed are estimated
        report_dir = new_archive(root, root / '6.Reproducibility' / 'syn_report_01')
        chan_rows: list[dict[str, Any]] = []
        kin_rows: list[dict[str, Any]] = []
        epoch_rows: list[dict[str, Any]] = []

        # Planted real-waveform rows for SYN_V01 B ECR and SYN_C01 B ECR so raw reverification picks them first
        rng = np.random.default_rng(2026)
        subjects = [('SYN_V01', 'Vicon'), ('SYN_V02', 'Vicon'), ('SYN_V03', 'Vicon'), ('SYN_C01', 'Cortex'), ('SYN_C02', 'Cortex'), ('SYN_C03', 'Cortex')]
        for s_idx, (subj, sys_name) in enumerate(subjects):
            for cond in ('B', 'I', 'DA', 'HS'):
                k_row = dict(
                    trial=f'{subj}_{cond}',
                    subject=subj,
                    system=sys_name,
                    task='GridShot',
                    condition=cond,
                    start_1based=1,
                    motion_path='raw/syn_vicon.c3d' if (subj == 'SYN_V01' and cond == 'B') else None,
                    status='VALID',
                    epoch_sec=10.0,
                    speed_0_mm_s=k_res['speed_0_mm_s'] if (subj == 'SYN_V01' and cond == 'B') else 200.0 + s_idx,
                    mean_speed_mm_s=k_res['mean_speed_mm_s'] if (subj == 'SYN_V01' and cond == 'B') else 195.0 + s_idx,
                    slope_speed_pct_min=k_res['slope_speed_pct_min'] if (subj == 'SYN_V01' and cond == 'B') else (-5.0 + (1.2 if cond == 'B' else 0.0) + 0.3 * s_idx),
                    theilsen_speed_pct_min=k_res['theilsen_speed_pct_min'] if (subj == 'SYN_V01' and cond == 'B') else (-5.0 + 0.3 * s_idx),
                )
                kin_rows.append(k_row)
                for muscle in gjs.PRIMARY_MUSCLES:
                    if subj == 'SYN_V01' and cond == 'B' and muscle == '1st Dorsal Interosseous':
                        row = dict(
                            trial=f'{subj}_{cond}',
                            subject=subj,
                            system='Vicon',
                            condition=cond,
                            muscle=muscle,
                            variant='primary_10s_notched',
                            status=v_res['status'],
                            source_path='raw/syn_vicon.c3d',
                            source_sha256=sha(vicon_c3d_path),
                            raw_channel='ExtRad:EMG1',
                            rate_hz=fs_v,
                            fs=fs_v,
                            raw_start=0,
                            raw_stop=int(round(150.0 * fs_v)),
                            low_snr_flag=v_res['low_snr_flag'],
                            rms_0=v_res['rms_0'],
                            mdf_0=v_res['mdf_0'],
                            mnf_0=v_res['mnf_0'],
                            slope_rms_pct_min=v_res['slope_rms_pct_min'],
                            slope_mdf_pct_min=v_res['slope_mdf_pct_min'],
                            slope_mnf_pct_min=v_res['slope_mnf_pct_min'],
                            theilsen_rms_pct_min=v_res['theilsen_rms_pct_min'],
                            theilsen_mdf_pct_min=v_res['theilsen_mdf_pct_min'],
                            jasa_quadrant=v_res['jasa_quadrant'],
                            jasa_fatigue_index=v_res['jasa_fatigue_index'],
                        )
                    elif subj == 'SYN_C01' and cond == 'B' and muscle == '1st Dorsal Interosseous':
                        row = dict(
                            trial=f'{subj}_{cond}',
                            subject=subj,
                            system='Cortex',
                            condition=cond,
                            muscle=muscle,
                            variant='primary_10s_notched',
                            status=c_res['status'],
                            source_path='raw/syn_cortex.csv',
                            source_sha256=sha(cortex_csv),
                            raw_channel=ch_name,
                            rate_hz=fs_c,
                            fs=fs_c,
                            raw_start=0,
                            raw_stop=n_c,
                            low_snr_flag=c_res['low_snr_flag'],
                            rms_0=c_res['rms_0'],
                            mdf_0=c_res['mdf_0'],
                            mnf_0=c_res['mnf_0'],
                            slope_rms_pct_min=c_res['slope_rms_pct_min'],
                            slope_mdf_pct_min=c_res['slope_mdf_pct_min'],
                            slope_mnf_pct_min=c_res['slope_mnf_pct_min'],
                            theilsen_rms_pct_min=c_res['theilsen_rms_pct_min'],
                            theilsen_mdf_pct_min=c_res['theilsen_mdf_pct_min'],
                            jasa_quadrant=c_res['jasa_quadrant'],
                            jasa_fatigue_index=c_res['jasa_fatigue_index'],
                        )
                    else:
                        s_mdf = float(-9.0 + (2.0 if cond == 'B' else 0.0) + rng.normal(0.0, 1.0))
                        s_rms = float(12.0 + (-2.5 if cond == 'B' else 0.0) + rng.normal(0.0, 1.0))
                        row = dict(
                            trial=f'{subj}_{cond}',
                            subject=subj,
                            system=sys_name,
                            condition=cond,
                            muscle=muscle,
                            variant='primary_10s_notched',
                            status='VALID',
                            source_path='raw/syn_vicon.c3d' if sys_name == 'Vicon' else 'raw/syn_cortex.csv',
                            source_sha256=sha(vicon_c3d_path) if sys_name == 'Vicon' else sha(cortex_csv),
                            raw_channel='ExtRad:EMG1' if sys_name == 'Vicon' else ch_name,
                            rate_hz=fs_v if sys_name == 'Vicon' else fs_c,
                            fs=fs_v if sys_name == 'Vicon' else fs_c,
                            raw_start=0,
                            raw_stop=int(round(150.0 * fs_v)) if sys_name == 'Vicon' else n_c,
                            low_snr_flag=False,
                            rms_0=1e-4,
                            mdf_0=130.0,
                            mnf_0=140.0,
                            slope_rms_pct_min=s_rms,
                            slope_mdf_pct_min=s_mdf,
                            slope_mnf_pct_min=s_mdf * 0.9,
                            theilsen_rms_pct_min=s_rms,
                            theilsen_mdf_pct_min=s_mdf,
                            jasa_quadrant='Fatigue',
                            jasa_fatigue_index=float(s_rms - s_mdf),
                        )
                    chan_rows.append(row)

        channel_df = pd.DataFrame(chan_rows)
        kinematics_df = pd.DataFrame(kin_rows)
        stats_bundle = gstats.run_all_contrasts_and_sensitivities(channel_df, kinematics_df=kinematics_df)

        channel_df.to_csv(report_dir / 'channel_results.csv', index=False, float_format='%.17g')
        kinematics_df.to_csv(report_dir / 'kinematics_results.csv', index=False, float_format='%.17g')
        for key in ('primary_f1_mdf', 'primary_f2_rms', 'speed_contrasts', 'sensitivities'):
            stats_bundle[key].to_csv(report_dir / f'{key}.csv', index=False, float_format='%.17g')

        grep.generate_report_and_figures(
            out_dir=report_dir,
            channel_df=channel_df,
            epoch_df=pd.DataFrame(epoch_rows),
            kinematics_df=kinematics_df,
            stats_bundle=stats_bundle,
            cortex_meta_df=None,
            run_meta={'analysis_date': '2026-12-11', 'method_status': 'PROVISIONAL'},
        )
        report_seal = seal(report_dir)

        # 5) Run post-seal validator (must PASS and seal its own output)
        val_out = root / '6.Reproducibility' / 'syn_val_01'
        summary = gval.validate_report_archive(
            data_root=root,
            report_path=report_dir,
            report_seal=report_seal,
            output_path=val_out,
        )
        seal_ok = (val_out / 'FINAL_HASHES.json').is_file() and not (val_out / 'INCOMPLETE').exists()

        # 6) Verify wrong --report-seal is strictly rejected
        bad_seal_rejected = False
        try:
            gval.validate_report_archive(
                data_root=root,
                report_path=report_dir,
                report_seal='0' * 64,
                output_path=root / '6.Reproducibility' / 'syn_val_bad_seal',
            )
        except ReproductionError:
            bad_seal_rejected = True

        passed = bool(
            summary['status'] == 'PASS'
            and summary['checks_failed'] == 0
            and summary['checks_total'] >= 7
            and seal_ok
            and bad_seal_rejected
        )
        return dict(
            check='synthetic_post_seal_validator_e2e',
            checks_total=int(summary['checks_total']),
            checks_passed=int(summary['checks_passed']),
            validation_sealed=seal_ok,
            bad_seal_rejected=bad_seal_rejected,
            passed=passed,
        )


def main() -> int:
    test_modules = (
        'test_gridshot_jasa_signal',
        'test_gridshot_jasa_kinematics_stats',
        'test_gridshot_jasa_pipeline',
    )
    unit_suites = [_run_unittest_module(mod) for mod in test_modules]

    oracle_checks = [
        _check_oracle_welch_psd_mdf_mnf(),
        _check_oracle_ols_and_theilsen(),
        _check_oracle_paired_sign_flip_and_ci(),
        _check_oracle_mouse_speed_ba(),
        _check_synthetic_post_seal_validator(),
    ]

    total_unit_tests = sum(s['tests_run'] for s in unit_suites)
    total_unit_failures = sum(s['failures'] for s in unit_suites)
    total_unit_errors = sum(s['errors'] for s in unit_suites)
    all_units_pass = all(s['passed'] for s in unit_suites)
    all_oracles_pass = all(c['passed'] for c in oracle_checks)
    overall_pass = bool(all_units_pass and all_oracles_pass)

    core_pkgs = {}
    for pkg in ('numpy', 'scipy', 'pandas', 'matplotlib', 'ezc3d'):
        try:
            core_pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            core_pkgs[pkg] = 'not_installed'

    payload = dict(
        status='PASS_SYNTHETIC' if overall_pass else 'FAIL_SYNTHETIC',
        scope='pure_synthetic_engineering_verification_only',
        method_status='PROVISIONAL',
        method_approval=False,
        python_version=sys.version.split()[0],
        platform=sys.platform,
        core_packages=core_pkgs,
        unit_summary=dict(
            suites=len(unit_suites),
            tests_run=total_unit_tests,
            failures=total_unit_failures,
            errors=total_unit_errors,
            all_passed=all_units_pass,
        ),
        unit_test_suites=unit_suites,
        oracle_summary=dict(
            checks_total=len(oracle_checks),
            checks_passed=sum(1 for c in oracle_checks if c['passed']),
            all_passed=all_oracles_pass,
        ),
        oracle_cross_checks=oracle_checks,
    )

    out_path = VERIF_DIR / 'CHECKS.json'
    out_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(
        f"CHECKS_STATUS {payload['status']} "
        f"UNIT={total_unit_tests - total_unit_failures - total_unit_errors}/{total_unit_tests} "
        f"ORACLES={payload['oracle_summary']['checks_passed']}/{payload['oracle_summary']['checks_total']}",
        flush=True,
    )
    return 0 if overall_pass else 1


if __name__ == '__main__':
    sys.exit(main())
