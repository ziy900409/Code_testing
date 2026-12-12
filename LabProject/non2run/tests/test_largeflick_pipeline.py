"""Pure-synthetic end-to-end pipeline and post-seal validator tests for LargeFlick 20 s biomechanics.

Builds a 100% synthetic miniature `--data-root` inside `tempfile.TemporaryDirectory()` with:
- Sealed synthetic upstream archives (`audit`, `angles`, `pairing`, `secondary_report`, `preflight`)
- Synthetic Vicon Intel float32 C3Ds (2000 Hz analog sEMG + 100 Hz `MOS1-3` ballistic/settle mouse
  trajectories, including an off-by-1 channel number variant `ExtRad.IM EMG9` vs `ExtRad.IM EMG10`;
  every sEMG channel carries seeded log-normal subject x condition x muscle and trial x muscle
  amplitude variability so contrasts and the F4 FE design are non-degenerate)
- Synthetic Cortex motion C3Ds (`trigger1` + 200 Hz `M1-3` mouse trajectories) + binary `.hpf`
  (`2025/02/15 14:23:01.1234567` 7-digit slash `RecordingDate`, multi-rate `2148.1481` /
  `2222.2222` Hz, an unselected extra retake `.hpf/.csv`, a `< 60 s` cross-condition switch
  washout vs short within-condition repeat rests, and an internal blank-timestamp + zero gap)
  paired with `.csv` exports
- Synthetic `All_Score.xlsx`, Cortex staging workbook, and `0.Document` `Order` (`S1..S12`) +
  `Sensor Name` workbook.

Contains zero real participant IDs, source filenames, or empirical study values.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timedelta
import gc
import html as html_lib
import io
import math
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
from typing import Any
import unittest
import xml.etree.ElementTree as ET

import ezc3d
import numpy as np
import openpyxl
import pandas as pd

_NON2RUN_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _NON2RUN_DIR / 'tools'
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from asymmetry_exploration import positive_trial  # noqa: E402
from asymmetry_exploration_run import fields, numeric_cell, sheet_rows  # noqa: E402
from cortex_staging_exploration import pair_staging_scores  # noqa: E402
from emg_cohort import CSV_NAMES, MUSCLES, PREFIXES  # noqa: E402
import largeflick_report as lf_report  # noqa: E402
import largeflick_run as lf_run  # noqa: E402
import largeflick_validate as lf_validate  # noqa: E402
from reproduction_io import load, new_archive, seal, sha, snapshot, verify_archive  # noqa: E402


SYNTH_SUBJECTS: tuple[tuple[str, str, str, int], ...] = (
    # (canonical_subject, score_subject, system, n_repeats_per_condition)
    ('SYN_V01', 'S1', 'Vicon', 3),
    ('SYN_V02', 'S2', 'Vicon', 3),
    ('SYN_V03', 'S3', 'Vicon', 2),
    ('SYN_V04', 'S4', 'Vicon', 2),
    ('SYN_V05', 'S5', 'Vicon', 2),
    ('SYN_V06', 'S6', 'Vicon', 2),
    ('SYN_C01', 'S9', 'Cortex', 3),
    ('SYN_C02', 'S10', 'Cortex', 2),
    ('SYN_C03', 'S11', 'Cortex', 2),
    ('SYN_C04', 'S12', 'Cortex', 2),
)

CONDITIONS: tuple[str, ...] = ('B', 'I', 'DA', 'HS')

# Cortex synthetic .hpf/.csv: each channel stores ceil(22.0 s * fs) samples at its native rate.
CORTEX_NOMINAL_RECORDING_S: float = 22.0
# Start-to-start gap before SYN_C02's cross-condition switch into DA (short-washout case).
SYN_C02_DA_SWITCH_START_GAP_S: int = 52


def _cortex_channel_rates() -> list[float]:
    return [2222.2222 if 'Quattro' in name else 2148.1481 for name in CSV_NAMES]


def _cortex_recording_duration_s() -> float:
    """Actual synthetic .hpf recording length (longest channel), i.e. slightly above 22.0 s."""
    return max(
        math.ceil(CORTEX_NOMINAL_RECORDING_S * fs) / fs for fs in _cortex_channel_rates()
    )

EXPECTED_CSV_OUTPUTS: tuple[str, ...] = (
    'trial_kinematics_and_scores.csv',
    'trial_channel_emg.csv',
    'vicon_phase_split_emg.csv',
    'f1_distal_rms_contrasts.csv',
    'f2_distal_p95env_contrasts.csv',
    'f3_wrist_balance_contrasts.csv',
    'k1_kinematics_contrasts.csv',
    'performance_reference_contrasts.csv',
    'speed_efficiency_and_adjusted_contrasts.csv',
    'f4_fe_cr1_models.csv',
    'f4_fe_partials.csv',
    'secondary_appendix_contrasts.csv',
    'subject_paired_differences.csv',
    'joint_subject_concordance.csv',
    'repeatability_within_condition_sd.csv',
    'sensitivities_consolidated.csv',
    'snr_stratification_audit.csv',
    'system_coverage_summary.csv',
    'cortex_order_audit.csv',
    'sensor_mapping.csv',
)


def _make_hpf_chunk(kind: int, payload: bytes | bytearray) -> bytes:
    return struct.pack('<IIq', kind, 0, 16 + len(payload)) + bytes(payload)


def _encode_synthetic_hpf(
    channels_spec: list[tuple[str, float, str, np.ndarray]],
    recording_date_str: str,
) -> bytes:
    """Encode a valid binary Delsys datx 0x10001 .hpf blob with 7-digit slash RecordingDate."""
    ch_root = ET.Element('ChannelInformationData')
    for idx, (ch_name, fs_hz, unit_str, _) in enumerate(channels_spec):
        el = ET.SubElement(ch_root, 'ChannelInformation')
        meta = {
            'Name': ch_name,
            'DataIndex': str(idx),
            'PerChannelSampleRate': f'{fs_hz:.4f}',
            'ChannelType': 'RandomDataChannel',
            'DataType': 'Float',
            'Unit': unit_str,
            'AssignedTimeChannelIndex': '-1',
            'InternalGain': '1',
            'ExternalGain': '1',
            'StartTrigger': 'synthetic_start',
            'StopTrigger': 'None',
        }
        for k, v in meta.items():
            ET.SubElement(el, k).text = v

    header_xml = (
        f'<HeaderInfoV1><RecordingDate>{recording_date_str}</RecordingDate>'
        f'<Comments>pure_synthetic_largeflick</Comments></HeaderInfoV1>'
    ).encode('ascii')
    chunk_header = _make_hpf_chunk(0x1000, struct.pack('<4sqq', b'datx', 0x10001, 0) + header_xml)
    chunk_info = _make_hpf_chunk(0x2000, struct.pack('<ii', 1, len(channels_spec)) + ET.tostring(ch_root))

    n_ch = len(channels_spec)
    desc_end_rel = 32 + 8 * n_ch  # relative to chunk start (chunk header is 16 bytes)
    raw_payloads: list[bytes] = []
    descriptors: list[tuple[int, int]] = []
    cur_rel = desc_end_rel
    for _, _, _, vec_f32 in channels_spec:
        arr32 = np.asarray(vec_f32, dtype='<f4')
        b_vec = arr32.tobytes()
        descriptors.append((cur_rel, len(b_vec)))
        raw_payloads.append(b_vec)
        cur_rel += len(b_vec)

    data_header = bytearray(16 + 8 * n_ch)
    struct.pack_into('<iqi', data_header, 0, 1, 0, n_ch)
    for idx, (rel_off, b_len) in enumerate(descriptors):
        struct.pack_into('<ii', data_header, 16 + 8 * idx, rel_off, b_len)
    chunk_data = _make_hpf_chunk(0x3000, bytes(data_header) + b''.join(raw_payloads))
    return chunk_header + chunk_info + chunk_data


def _synth_emg_carrier(n: int, fs: float, phase_shift: float) -> np.ndarray:
    """Deterministic unit-RMS sEMG carrier safely inside [83..223 Hz] away from all notches."""
    t = np.arange(n, dtype=np.float64) / float(fs)
    freqs = (83.0, 113.0, 137.0, 173.0, 211.0)
    sig = np.zeros(n, dtype=np.float64)
    for idx, f_hz in enumerate(freqs):
        sig += np.cos(2.0 * np.pi * f_hz * t + phase_shift + 0.7 * idx)
    sig /= math.sqrt(len(freqs) / 2.0)
    return sig


def _synth_mouse_trajectory(
    n_frames: int,
    fs: float,
    peak_flick_mm_s: float,
) -> np.ndarray:
    """Synthesize smooth [N, 3, 3] ballistic flick (0.30 s) + terminal settle (0.70 s) trajectory."""
    t = np.arange(n_frames, dtype=np.float64) / float(fs)
    phase = np.mod(t, 1.0)
    in_flick = phase < 0.30
    inst_spd = np.zeros(n_frames, dtype=np.float64)
    inst_spd[in_flick] = (
        peak_flick_mm_s * 0.5 * (1.0 - np.cos(2.0 * np.pi * phase[in_flick] / 0.30))
    )
    inst_spd[~in_flick] = 2.5 * 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.0 * t[~in_flick]))

    direction = np.where((np.floor(t).astype(int) % 2) == 0, 1.0, -1.0)
    vx = direction * inst_spd
    vy = 0.12 * inst_spd * np.cos(2.0 * np.pi * t)
    cx = np.r_[0.0, np.cumsum(0.5 * (vx[:-1] + vx[1:]) / float(fs))]
    cy = np.r_[0.0, np.cumsum(0.5 * (vy[:-1] + vy[1:]) / float(fs))]
    cz = np.full(n_frames, 16.0, dtype=np.float64)

    offsets = np.array(
        [[28.0, 0.0, 0.0], [-14.0, 18.0, 1.5], [-14.0, -18.0, -1.5]],
        dtype=np.float64,
    )
    return np.column_stack([cx, cy, cz])[:, None, :] + offsets[None, :, :]


def _write_vicon_c3d(
    path: Path,
    mouse_pts: np.ndarray,
    analog_labels: list[str],
    analog_signals_uv: np.ndarray,
) -> None:
    """Write a synthetic Vicon Intel float32 C3D (fm=100 Hz, fa=2000 Hz, ratio=20)."""
    n_frames = mouse_pts.shape[0]
    c = ezc3d.c3d()
    c['parameters']['POINT']['RATE']['value'] = [100.0]
    c['parameters']['POINT']['UNITS']['value'] = ['mm']
    c['parameters']['POINT']['LABELS']['value'] = ['Subj:WRIST', 'Subj:MOS1', 'Subj:MOS2', 'Subj:MOS3']

    pts_4x4 = np.ones((4, 4, n_frames), dtype=np.float64)
    pts_4x4[:3, 0, :] = 10.0
    for m_k in range(3):
        pts_4x4[:3, m_k + 1, :] = mouse_pts[:, m_k, :].T
    c['data']['points'] = pts_4x4
    c['data']['meta_points']['residuals'] = np.full((1, 4, n_frames), 0.2, dtype=np.float64)

    c['parameters']['ANALOG']['RATE']['value'] = [2000.0]
    c['parameters']['ANALOG']['LABELS']['value'] = analog_labels
    c['parameters']['ANALOG']['UNITS']['value'] = ['uV'] * len(analog_labels)
    c['data']['analogs'] = analog_signals_uv[None, :, :]
    path.parent.mkdir(parents=True, exist_ok=True)
    c.write(str(path))


def _write_cortex_motion_c3d(path: Path, mouse_pts: np.ndarray) -> None:
    """Write a synthetic Cortex motion C3D (fm=200 Hz, fa=2000 Hz, trigger1 onset at sample 400)."""
    n_frames = mouse_pts.shape[0]
    n_analog = n_frames * 10
    c = ezc3d.c3d()
    c['parameters']['POINT']['RATE']['value'] = [200.0]
    c['parameters']['POINT']['UNITS']['value'] = ['mm']
    c['parameters']['POINT']['LABELS']['value'] = ['M1', 'M2', 'M3', 'REF']

    pts_4x4 = np.ones((4, 4, n_frames), dtype=np.float64)
    for m_k in range(3):
        pts_4x4[:3, m_k, :] = mouse_pts[:, m_k, :].T
    pts_4x4[:3, 3, :] = 25.0
    c['data']['points'] = pts_4x4
    c['data']['meta_points']['residuals'] = np.full((1, 4, n_frames), 0.2, dtype=np.float64)

    # Non-degenerate tiny alternating baseline (+/-0.001 V) + sharp +5.0 V step at [400:650]
    trig = np.where((np.arange(n_analog) % 2) == 0, 0.001, -0.001).astype(np.float64)
    trig[400:650] = 5.0
    c['parameters']['ANALOG']['RATE']['value'] = [2000.0]
    c['parameters']['ANALOG']['LABELS']['value'] = ['trigger1']
    c['parameters']['ANALOG']['UNITS']['value'] = ['V']
    c['data']['analogs'] = trig[None, None, :]
    path.parent.mkdir(parents=True, exist_ok=True)
    c.write(str(path))


def _build_synthetic_study_root(root: Path) -> dict[str, str]:
    """Construct a complete miniature synthetic study root with sealed upstream archives."""
    rng = np.random.default_rng(20261211)

    # Precompute reusable carriers and timestamp columns for fast fixture construction
    n_vic_frames = 2050  # 20.5 s @ 100 Hz -> 41,000 analog samples @ 2000 Hz
    n_vic_analog = n_vic_frames * 20
    t_vic_an = np.arange(n_vic_analog, dtype=np.float64) / 2000.0
    vic_flick_env = np.where((np.mod(t_vic_an, 1.0) >= 0.04) & (np.mod(t_vic_an, 1.0) < 0.26), 1.65, 0.65)
    vic_carriers = np.stack(
        [_synth_emg_carrier(n_vic_analog, 2000.0, 0.31 * k) * vic_flick_env for k in range(len(MUSCLES))]
    )

    n_cor_frames = 4400  # 22.0 s @ 200 Hz (start_1based=201 -> [1.0s, 21.0s), trigger=0.2s -> EMG [0.8s, 20.8s))
    cor_rates = _cortex_channel_rates()
    cor_counts = [int(math.ceil(CORTEX_NOMINAL_RECORDING_S * fs)) for fs in cor_rates]
    n_cor_max = max(cor_counts)
    cor_ts_cols: list[np.ndarray] = []
    cor_carriers: list[np.ndarray] = []
    for idx, (fs, cnt) in enumerate(zip(cor_rates, cor_counts)):
        ts_full = np.full(n_cor_max, np.nan, dtype=np.float64)
        ts_full[:cnt] = (np.arange(cnt, dtype=np.float32) / np.float32(fs)).astype(np.float64)
        cor_ts_cols.append(ts_full)
        t_c = np.arange(cnt, dtype=np.float64) / fs
        c_env = np.where((np.mod(t_c, 1.0) >= 0.05) & (np.mod(t_c, 1.0) < 0.25), 1.55, 0.70)
        cor_carriers.append(_synth_emg_carrier(cnt, fs, 0.43 * idx) * c_env)

    doc_vicon_labels = [f'{p}.IM EMG{10 + i}' for i, p in enumerate(PREFIXES)]
    off_by_one_vicon_labels = list(doc_vicon_labels)
    off_by_one_vicon_labels[0] = f'{PREFIXES[0]}.IM EMG9'  # Off-by-1 variant (10 -> 9) on ECR!

    planned_orders: dict[str, list[str]] = {
        f'S{k}': (['B', 'I', 'DA', 'HS'] if (k % 2 == 1) else ['HS', 'DA', 'I', 'B'])
        for k in range(1, 13)
    }

    # 1. Create Order + Sensor Name workbook under 0.Document
    order_wb_rel = '0.Document/3.滑鼠特性測試順序與表格_非對稱滑鼠研究run3_2502.xlsx'
    order_wb_path = root / order_wb_rel
    order_wb_path.parent.mkdir(parents=True, exist_ok=True)
    wb_ord = openpyxl.Workbook()
    ws_sensor = wb_ord.active
    ws_sensor.title = 'Sensor Name'
    ws_sensor.append(['黏貼肌肉位置', 'Vicon', 'Cortex'])
    for m_name, v_lbl, c_lbl in zip(MUSCLES, doc_vicon_labels, CSV_NAMES):
        ws_sensor.append([f'合成貼點_{m_name[:6]}', v_lbl, c_lbl])

    ws_order = wb_ord.create_sheet('Order')
    ws_order.append(['Subject', 'CohortSystem', 'Cond1', 'Cond2', 'Cond3', 'Cond4'])
    for k in range(1, 13):
        slot = f'S{k}'
        sys_plan = 'Vicon' if k <= 8 else 'Cortex'
        ws_order.append([slot, sys_plan, *planned_orders[slot]])
    wb_ord.save(order_wb_path)
    wb_ord.close()

    # 2. Synthesize trials, workbooks (All_Score.xlsx & staging workbook), and raw binary files
    identity_mapping = {sc_s: subj for subj, sc_s, _, _ in SYNTH_SUBJECTS}
    wb_score = openpyxl.Workbook()
    ws_lf_score = wb_score.active
    ws_lf_score.title = 'LargeFlick'
    ws_lf_score.append(['subject', 'task', 'mouse', 'trial', 'Score', 'accuracy', 'hittcount'])

    staging_wb_rel = '1.Motion/2.Cortex/synthetic_cortex_staging.xlsx'
    staging_wb_path = root / staging_wb_rel
    staging_wb_path.parent.mkdir(parents=True, exist_ok=True)
    wb_stage = openpyxl.Workbook()
    default_st_sheet = wb_stage.active
    created_stage_sheets = False

    jobs_list: list[dict[str, Any]] = []
    raw_sources_list: list[dict[str, Any]] = []
    subjects_audit_rows: list[dict[str, Any]] = []
    subject_tasks_audit_rows: list[dict[str, Any]] = []

    cond_emg_mult = {'B': 0.84, 'I': 0.97, 'DA': 1.06, 'HS': 1.14}
    cond_acc_add = {'B': 3.5, 'I': 0.6, 'DA': -0.7, 'HS': -1.8}
    cond_spd_peak = {'B': 435.0, 'I': 425.0, 'DA': 418.0, 'HS': 428.0}

    # Physiological sEMG amplitude variability on every channel (log-normal multipliers):
    # - subject x condition x muscle response heterogeneity (sigma = 0.08 ln-units), so B-C
    #   contrasts and cross-muscle wrist balances have real between-subject variance instead of
    #   float32 round-off only (otherwise dz / p_t / speed-adjusted r2 are ratios of noise);
    # - trial x muscle repeat-to-repeat variability (sigma = 0.10 ln-units), so within-subject
    #   EMG is not a near-deterministic function of condition (otherwise the F4 FE design has
    #   VIF(emg_W) ~ 40 >= 20 and every SPEC 5.1 item 2 model is correctly NOT_ESTIMABLE).
    # A separate seeded generator keeps the kinematics / score draws of `rng` unchanged.
    emg_rng = np.random.default_rng(20261212)
    emg_subj_cond_sd = 0.08
    emg_trial_sd = 0.10

    def _write_cortex_hpf_and_csv(
        csv_p: Path,
        rec_dt_str: str,
        subj_gain: float,
        c_mult: float,
        implant_gap: bool = False,
        muscle_mult: np.ndarray | None = None,
    ) -> None:
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        hpf_p = csv_p.with_suffix('.hpf')
        ch_specs: list[tuple[str, float, str, np.ndarray]] = []
        csv_dict: dict[str, np.ndarray] = {}
        m_mult = np.ones(len(MUSCLES), dtype=np.float64) if muscle_mult is None else muscle_mult

        for m_i, (m_name, csv_col, fs, cnt) in enumerate(
            zip(MUSCLES, CSV_NAMES, cor_rates, cor_counts)
        ):
            is_prox = m_name in ('Biceps Brachii', 'Triceps Brachii')
            amp_uv = (2.6 if is_prox else (34.0 + 4.5 * m_i) * subj_gain * c_mult) * float(m_mult[m_i])
            vec_f32 = (cor_carriers[m_i] * amp_uv).astype(np.float32)
            ts_col = cor_ts_cols[m_i].copy()

            if implant_gap:
                # Implant 20-sample internal blank-timestamp + exact-zero gap inside [0.8s, 20.8s)
                vec_f32[12000:12020] = np.float32(0.0)
                ts_col[12000:12020] = np.nan

            ch_specs.append((csv_col, fs, 'uV', vec_f32))
            val_col = np.full(n_cor_max, np.nan, dtype=np.float64)
            val_col[:cnt] = vec_f32.astype(np.float64)
            t_header = 'X[s]' if m_i == 0 else f'X[s].{m_i}'
            csv_dict[t_header] = ts_col
            csv_dict[csv_col] = val_col

        hpf_p.write_bytes(_encode_synthetic_hpf(ch_specs, rec_dt_str))
        pd.DataFrame(csv_dict).to_csv(csv_p, index=False, na_rep='', float_format='%.9g')

    for s_idx, (subj, sc_subj, sys_name, n_rep) in enumerate(SYNTH_SUBJECTS):
        subj_gain = 1.0 + 0.12 * s_idx
        cond_order = planned_orders[sc_subj]

        ws_st = None
        if sys_name == 'Cortex':
            if not created_stage_sheets:
                default_st_sheet.title = sc_subj
                ws_st = default_st_sheet
                created_stage_sheets = True
            else:
                ws_st = wb_stage.create_sheet(sc_subj)
            ws_st.append(['Task', 'Mouse', 'Trial', 'Motion_File_C3D', 'EMG_File', 'start'])

        cur_dt = datetime(2025, 2, 15 + (s_idx % 4), 14, 10, 1, 0)
        n_subj_trials = 0
        subj_cond_muscle_mult = {
            cond: np.exp(emg_rng.normal(0.0, emg_subj_cond_sd, size=len(MUSCLES)))
            for cond in CONDITIONS
        }

        for c_pos, cond in enumerate(cond_order):
            if sys_name == 'Cortex' and c_pos > 0:
                # SYN_C02 switch to 'DA' gets a short ~30 s washout (< 60 s): 52 s start-to-start
                # minus the previous recording's actual length (22.000345 s, see
                # _cortex_recording_duration_s).
                if subj == 'SYN_C02' and cond == 'DA':
                    cur_dt += timedelta(seconds=SYN_C02_DA_SWITCH_START_GAP_S)
                else:
                    cur_dt += timedelta(seconds=150)

            for tr in range(1, n_rep + 1):
                n_subj_trials += 1
                if sys_name == 'Cortex' and tr > 1:
                    # Within-condition repeat rest = 35s - 22s = 13s (< 60s, must NOT flag washout!)
                    cur_dt += timedelta(seconds=35)

                job_id = f'JOB_{subj}_LF_{cond}_{tr:02d}'
                peak_spd = cond_spd_peak[cond] + 8.0 * s_idx + float(rng.normal(0.0, 12.0))
                acc = float(np.clip(87.0 + cond_acc_add[cond] + 0.3 * s_idx + rng.normal(0.0, 0.8), 65.0, 99.0))
                hits = int(round(38 + 0.3 * (acc - 86.0)))
                score_val = float(round(81000.0 + 450.0 * (acc - 86.0) + rng.normal(0.0, 300.0), 2))
                ws_lf_score.append([sc_subj, 'LargeFlick', cond, tr, score_val, round(acc, 3), hits])
                trial_muscle_mult = subj_cond_muscle_mult[cond] * np.exp(
                    emg_rng.normal(0.0, emg_trial_sd, size=len(MUSCLES))
                )

                if sys_name == 'Vicon':
                    m_rel = f'1.Motion/1.Vicon/{subj}/{subj}_LargeFlick_{cond}_{tr:02d}.c3d'
                    e_rel = m_rel
                    m_path = root / m_rel
                    pts_v = _synth_mouse_trajectory(n_vic_frames, 100.0, peak_spd)
                    v_labels = off_by_one_vicon_labels if subj == 'SYN_V01' else doc_vicon_labels

                    amps = np.array(
                        [
                            2.4 if m_name in ('Biceps Brachii', 'Triceps Brachii')
                            else (32.0 + 4.0 * mi) * subj_gain * cond_emg_mult[cond] * (1.0 + 0.03 * tr)
                            for mi, m_name in enumerate(MUSCLES)
                        ],
                        dtype=np.float64,
                    ) * trial_muscle_mult
                    an_sigs = vic_carriers * amps[:, None]
                    _write_vicon_c3d(m_path, pts_v, v_labels, an_sigs)
                    m_snap = snapshot(m_path)
                    e_snap = m_snap
                    start_1b = 1
                    stag_tr = None
                else:
                    c3d_name = f'{subj}_LargeFlick_{cond}_{tr:02d}_motion.c3d'
                    csv_name = f'{subj}_LargeFlick_{cond}_{tr:02d}_emg.csv'
                    m_rel = f'1.Motion/2.Cortex/{subj}/{c3d_name}'
                    e_rel = f'3.EMG/{subj}/{csv_name}'
                    m_path = root / m_rel
                    e_path = root / e_rel
                    pts_c = _synth_mouse_trajectory(n_cor_frames, 200.0, peak_spd)
                    _write_cortex_motion_c3d(m_path, pts_c)

                    # 7-digit fractional seconds slash RecordingDate!
                    rec_str = cur_dt.strftime('%Y/%m/%d %H:%M:%S') + f'.123456{tr}'
                    has_gap = bool(subj == 'SYN_C01' and cond == 'HS' and tr == 1)
                    _write_cortex_hpf_and_csv(
                        e_path,
                        rec_dt_str=rec_str,
                        subj_gain=subj_gain,
                        c_mult=cond_emg_mult[cond] * (1.0 + 0.03 * tr),
                        implant_gap=has_gap,
                        muscle_mult=trial_muscle_mult,
                    )
                    m_snap = snapshot(m_path)
                    e_snap = snapshot(e_path)
                    start_1b = 201
                    stag_tr = tr
                    assert ws_st is not None
                    ws_st.append(['LargeFlick', cond, tr, c3d_name, csv_name, start_1b])

                jobs_list.append(
                    dict(
                        job_id=job_id,
                        subject=subj,
                        system=sys_name,
                        task='LargeFlick',
                        condition=cond,
                        capture_trial=tr,
                        staging_trial=stag_tr,
                        path=m_rel,
                        sha256=m_snap['sha256'],
                        start_1based=start_1b,
                    )
                )
                raw_entry: dict[str, Any] = dict(
                    trial=job_id,
                    subject=subj,
                    score_subject=sc_subj,
                    system=sys_name,
                    task='LargeFlick',
                    condition=cond,
                    capture_trial=tr,
                    staging_trial=stag_tr,
                    start_1based=start_1b,
                    motion=dict(path=m_rel, status='PRESENT', **m_snap),
                    emg=dict(path=e_rel, status='PRESENT', **e_snap),
                )
                if sys_name == 'Cortex':
                    raw_entry['stage_emg_filename'] = Path(e_rel).name
                    raw_entry['stage_emg_filename_matches_manifest'] = True
                raw_sources_list.append(raw_entry)

        subjects_audit_rows.append(
            dict(subject=subj, score_subject=sc_subj, system=sys_name, expected_trials=n_subj_trials)
        )
        subject_tasks_audit_rows.append(
            dict(
                subject=subj,
                score_subject=sc_subj,
                system=sys_name,
                task='LargeFlick',
                expected_trials=n_subj_trials,
                raw_emg_present=n_subj_trials,
            )
        )

    # Unselected extra retake .hpf + .csv in SYN_C04 EMG directory
    extra_csv = root / '3.EMG/SYN_C04/SYN_C04_LargeFlick_DA_retake_extra.csv'
    _write_cortex_hpf_and_csv(
        extra_csv,
        rec_dt_str='2025/02/18 16:45:09.7654321',
        subj_gain=1.4,
        c_mult=1.05,
        implant_gap=False,
    )

    score_xlsx_path = root / 'All_Score.xlsx'
    wb_score.save(score_xlsx_path)
    wb_score.close()
    wb_stage.save(staging_wb_path)
    wb_stage.close()

    # 3. Extract exact workbook cell snapshots & verified capture pairs
    score_cells = sheet_rows(score_xlsx_path)
    staging_cells = sheet_rows(staging_wb_path)
    score_sha = snapshot(score_xlsx_path)['sha256']

    score_records: list[dict[str, Any]] = []
    sys_lookup = {s: sys_n for s, _, sys_n, _ in SYNTH_SUBJECTS}
    for row in score_cells:
        f = fields(row)
        subj_mapped = identity_mapping[f['subject']]
        score_records.append(
            dict(
                subject=subj_mapped,
                score_subject=f['subject'],
                system=sys_lookup[subj_mapped],
                task='LargeFlick',
                condition=f['mouse'],
                capture_trial=positive_trial(f['trial']),
                score_trial=f['trial'],
                score_grain='recording_trial',
                Score=numeric_cell(row['cells'].get('Score')),
                accuracy=numeric_cell(row['cells'].get('accuracy')),
                hittcount=numeric_cell(row['cells'].get('hittcount')),
                score_source=dict(workbook='All_Score.xlsx', sha256=score_sha, **row),
            )
        )
    verified_pairs, pair_failures, unmatched = pair_staging_scores(score_records, jobs_list, 'capture')
    assert not pair_failures and not unmatched

    # 4. Build and seal upstream archives (`audit`, `angles`, `pairing`, `secondary_report`, `preflight`)
    audit_rel = '6.Reproducibility/emg_source_completeness_20261203_02'
    angles_rel = '6.Reproducibility/cortex_staging_mr_angles_20261202_02'
    pairing_rel = '6.Reproducibility/cortex_staging_mr_analysis_20261202_01'
    secondary_rel = '6.Reproducibility/accuracy_hittcount_report_20261203_02'
    preflight_rel = '6.Reproducibility/largeflick_preflight_synth_01'

    angles_dir = new_archive(root, root / angles_rel)
    lf_run.save_json(
        angles_dir / 'run.json',
        dict(
            status='PASS_CORTEX_STAGING_MR_ANGLES',
            definition='M-R',
            staging_workbook=staging_wb_rel,
        ),
    )
    lf_run.save_json(angles_dir / 'identity_mapping.json', identity_mapping)
    lf_run.save_json(angles_dir / 'jobs.json', jobs_list)
    lf_run.save_json(angles_dir / 'score_cells.json', score_cells)
    lf_run.save_json(angles_dir / 'staging_cells.json', staging_cells)
    seal(angles_dir)

    pairing_dir = new_archive(root, root / pairing_rel)
    lf_run.save_json(
        pairing_dir / 'run.json',
        dict(status='PASS_CORTEX_STAGING_MR_ANALYSIS', trial_policy='capture'),
    )
    lf_run.save_json(pairing_dir / 'pairs.json', verified_pairs)
    seal(pairing_dir)

    sec_dir = new_archive(root, root / secondary_rel)
    lf_run.save_json(sec_dir / 'run.json', dict(status='PASS_SECONDARY_EXPLORATORY_REPORT'))
    lf_run.save_json(sec_dir / 'score_cells.json', score_cells)
    seal(sec_dir)

    audit_dir = new_archive(root, root / audit_rel)
    lf_run.save_json(
        audit_dir / 'run.json',
        dict(status='READ_ONLY_EMG_SOURCE_COMPLETENESS_AUDIT', formal_emg_usable=False),
    )
    lf_run.save_json(audit_dir / 'raw_trial_sources.json', raw_sources_list)
    pd.DataFrame(subjects_audit_rows).to_csv(audit_dir / 'subjects.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(subject_tasks_audit_rows).to_csv(
        audit_dir / 'subject_tasks.csv', index=False, encoding='utf-8-sig'
    )
    seal(audit_dir)

    preflight_dir = new_archive(root, root / preflight_rel)
    lf_run.save_json(
        preflight_dir / 'run.json',
        dict(status='PASS_LARGEFLICK_PREFLIGHT_SYNTHETIC', method_status='PROVISIONAL'),
    )
    seal(preflight_dir)

    return dict(
        audit=audit_rel,
        angles=angles_rel,
        pairing=pairing_rel,
        secondary_report=secondary_rel,
        order_workbook=order_wb_rel,
        preflight=preflight_rel,
    )


class TestLargeFlickPipelineAndValidator(unittest.TestCase):
    """Pure-synthetic end-to-end tests for largeflick_run.py and largeflick_validate.py."""

    _tmp_ctx: tempfile.TemporaryDirectory[str]
    root: Path
    paths: dict[str, str]
    sealed_report_rel: str
    sealed_report_dir: Path
    sealed_report_sha: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_ctx = tempfile.TemporaryDirectory(prefix='lf_biomech_synth_')
        cls.root = Path(cls._tmp_ctx.name).resolve() / 'study_root'
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.paths = _build_synthetic_study_root(cls.root)
        cls.sealed_report_rel = '6.Reproducibility/largeflick_biomechanics_synth_run_01'
        cls.sealed_report_dir = cls.root / cls.sealed_report_rel
        cls.sealed_report_sha = ''

    @classmethod
    def tearDownClass(cls) -> None:
        gc.collect()
        cls._tmp_ctx.cleanup()

    def _assert_zero_pii_or_filenames_in_stdout(self, stdout_text: str) -> None:
        forbidden_tokens = (
            'SYN_V',
            'SYN_C',
            '.c3d',
            '.hpf',
            '.csv',
            '.xlsx',
            'All_Score',
            'Traceback',
            'File "',
            '2025_02',
        )
        for tok in forbidden_tokens:
            self.assertNotIn(tok, stdout_text, f'Console stdout leaked forbidden token: {tok!r}')

    def _ensure_sealed_report(self) -> tuple[Path, str]:
        if self.sealed_report_dir.is_dir() and (self.sealed_report_dir / 'FINAL_HASHES.json').is_file():
            return self.sealed_report_dir, sha(self.sealed_report_dir / 'FINAL_HASHES.json')

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = lf_run.main(
                [
                    '--data-root',
                    str(self.root),
                    '--output',
                    self.sealed_report_rel,
                    '--audit',
                    self.paths['audit'],
                    '--angles',
                    self.paths['angles'],
                    '--pairing',
                    self.paths['pairing'],
                    '--secondary-report',
                    self.paths['secondary_report'],
                    '--order-workbook',
                    self.paths['order_workbook'],
                    '--preflight',
                    self.paths['preflight'],
                    '--confirm-vicon-numbering-variants',
                ]
            )
        self.assertEqual(rc, 0, f'Expected exit 0, got {rc}; stdout={buf.getvalue()}')
        self._assert_zero_pii_or_filenames_in_stdout(buf.getvalue())
        type(self).sealed_report_sha = sha(self.sealed_report_dir / 'FINAL_HASHES.json')
        return self.sealed_report_dir, self.sealed_report_sha

    def test_01_rejects_without_confirm_vicon_numbering_variants_and_preserves_incomplete(self) -> None:
        """Without --confirm-vicon-numbering-variants, largeflick_run.main rejects and keeps INCOMPLETE."""
        out_rel = '6.Reproducibility/largeflick_unconfirmed_vicon_01'
        out_dir = self.root / out_rel

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = lf_run.main(
                [
                    '--data-root',
                    str(self.root),
                    '--output',
                    out_rel,
                    '--audit',
                    self.paths['audit'],
                    '--angles',
                    self.paths['angles'],
                    '--pairing',
                    self.paths['pairing'],
                    '--secondary-report',
                    self.paths['secondary_report'],
                    '--order-workbook',
                    self.paths['order_workbook'],
                ]
            )

        self.assertEqual(rc, 1)
        self._assert_zero_pii_or_filenames_in_stdout(buf.getvalue())
        self.assertTrue((out_dir / 'INCOMPLETE').is_file())
        self.assertFalse((out_dir / 'FINAL_HASHES.json').exists())
        self.assertTrue((out_dir / 'failure.txt').is_file())
        run_obj = load(out_dir / 'run.json')
        self.assertEqual(run_obj['status'], 'INCOMPLETE')

        # Also directly verify Sensor Name off-by-1 mapping gate behavior
        wb_path = self.root / self.paths['order_workbook']
        ch_obs = pd.DataFrame(
            [
                dict(
                    subject='SYN_V01',
                    system='Vicon',
                    muscle=MUSCLES[0],
                    variant='primary_notched',
                    status='VALID',
                    raw_channel=f'{PREFIXES[0]}.IM EMG9',
                )
            ]
        )
        with tempfile.TemporaryDirectory() as sub_tmp:
            sub_p = Path(sub_tmp)
            with self.assertRaisesRegex(ValueError, 'OBSERVED_CHANNEL_DIFFERS'):
                lf_run.verify_sensor_mapping(wb_path, ch_obs, sub_p, confirm_number_variants=False)
            mapped = lf_run.verify_sensor_mapping(wb_path, ch_obs, sub_p, confirm_number_variants=True)
            v_ecr = mapped[(mapped['system'] == 'Vicon') & (mapped['muscle'] == MUSCLES[0])].iloc[0]
            self.assertEqual(v_ecr['mapping_status'], 'RESEARCHER_CONFIRMED_SAME_MUSCLE_NUMBER_VARIANT')

            # Wrong muscle prefix must still be rejected even when confirm_number_variants=True
            ch_bad_prefix = ch_obs.copy()
            ch_bad_prefix['raw_channel'] = 'WrongMuscle.IM EMG9'
            with self.assertRaisesRegex(ValueError, 'OBSERVED_CHANNEL_DIFFERS'):
                lf_run.verify_sensor_mapping(wb_path, ch_bad_prefix, sub_p, confirm_number_variants=True)

    def test_02_full_pipeline_seals_all_csvs_figures_reports_and_cortex_7digit_audit(self) -> None:
        """With --confirm-vicon-numbering-variants, largeflick_run.main seals complete archive."""
        report_dir, report_seal = self._ensure_sealed_report()
        self.assertEqual(len(report_seal), 64)
        self.assertFalse((report_dir / 'INCOMPLETE').exists())
        verify_archive(report_dir, expected_seal=report_seal)

        run_meta = load(report_dir / 'run.json')
        self.assertEqual(run_meta['status'], 'LARGEFLICK_BIOMECHANICS_EXPLORATORY_COMPLETE')
        self.assertEqual(run_meta['method_status'], 'PROVISIONAL')
        self.assertTrue(run_meta['source_invariance'])
        self.assertTrue(run_meta['upstream_archive_invariance'])
        self.assertEqual(run_meta['n_subjects'], 10)
        self.assertEqual(run_meta['n_trials'], 92)
        self.assertEqual(run_meta['figures_png_count'], 6)
        self.assertEqual(run_meta['figures_svg_count'], 6)

        self.assertEqual(
            load(report_dir / 'inputs_before.json'),
            load(report_dir / 'inputs_after.json'),
        )
        arc_inputs = load(report_dir / 'archive_inputs.json')
        self.assertEqual({r['role'] for r in arc_inputs}, {'audit', 'angles', 'pairing', 'secondary_report', 'preflight'})

        # Verify all 20 required CSV tables exist and parse cleanly
        for csv_name in EXPECTED_CSV_OUTPUTS:
            csv_p = report_dir / csv_name
            self.assertTrue(csv_p.is_file(), f'Missing CSV output: {csv_name}')
            df_loaded = pd.read_csv(csv_p)
            self.assertGreater(len(df_loaded.columns), 3, f'Malformed CSV header: {csv_name}')
            self.assertGreater(len(df_loaded), 0, f'Unexpected empty CSV table: {csv_name}')

        # Verify 6 PNG + 6 SVG figures (> 1024 bytes) and REPORT.md / REPORT.html
        for stem, _ in lf_report.FIGURE_SPECS:
            for ext in ('.png', '.svg'):
                fp = report_dir / 'figures' / f'{stem}{ext}'
                self.assertTrue(fp.is_file(), f'Missing figure {fp.name}')
                self.assertGreater(fp.stat().st_size, 1024)

        for doc_name in ('REPORT.md', 'REPORT.html'):
            dp = report_dir / doc_name
            self.assertTrue(dp.is_file())
            self.assertGreater(dp.stat().st_size, 1024)
            txt = dp.read_text(encoding='utf-8')
            self.assertIn('PROVISIONAL', txt)
            self.assertIn('ORDER_UNVERIFIED', txt)
            self.assertIn('DESCRIPTIVE_NON_CAUSAL', txt)

        # Verify sensor_mapping.csv captured off-by-1 variant confirmation
        smap = pd.read_csv(report_dir / 'sensor_mapping.csv')
        self.assertTrue(
            (smap['mapping_status'] == 'RESEARCHER_CONFIRMED_SAME_MUSCLE_NUMBER_VARIANT').any()
        )

        # Verify Cortex 7-digit slash RecordingDate, condition-switch washout < 60s, and extra retake
        cord = pd.read_csv(report_dir / 'cortex_order_audit.csv')
        self.assertTrue((cord['recording_date_frac_digits'] == 7).all())
        self.assertTrue((cord['recording_date_fmt'] == 'ymd_slash').all())

        # Within-condition repeat rows (is_condition_switch == False) must NEVER have short_washout_flag
        non_switch = cord[~cord['is_condition_switch'].astype(bool)]
        self.assertGreater(len(non_switch), 0)
        self.assertFalse(non_switch['short_washout_flag'].astype(bool).any())
        self.assertTrue(non_switch['between_condition_washout_s'].isna().all())

        # SYN_C02 switch to DA has a ~30 s washout (< 60.0 s -> short_washout_flag == True).
        # Washout = start-to-start gap (7-digit fractions truncate to the same microsecond, so
        # exactly 52 s) minus the previous .hpf's actual recording length ceil(22.0 * fs) / fs
        # = 22.000345 s at 2148.1481 Hz, i.e. 29.999655 s (a nominal-22.0 s shortcut gives 30.0).
        expected_washout_s = float(SYN_C02_DA_SWITCH_START_GAP_S) - _cortex_recording_duration_s()
        c02_da_sw = cord[
            (cord['subject'] == 'SYN_C02')
            & (cord['condition'] == 'DA')
            & cord['is_condition_switch'].astype(bool)
        ]
        self.assertEqual(len(c02_da_sw), 1)
        self.assertAlmostEqual(
            float(c02_da_sw.iloc[0]['between_condition_washout_s']), expected_washout_s, places=4
        )
        self.assertTrue(bool(c02_da_sw.iloc[0]['short_washout_flag']))

        # SYN_C04 unselected extra retake file detected
        c04_rows = cord[cord['subject'] == 'SYN_C04']
        self.assertTrue(c04_rows['has_extra_retake_subject'].astype(bool).all())
        self.assertTrue((c04_rows['n_unselected_extra_largeflick_hpf'] == 1).all())
        other_rows = cord[cord['subject'] != 'SYN_C04']
        self.assertFalse(other_rows['has_extra_retake_subject'].astype(bool).any())

        # Internal 20-sample blank-timestamp + zero gap on SYN_C01 HS trial 1 masked cleanly
        ch_df = pd.read_csv(report_dir / 'trial_channel_emg.csv')
        gap_rows = ch_df[
            (ch_df['subject'] == 'SYN_C01')
            & (ch_df['condition'] == 'HS')
            & (ch_df['capture_trial'] == 1)
            & (ch_df['variant'] == 'primary_notched')
        ]
        self.assertEqual(len(gap_rows), len(MUSCLES))
        self.assertTrue((gap_rows['status'] == 'VALID').all())
        self.assertTrue((gap_rows['blank_ts_in_window'] == 20).all())
        self.assertTrue((gap_rows['n_raw_bad_runs'] >= 1).all())

    def test_03_post_seal_validator_passes_raw_to_table_and_seals_validation_archive(self) -> None:
        """largeflick_validate.main passes 100% of independent raw-to-table checks and seals."""
        _, report_seal = self._ensure_sealed_report()
        val_rel = '6.Reproducibility/largeflick_biomechanics_synth_val_01'
        val_dir = self.root / val_rel

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = lf_validate.main(
                [
                    '--data-root',
                    str(self.root),
                    '--report',
                    self.sealed_report_rel,
                    '--report-seal',
                    report_seal,
                    '--output',
                    val_rel,
                ]
            )

        self.assertEqual(rc, 0, f'Validator failed with rc={rc}; stdout={buf.getvalue()}')
        self._assert_zero_pii_or_filenames_in_stdout(buf.getvalue())
        self.assertFalse((val_dir / 'INCOMPLETE').exists())
        self.assertTrue((val_dir / 'FINAL_HASHES.json').is_file())
        verify_archive(val_dir)

        val_run = load(val_dir / 'run.json')
        self.assertEqual(val_run['status'], 'PASS')
        self.assertTrue(val_run['all_passed'])
        self.assertEqual(val_run['method_status'], 'PROVISIONAL')
        self.assertEqual(val_run['report_seal_sha256'], report_seal)
        self.assertEqual(val_run['checks_failed'], 0)
        self.assertGreaterEqual(val_run['checks_passed'], 12)

        checks = load(val_dir / 'validation_checks.json')
        self.assertTrue(all(c.get('passed') is True for c in checks), f'Failed checks: {checks}')
        by_name = {c['check']: c for c in checks}
        self.assertEqual(by_name['raw_to_trial_spot_recomputation_sos_and_ba']['representative_trials_verified'], 10)
        self.assertEqual(by_name['recompute_f1_distal_rms_contrasts']['rows_checked'], 54)
        self.assertEqual(by_name['recompute_f2_distal_p95env_contrasts']['rows_checked'], 54)
        self.assertEqual(by_name['recompute_f3_wrist_balance_contrasts']['rows_checked'], 18)
        self.assertEqual(by_name['recompute_k1_kinematics_contrasts']['rows_checked'], 27)
        self.assertEqual(by_name['recompute_speed_efficiency_and_adjusted_contrasts']['rows_checked'], 54)
        self.assertEqual(by_name['recompute_f4a_f4b_fe_cr1_models']['rows_checked'], 36)
        self.assertTrue((val_dir / 'REPORT.md').is_file())
        self.assertTrue((val_dir / 'code_provenance.json').is_file())

    def test_04_validator_rejects_wrong_seal_and_tampered_report_byte_preserving_incomplete(self) -> None:
        """Wrong --report-seal or single-byte tampering causes largeflick_validate.main to exit 1."""
        report_dir, report_seal = self._ensure_sealed_report()

        # Case A: Wrong --report-seal against untampered archive
        val_wrong_rel = '6.Reproducibility/largeflick_val_wrong_seal_01'
        val_wrong_dir = self.root / val_wrong_rel
        wrong_seal = ('0' if report_seal[0] != '0' else 'f') * 64

        buf_a = io.StringIO()
        with contextlib.redirect_stdout(buf_a):
            rc_a = lf_validate.main(
                [
                    '--data-root',
                    str(self.root),
                    '--report',
                    self.sealed_report_rel,
                    '--report-seal',
                    wrong_seal,
                    '--output',
                    val_wrong_rel,
                ]
            )
        self.assertEqual(rc_a, 1)
        self._assert_zero_pii_or_filenames_in_stdout(buf_a.getvalue())
        self.assertTrue((val_wrong_dir / 'INCOMPLETE').is_file())
        self.assertFalse((val_wrong_dir / 'FINAL_HASHES.json').exists())
        self.assertEqual(load(val_wrong_dir / 'run.json')['status'], 'INCOMPLETE')

        # Case B: Single-byte tampering in a copy of the sealed report archive
        tampered_rep_rel = '6.Reproducibility/largeflick_tampered_report_copy_01'
        tampered_rep_dir = self.root / tampered_rep_rel
        shutil.copytree(report_dir, tampered_rep_dir)
        target_csv = tampered_rep_dir / 'f1_distal_rms_contrasts.csv'
        raw_b = bytearray(target_csv.read_bytes())
        raw_b[-5] = ord('9') if raw_b[-5] != ord('9') else ord('8')
        target_csv.write_bytes(bytes(raw_b))

        val_tamp_rel = '6.Reproducibility/largeflick_val_tampered_01'
        val_tamp_dir = self.root / val_tamp_rel
        buf_b = io.StringIO()
        with contextlib.redirect_stdout(buf_b):
            rc_b = lf_validate.main(
                [
                    '--data-root',
                    str(self.root),
                    '--report',
                    tampered_rep_rel,
                    '--report-seal',
                    report_seal,
                    '--output',
                    val_tamp_rel,
                ]
            )
        self.assertEqual(rc_b, 1)
        self._assert_zero_pii_or_filenames_in_stdout(buf_b.getvalue())
        self.assertTrue((val_tamp_dir / 'INCOMPLETE').is_file())
        self.assertFalse((val_tamp_dir / 'FINAL_HASHES.json').exists())
        self.assertEqual(load(val_tamp_dir / 'run.json')['status'], 'INCOMPLETE')

    def test_05_append_only_output_guard_rejects_existing_and_outside_root(self) -> None:
        """largeflick_run.main rejects already-existing stages and paths outside --data-root."""
        report_dir, report_seal = self._ensure_sealed_report()

        # Attempt to reuse existing sealed report output directory
        buf_dup = io.StringIO()
        with contextlib.redirect_stdout(buf_dup):
            rc_dup = lf_run.main(
                [
                    '--data-root',
                    str(self.root),
                    '--output',
                    self.sealed_report_rel,
                    '--confirm-vicon-numbering-variants',
                ]
            )
        self.assertNotEqual(rc_dup, 0)
        self._assert_zero_pii_or_filenames_in_stdout(buf_dup.getvalue())
        # Verify existing sealed archive remained completely untouched
        verify_archive(report_dir, expected_seal=report_seal)

        # Attempt to write outside --data-root
        outside_path = self.root.parent / 'outside_forbidden_stage'
        buf_out = io.StringIO()
        with contextlib.redirect_stdout(buf_out):
            rc_out = lf_run.main(
                [
                    '--data-root',
                    str(self.root),
                    '--output',
                    str(outside_path),
                    '--confirm-vicon-numbering-variants',
                ]
            )
        self.assertNotEqual(rc_out, 0)
        self.assertFalse(outside_path.exists())

    def test_06_sealed_report_is_untruncated_links_every_csv_and_md_html_are_in_parity(self) -> None:
        """REPORT.md / REPORT.html: no truncation, every CSV linked, identical headings and bullets."""
        report_dir, _ = self._ensure_sealed_report()
        md_text = (report_dir / 'REPORT.md').read_text(encoding='utf-8')
        html_text = (report_dir / 'REPORT.html').read_text(encoding='utf-8')
        _assert_report_presentation_contract(self, md_text, html_text)

        # Every CSV in the sealed stage (including all expected outputs) is linked from both documents.
        stage_csvs = sorted(p for p in report_dir.rglob('*.csv') if 'figures' not in p.relative_to(report_dir).parts)
        self.assertTrue(set(EXPECTED_CSV_OUTPUTS).issubset({p.name for p in stage_csvs}))
        for csv_path in stage_csvs:
            rel = csv_path.relative_to(report_dir).as_posix()
            self.assertIn(f']({rel})', md_text, f'REPORT.md does not link {rel}')
            if csv_path.stat().st_size > 1024:
                self.assertIn(f'href="{rel}"', html_text, f'REPORT.html does not link {rel}')
            else:
                anchor = 'datafile-' + re.sub(r'[^A-Za-z0-9_-]', '-', rel)
                self.assertIn(f'href="#{anchor}"', html_text, f'REPORT.html lacks in-page link for {rel}')
                self.assertIn(f'id="{anchor}"', html_text, f'REPORT.html lacks inline copy of {rel}')

        # Planned-order mapping source disclosure follows the sealed governance record.
        gov = load(report_dir / 'order_governance.json')
        if isinstance(gov, dict) and gov.get('order_mapping_source'):
            src = str(gov['order_mapping_source'])
            self.assertIn(src, md_text)
            self.assertIn(src, html_text)
            self.assertNotIn(lf_report.ORDER_MAPPING_FALLBACK_TEXT, md_text)
        else:
            self.assertIn(lf_report.ORDER_MAPPING_FALLBACK_TEXT, md_text)
            self.assertIn(lf_report.ORDER_MAPPING_FALLBACK_TEXT, html_text)


_MD_FENCE_RE = re.compile(r'```.*?```', flags=re.S)
_HTML_TAG_RE = re.compile(r'<[^>]+>')


def _md_inline_to_text(text: str) -> str:
    text = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', text)
    return re.sub(r'\s+', ' ', text.replace('**', '').replace('`', '')).strip()


def _html_inline_to_text(fragment: str) -> str:
    return re.sub(r'\s+', ' ', html_lib.unescape(_HTML_TAG_RE.sub('', fragment))).strip()


def _md_headings(md_text: str) -> list[tuple[int, str]]:
    body = _MD_FENCE_RE.sub('', md_text)
    return [
        (len(m.group(1)), _md_inline_to_text(m.group(2)))
        for m in re.finditer(r'^(#{1,3}) (.+)$', body, flags=re.M)
    ]


def _html_headings(html_text: str) -> list[tuple[int, str]]:
    return [
        (int(m.group(1)), _html_inline_to_text(m.group(2)))
        for m in re.finditer(r'<h([1-3])\b[^>]*>(.*?)</h\1>', html_text, flags=re.S)
    ]


def _md_list_items(md_text: str) -> list[str]:
    body = _MD_FENCE_RE.sub('', md_text)
    return [
        _md_inline_to_text(m.group(1))
        for m in re.finditer(r'^(?:> )?(?:- |\d+\. )(.+)$', body, flags=re.M)
    ]


def _html_list_items(html_text: str) -> list[str]:
    return [_html_inline_to_text(m.group(1)) for m in re.finditer(r'<li>(.*?)</li>', html_text, flags=re.S)]


def _md_section(md_text: str, heading_fragment: str) -> str:
    lines = md_text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith('#') and heading_fragment in ln)
    end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith('#')), len(lines))
    return '\n'.join(lines[start:end])


def _html_section(html_text: str, heading_fragment: str) -> str:
    head = re.search(r'<h[1-3]\b[^>]*>[^<]*' + re.escape(heading_fragment), html_text)
    if head is None:
        raise AssertionError(f'HTML heading not found: {heading_fragment}')
    start = head.end()
    nxt = re.search(r'<h[1-3]\b', html_text[start:])
    return html_text[start : start + nxt.start()] if nxt else html_text[start:]


_REQUIRED_REPORT_HEADINGS: tuple[str, ...] = (
    '推論層級與決策規則',
    '各分析範圍之最小可達精確 p（由資料計算）',
    '欄位說明',
    '樣本覆蓋與系統異質性',
    'LOW_SNR_FLAG 規則、保留政策與分層計數',
    'S1 系統分層相對 All 之方向翻轉計數',
    'Q2（速度—準確性取捨）解讀注意事項',
    'S2 逐人留一（LOO）範圍',
    '施測順序、洗滌與觸發稽核',
    'Vicon 規劃順序（ORDER_UNVERIFIED）',
    '方法限制與已知解讀',
    '品質控管計數',
    '資料檔',
)


def _assert_report_presentation_contract(tc: unittest.TestCase, md_text: str, html_text: str) -> None:
    for doc_text in (md_text, html_text):
        tc.assertNotIn('僅列示前', doc_text)
        tc.assertNotIn('嚴格限定', doc_text)
        for token in (
            'PROVISIONAL',
            'ORDER_UNVERIFIED',
            'DESCRIPTIVE_NON_CAUSAL',
            '絕不宣稱統計中介或因果路徑',
            lf_report.LABEL_POST_HOC,
        ):
            tc.assertIn(token, doc_text)

    md_heads = _md_headings(md_text)
    html_heads = _html_headings(html_text)
    tc.assertEqual(md_heads, html_heads, 'REPORT.md and REPORT.html heading lists differ')
    head_texts = [t for _, t in md_heads]
    for required in _REQUIRED_REPORT_HEADINGS:
        tc.assertTrue(any(required in t for t in head_texts), f'Missing report heading: {required}')
    numbered_h2 = [t for lvl, t in md_heads if lvl == 2]
    tc.assertEqual(
        [int(t.split('.', 1)[0]) for t in numbered_h2],
        list(range(1, len(numbered_h2) + 1)),
        'Top-level sections must be numbered consecutively',
    )
    tc.assertEqual(_md_list_items(md_text), _html_list_items(html_text), 'Prose bullets differ between MD and HTML')

    # S2 rows store LOO min/max in ci95_low/ci95_high: the report must render them under LOO headers.
    md_s2 = _md_section(md_text, 'S2 逐人留一（LOO）範圍')
    html_s2 = _html_section(html_text, 'S2 逐人留一（LOO）範圍')
    if 'S2_loo_stability' in md_s2:
        header_row = next(ln for ln in md_s2.splitlines() if ln.startswith('| sensitivity_id'))
        tc.assertIn('| loo_min |', header_row)
        tc.assertIn('| loo_max |', header_row)
        tc.assertNotIn('ci95_low', header_row)
        tc.assertIn('<th>loo_min</th>', html_s2)
        tc.assertIn('<th>loo_max</th>', html_s2)
        tc.assertNotIn('<th>ci95_low</th>', html_s2)


class TestLargeFlickReportPresentationUnits(unittest.TestCase):
    """Report-layer units that need no pipeline run (order-mapping disclosure and section contract)."""

    def test_01_order_mapping_source_text_variants(self) -> None:
        fallback = lf_report.ORDER_MAPPING_FALLBACK_TEXT
        self.assertEqual(fallback, '未記錄（假設 Order 表 S 編號＝成績表受試者編號，未經證實）')
        self.assertEqual(lf_report._order_mapping_source_text({}), fallback)
        self.assertEqual(lf_report._order_mapping_source_text(None), fallback)
        assumed = lf_report._order_mapping_source_text({'order_mapping_source': 'ASSUMED_SCORE_SUBJECT_NUMBER'})
        self.assertIn('ASSUMED_SCORE_SUBJECT_NUMBER', assumed)
        self.assertIn('未經證實', assumed)
        researcher = lf_report._order_mapping_source_text({'order_mapping_source': 'RESEARCHER_MAPPING'})
        self.assertIn('RESEARCHER_MAPPING', researcher)
        self.assertIn('order_governance.json', researcher)

    def test_02_minimal_report_renders_fallback_order_section_and_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix='lf_report_units_') as tmp_dir:
            manifest = lf_report.generate_largeflick_report_and_figures(
                out_dir=tmp_dir, suite_results={}, run_metadata={'analysis_date': 'SYNTH'}
            )
            md_text = Path(manifest['report_md']).read_text(encoding='utf-8')
            html_text = Path(manifest['report_html']).read_text(encoding='utf-8')
        _assert_report_presentation_contract(self, md_text, html_text)
        fallback = lf_report.ORDER_MAPPING_FALLBACK_TEXT
        self.assertIn(fallback, _md_section(md_text, '規劃順序對應來源'))
        self.assertIn(fallback, _html_section(html_text, '規劃順序對應來源'))
        self.assertIn('品質控管計數：未提供', md_text)
        self.assertIn('品質控管計數：未提供', html_text)
        self.assertEqual(len(manifest['verified_html_links']), 12)

    def test_03_researcher_mapping_and_qc_counts_are_disclosed(self) -> None:
        gov = {
            'order_mapping_source': 'RESEARCHER_MAPPING',
            'order_mapping_sha256': 'ab' * 32,
            'vicon_planned_order': [
                {
                    'subject': 'SYN_V01',
                    'score_subject': 'S1',
                    'planned_slot': 'S01',
                    'planned_condition_sequence': ['B', 'I', 'DA', 'HS'],
                    'planned_slot_source': 'RESEARCHER_MAPPING',
                    'order_status': 'ORDER_UNVERIFIED',
                }
            ],
        }
        qc_counts = {'n_trials': 4, 'n_channel_rows': 32, 'n_valid_channel_rows': 30, 'n_rejected_channel_rows': 2}
        with tempfile.TemporaryDirectory(prefix='lf_report_units_') as tmp_dir:
            manifest = lf_report.generate_largeflick_report_and_figures(
                out_dir=tmp_dir,
                suite_results={},
                run_metadata={'analysis_date': 'SYNTH', 'order_governance': gov, 'qc_counts': qc_counts},
            )
            md_text = Path(manifest['report_md']).read_text(encoding='utf-8')
            html_text = Path(manifest['report_html']).read_text(encoding='utf-8')
        _assert_report_presentation_contract(self, md_text, html_text)
        for doc_text in (md_text, html_text):
            self.assertNotIn(lf_report.ORDER_MAPPING_FALLBACK_TEXT, doc_text)
            self.assertIn('RESEARCHER_MAPPING', doc_text)
        vicon_md = _md_section(md_text, 'Vicon 規劃順序（ORDER_UNVERIFIED）')
        self.assertIn('| SYN_V01 | S1 | S01 | B->I->DA->HS | RESEARCHER_MAPPING | ORDER_UNVERIFIED |', vicon_md)
        vicon_html = _html_section(html_text, 'Vicon 規劃順序（ORDER_UNVERIFIED）')
        self.assertIn('<td>SYN_V01</td>', vicon_html)
        self.assertIn('<td>B-&gt;I-&gt;DA-&gt;HS</td>', vicon_html)
        self.assertIn('<td>ORDER_UNVERIFIED</td>', vicon_html)
        qc_md = _md_section(md_text, '品質控管計數')
        self.assertIn('| n_rejected_channel_rows |', qc_md)
        self.assertNotIn('品質控管計數：未提供', md_text)


if __name__ == '__main__':
    unittest.main()
