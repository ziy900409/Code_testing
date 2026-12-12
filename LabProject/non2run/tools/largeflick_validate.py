"""Independent mathematical oracles and post-seal archive validator for LargeFlick 20 s biomechanics.

Implements verification/largeflick_biomechanics/SPEC.md §§2-7 WITHOUT importing or calling
`largeflick_signal`, `largeflick_kinematics`, `largeflick_stats`, `largeflick_report`, or
`largeflick_run`:
1. Verifies `verify_archive(report_dir, expected_seal=args.report_seal)`, `FINAL_HASHES.json`
   SHA-256 seal, and `run.json` (`status == 'LARGEFLICK_BIOMECHANICS_EXPLORATORY_COMPLETE'`,
   `method_status == 'PROVISIONAL'`).
2. Re-hashes every file recorded in `inputs_before.json` and `inputs_after.json` directly on disk
   (`source_invariance == True`), re-verifies all upstream archive seals (`archive_inputs.json`),
   and independently verifies `All_Score.xlsx` & staging workbook exact-cell equivalence via
   `openpyxl`.
3. Performs raw-to-trial independent spot-recomputation across representative trials from EVERY
   subject and EVERY system (Vicon C3D analog sEMG + `MOS1-3` kinematics + single-clock ballistic
   flick/settle phase split; Cortex `.hpf` + `.csv` + motion C3D `trigger1` + `M1-3` kinematics +
   7-digit slash `RecordingDate` + `float32_division` clock) using BOTH:
     - Independent SOS formula + manual cumulative-sum sliding 50 ms RMS check (`rtol=1e-9, atol=1e-9`)
     - Alternative BA transfer-function (`output='ba'` + `filtfilt`) check (`rtol=1e-6, atol=1e-6`)
4. Independently recomputes 100% of rows in:
     - `f1_distal_rms_contrasts.csv` (`m = 18`)
     - `f2_distal_p95env_contrasts.csv` (`m = 18`)
     - `f3_wrist_balance_contrasts.csv` (`m = 6`)
     - `k1_kinematics_contrasts.csv` (`m = 9`)
     - `performance_reference_contrasts.csv` (`m = 3`)
     - `speed_efficiency_and_adjusted_contrasts.csv` (`m = 18` + closed-form OLS at `Delta speed = 0`)
     - Primary `F4a` & `F4b` models in `f4_fe_cr1_models.csv` (`m = 6`, manual QR orthogonal
       projection Frisch-Waugh-Lovell + cluster score `CR1 / t(G - 1)`)
   directly from `trial_channel_emg.csv` & `trial_kinematics_and_scores.csv` at `rtol=1e-9, atol=1e-9`.
5. Verifies all 6 `.png` + 6 `.svg` figures (`> 1024` bytes), `REPORT.md` & `REPORT.html`
   (`> 1024` bytes, `PROVISIONAL` governance disclosures), and 100% of local HTML/Markdown links.
6. Writes `validation_checks.json`, `code_provenance.json`, `REPORT.md`, `run.json`, and seals
   the validation stage via `reproduction_io.seal`.

Console stdout prints ONLY fixed uppercase status tokens and aggregate counts (zero PII or paths).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
from html.parser import HTMLParser
import io
import itertools
import json
import math
from pathlib import Path
import re
import struct
import sys
import traceback
from typing import Any, Iterable

from detecta import detect_onset
import ezc3d
import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter
import pandas as pd
from scipy import signal, stats

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from hpf_export import decode_hpf  # noqa: E402
from reproduction_io import (  # noqa: E402
    load,
    new_archive,
    no_links,
    provenance,
    seal,
    sha,
    snapshot,
    source,
    verify_archive,
)

# ---------------------------------------------------------------------------
# Pre-locked SPEC Constants (Declared Independently of largeflick_* Modules)
# ---------------------------------------------------------------------------
ORACLE_PRIMARY_MUSCLES: tuple[str, ...] = (
    'Extensor Carpi Radialis',
    'Extensor Carpi Ulnaris',
    'Flexor Carpi Radialis',
    '1st Dorsal Interosseous',
    'Abductor Digiti Quinti',
    'Extensor Indicis',
)
ORACLE_SECONDARY_MUSCLES: tuple[str, ...] = (
    'Biceps Brachii',
    'Triceps Brachii',
)
ORACLE_ALL_MUSCLES: tuple[str, ...] = ORACLE_PRIMARY_MUSCLES + ORACLE_SECONDARY_MUSCLES
ORACLE_CONDITIONS: tuple[str, ...] = ('B', 'I', 'DA', 'HS')
ORACLE_CONTRASTS: tuple[tuple[str, str], ...] = (
    ('B', 'I'),
    ('B', 'DA'),
    ('B', 'HS'),
)
ORACLE_SCOPES: tuple[str, ...] = ('All', 'Vicon', 'Cortex')
ORACLE_KINEMATICS_METRICS: tuple[str, ...] = (
    'mean_speed_mm_s',
    'peak_speed_p95_mm_s',
    'low_speed_fraction_50',
)
ORACLE_PERF_ENDPOINTS: tuple[str, ...] = ('Score', 'accuracy', 'hittcount')
ORACLE_BALANCE_METRICS: tuple[str, ...] = ('ext_flex_balance', 'rad_uln_balance')

ORACLE_BANDPASS_HZ: list[float] = [20.0 / 0.802, 450.0 / 0.802]
ORACLE_KIN_CUTOFF_HZ: float = 10.0 / 0.802
ORACLE_NOTCH: dict[str, list[list[float]]] = {
    'Vicon': [
        [49.0, 51.0],
        [99.5, 100.5],
        [149.5, 150.5],
        [199.5, 200.5],
        [249.5, 250.5],
        [299.5, 300.5],
        [349.5, 350.5],
        [295.0, 297.0],
        [369.0, 371.0],
        [73.0, 75.0],
        [399.0, 401.0],
    ],
    'Cortex': [
        [59.0, 61.0],
        [295.5, 296.5],
        [369.5, 370.5],
        [179.0, 181.0],
        [299.0, 301.0],
        [419.0, 421.0],
    ],
}
ORACLE_UNIT_TO_UV: dict[str, float] = {
    'v': 1e6,
    'mv': 1e3,
    'uv': 1.0,
    'µv': 1.0,
    'μv': 1.0,
}
ORACLE_UNIT_TO_MM: dict[str, float] = {'mm': 1.0, 'cm': 10.0, 'm': 1000.0}

ORACLE_FIGURE_STEMS: tuple[str, ...] = (
    'fig01_performance_and_kinematics_contrasts',
    'fig02_f1_rms_and_f2_burst_forest',
    'fig03_f3_wrist_balance_and_speed_efficiency',
    'fig04_f4_within_subject_fe_partial',
    'fig05_joint_concordance_and_vicon_phases',
    'fig06_snr_loo_and_order_diagnostics',
)

_ORACLE_YMD_RE = re.compile(
    r'^(\d{4})([/-])(\d{1,2})\2(\d{1,2})[T\s]+'
    r'(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?'
    r'(?:\s*(AM|PM|am|pm))?'
    r'(?:\s*(?:Z|z|[+-]\d{2}(?::?\d{2})?))?$'
)


# ---------------------------------------------------------------------------
# 1. Independent Mathematical & Signal / Kinematics Oracles
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, obj: Any) -> None:
    Path(path).write_text(
        json.dumps(_sanitize_json(obj), ensure_ascii=True, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )


def _is_null(v: Any) -> bool:
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except Exception:
        return False


def _close_or_both_null(
    a: Any,
    b: Any,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> tuple[bool, float | None]:
    a_null = _is_null(a)
    b_null = _is_null(b)
    if a_null and b_null:
        return True, 0.0
    if a_null != b_null:
        return False, None
    fa = float(a)
    fb = float(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return False, None
    diff = abs(fa - fb)
    ok = bool(math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol))
    return ok, diff


def _oracle_sheet_rows(xlsx_path: Path) -> list[dict[str, Any]]:
    """Independent openpyxl cell-by-cell reader verifying value, cache, data_type, and coordinate."""
    raw = xlsx_path.read_bytes()
    wb_f = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=False, keep_links=False)
    wb_c = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True, keep_links=False)
    rows: list[dict[str, Any]] = []
    try:
        for sn in wb_f.sheetnames:
            fi = wb_f[sn].iter_rows()
            ci = wb_c[sn].iter_rows()
            header = [cell.value for cell in next(fi)]
            next(ci)
            non_null_h = [h for h in header if h is not None]
            if len(non_null_h) != len(set(non_null_h)):
                raise ValueError('ORACLE_DUPLICATE_WORKBOOK_HEADER')
            for row_num, (fr, cr) in enumerate(zip(fi, ci, strict=True), 2):
                if not any(x.value is not None for x in fr):
                    continue
                cells = {
                    h: dict(
                        cell=f'{get_column_letter(col_i)}{row_num}',
                        value=x.value,
                        cache=y.value,
                        type=x.data_type,
                    )
                    for col_i, (h, x, y) in enumerate(zip(header, fr, cr, strict=True), 1)
                    if h is not None
                }
                rows.append(dict(sheet=sn, excel_row=row_num, cells=cells))
    finally:
        wb_f.close()
        wb_c.close()
    return rows


def oracle_parse_hpf_recording_date(text: str | None) -> tuple[datetime | None, int]:
    """Independent 7-digit slash/ISO Delsys .hpf RecordingDate parser."""
    if text is None:
        return None, 0
    s = str(text).strip()
    if not s:
        return None, 0
    m = _ORACLE_YMD_RE.match(s)
    if m is None:
        return None, 0
    yr, _, mo, dy, hr, mn, sc, frac, ampm = m.groups()
    h24 = int(hr)
    if ampm is not None:
        if h24 < 1 or h24 > 12:
            return None, 0
        h24 = (h24 % 12) + (12 if ampm.upper() == 'PM' else 0)
    frac_len = len(frac) if frac else 0
    micro = int(((frac or '') + '000000')[:6])
    try:
        return datetime(int(yr), int(mo), int(dy), h24, int(mn), int(sc), micro), frac_len
    except ValueError:
        return None, 0


def oracle_verify_float32_clock(ts: np.ndarray, fs: float, tol_s: float = 1e-4) -> float:
    """Independent float32(row)/float32(fs) CSV clock verification."""
    arr = np.asarray(ts, dtype=np.float64)
    fin = np.flatnonzero(np.isfinite(arr))
    if fin.size < 3 or np.any(np.diff(arr[fin]) <= 0.0):
        raise ValueError('ORACLE_INVALID_OR_NONMONOTONIC_CLOCK')
    pred = (fin.astype(np.float32) / np.float32(fs)).astype(np.float64)
    max_err = float(np.max(np.abs(arr[fin] - pred)))
    if max_err > tol_s:
        raise ValueError('ORACLE_CLOCK_EXCEEDS_FLOAT32_TOLERANCE')
    return max_err


def _oracle_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for idx, flag in enumerate(np.asarray(mask, dtype=bool)):
        if flag and not in_run:
            start = idx
            in_run = True
        elif not flag and in_run:
            runs.append((start, idx))
            in_run = False
    if in_run:
        runs.append((start, len(mask)))
    return runs


def oracle_build_bad_masks(
    x: np.ndarray,
    fs: float,
    blank_ts_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent bad-sample & +/-0.05 s guard-buffer mask builder."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    finite = np.isfinite(arr)
    raw_bad = ~finite
    if blank_ts_mask is not None:
        raw_bad |= np.asarray(blank_ts_mask, dtype=bool)

    for s, e in _oracle_true_runs(finite & (arr == 0.0)):
        if (e - s) >= 10:
            raw_bad[s:e] = True

    const_min = max(2, int(math.ceil(0.01 * fs - 1e-12)))
    if n >= const_min:
        same_next = finite[:-1] & finite[1:] & (arr[:-1] == arr[1:])
        for s, e in _oracle_true_runs(same_next):
            if ((e - s) + 1) >= const_min:
                raw_bad[s : e + 1] = True

    guard_n = int(round(0.05 * fs))
    guarded = raw_bad.copy()
    if guard_n > 0:
        for s, e in _oracle_true_runs(raw_bad):
            guarded[max(0, s - guard_n) : min(n, e + guard_n)] = True
    return raw_bad, guarded


def oracle_emg_channel(
    x: np.ndarray,
    fs: float,
    system: str,
    unit: str,
    blank_ts_mask: np.ndarray | None = None,
    apply_notch: bool = True,
    filter_mode: str = 'sos',
) -> dict[str, Any]:
    """Independent 20 s LargeFlick EMG channel processor supporting both SOS and BA filter modes."""
    arr = np.asarray(x, dtype=np.float64)
    scale_uv = ORACLE_UNIT_TO_UV.get(str(unit).strip().lower())
    if scale_uv is None:
        return dict(status='REJECTED', reason='UNKNOWN_SIGNAL_UNIT')

    raw_bad, guarded = oracle_build_bad_masks(arr, fs=fs, blank_ts_mask=blank_ts_mask)
    nyq = 0.5 * float(fs)
    active_bands = [b for b in ORACLE_NOTCH[system] if b[1] < nyq]

    n = arr.size
    bp_sig = np.zeros(n, dtype=np.float64)
    nt_sig = np.zeros(n, dtype=np.float64)
    short_mask = np.zeros(n, dtype=bool)

    if filter_mode == 'sos':
        bp_f = signal.butter(2, ORACLE_BANDPASS_HZ, btype='bandpass', fs=fs, output='sos')
        nt_list = [signal.butter(2, b, btype='bandstop', fs=fs, output='sos') for b in active_bands]
        for s, e in _oracle_true_runs(~raw_bad):
            if (e - s) < 31:
                short_mask[s:e] = True
                continue
            seg_bp = signal.sosfiltfilt(bp_f, arr[s:e], padtype='odd', padlen=15)
            bp_sig[s:e] = seg_bp
            seg_nt = seg_bp.copy()
            for nf in nt_list:
                seg_nt = signal.sosfiltfilt(nf, seg_nt, padtype='odd', padlen=15)
            nt_sig[s:e] = seg_nt
    elif filter_mode == 'ba':
        bp_b, bp_a = signal.butter(2, ORACLE_BANDPASS_HZ, btype='bandpass', fs=fs, output='ba')
        nt_ba = [signal.butter(2, b, btype='bandstop', fs=fs, output='ba') for b in active_bands]
        for s, e in _oracle_true_runs(~raw_bad):
            if (e - s) < 31:
                short_mask[s:e] = True
                continue
            seg_bp = signal.filtfilt(bp_b, bp_a, arr[s:e], padtype='odd', padlen=15)
            bp_sig[s:e] = seg_bp
            seg_nt = seg_bp.copy()
            for nb, na in nt_ba:
                seg_nt = signal.filtfilt(nb, na, seg_nt, padtype='odd', padlen=15)
            nt_sig[s:e] = seg_nt
    else:
        raise ValueError(f'UNKNOWN_FILTER_MODE:{filter_mode}')

    z_uv = (nt_sig if apply_notch else bp_sig) * scale_uv
    clean_mask = (~guarded) & (~short_mask)
    raw_bad_frac = float(np.mean(raw_bad))
    clean_frac = float(np.mean(clean_mask))
    n_clean = int(np.sum(clean_mask))

    if raw_bad_frac >= 0.05 or clean_frac < 0.50 or n_clean < 31:
        return dict(status='INSUFFICIENT_CLEAN_SUPPORT')

    # Manual cumulative-sum 50 ms 100%-clean sliding RMS burst envelope
    w = int(round(0.050 * fs))
    z_clean_zeroed = np.where(clean_mask, z_uv, 0.0)
    sq_cs = np.empty(n + 1, dtype=np.float64)
    sq_cs[0] = 0.0
    np.cumsum(z_clean_zeroed * z_clean_zeroed, out=sq_cs[1:])
    bad_int = (~clean_mask).astype(np.int64)
    bad_cs = np.empty(n + 1, dtype=np.int64)
    bad_cs[0] = 0
    np.cumsum(bad_int, out=bad_cs[1:])

    win_clean = (bad_cs[w:] - bad_cs[:-w]) == 0
    env_uv = np.sqrt(np.maximum(0.0, (sq_cs[w:] - sq_cs[:-w])[win_clean] / float(w)))

    # SPEC §3.2(2): insufficient 100%-clean windows -> envelope metrics NaN only; channel stays VALID.
    min_win = max(10, int(math.ceil(0.50 * max(1, n - w + 1))))
    env_ok = len(env_uv) >= min_win

    raw_c = arr[clean_mask]
    bp_c = bp_sig[clean_mask]
    nt_c_uv = nt_sig[clean_mask] * scale_uv
    z_c_uv = z_uv[clean_mask]

    raw_pow = float(np.mean(raw_c * raw_c))
    bp_pow_frac = float(np.mean(bp_c * bp_c) / raw_pow) if raw_pow > 0.0 else 0.0
    notch_rms_uv = float(math.sqrt(float(np.mean(nt_c_uv * nt_c_uv))))
    rms_uv = float(math.sqrt(float(np.mean(z_c_uv * z_c_uv))))
    low_snr = bool((bp_pow_frac < 0.15) or (notch_rms_uv < 5.0))
    mav_uv = float(np.mean(np.abs(z_c_uv)))
    iemg_uv_s = float(20.0 * mav_uv)
    if env_ok:
        p50, p90, p95 = [float(q) for q in np.quantile(env_uv, [0.50, 0.90, 0.95], method='linear')]
        btr = float(p95 / p50) if p50 > 0.0 else float('nan')
    else:
        p50 = p90 = p95 = btr = float('nan')

    return dict(
        status='VALID',
        raw_bad_fraction=raw_bad_frac,
        guarded_bad_fraction=float(np.mean(guarded)),
        clean_fraction=clean_frac,
        n_clean_samples=n_clean,
        n_clean_burst_windows=int(len(env_uv)),
        bandpass_power_fraction=bp_pow_frac,
        notch_rms_uv=notch_rms_uv,
        low_snr_flag=low_snr,
        rms_uv=rms_uv,
        p95_env_uv=p95,
        p90_env_uv=p90,
        p50_env_uv=p50,
        burst_tonic_ratio=btr,
        mav_uv=mav_uv,
        iemg_uv_s=iemg_uv_s,
        z_uv=z_uv,
        clean_mask=clean_mask,
    )


def _ceil_sample_snap(val: float) -> int:
    nearest = round(val)
    return int(nearest) if abs(val - nearest) < 1e-8 else math.ceil(val)


def _oracle_segment_speed(
    speed: np.ndarray,
    fs: float,
    threshold: float,
    min_move_s: float = 0.10,
    merge_gap_s: float = 0.05,
) -> np.ndarray:
    moving = np.asarray(speed > threshold, dtype=bool).copy()

    def _state_runs(m: np.ndarray) -> list[tuple[int, int, bool]]:
        edges = np.r_[0, np.flatnonzero(m[1:] != m[:-1]) + 1, len(m)]
        return [(int(a), int(b), bool(m[a])) for a, b in zip(edges[:-1], edges[1:])]

    for a, b, st in _state_runs(moving):
        if (not st) and a > 0 and b < len(speed) and ((b - a) / fs) < (merge_gap_s - 1e-12):
            moving[a:b] = True
    for a, b, st in _state_runs(moving):
        if st and ((b - a) / fs) < (min_move_s - 1e-12):
            moving[a:b] = False
    return moving


def oracle_mouse_kinematics(
    c3d_path: Path,
    system: str,
    start_1based: int,
    seconds: int = 20,
    filter_mode: str = 'sos',
) -> dict[str, Any]:
    """Independent 20 s horizontal mouse centroid kinematics in SOS or BA filter mode."""
    c = ezc3d.c3d(str(c3d_path))
    pt_p = c['parameters']['POINT']
    labels = [str(lbl).strip() for lbl in pt_p['LABELS']['value']]
    for sfx in ('2', '3'):
        k = f'LABELS{sfx}'
        if k in pt_p and 'value' in pt_p[k]:
            labels.extend(str(lbl).strip() for lbl in pt_p[k]['value'])

    fs = float(pt_p['RATE']['value'][0])
    unit = str(pt_p['UNITS']['value'][0]).strip().lower()
    scale_mm = ORACLE_UNIT_TO_MM[unit]

    m_indices: list[int] = []
    for k_i in range(1, 4):
        allowed = {f'M{k_i}', f'MOS{k_i}'} if system == 'Vicon' else {f'M{k_i}'}
        hits = [idx for idx, lbl in enumerate(labels) if lbl.split(':')[-1] in allowed]
        if len(hits) != 1:
            raise ValueError('ORACLE_MOUSE_MARKER_AMBIGUOUS')
        m_indices.append(hits[0])

    pts = np.asarray(c['data']['points'][:3, m_indices, :].transpose(2, 1, 0), dtype=np.float64)
    res = np.asarray(c['data']['meta_points']['residuals'][0, m_indices, :].T, dtype=np.float64)

    start0 = int(start_1based) - 1
    lo = _ceil_sample_snap(float(start0))
    hi = _ceil_sample_snap(float(start0) + float(seconds) * fs)
    if lo < 0 or hi > pts.shape[0] or hi <= lo:
        return dict(status='KINEMATICS_UNAVAILABLE')

    raw_pts = pts[lo:hi]
    raw_res = res[lo:hi]
    if (not np.isfinite(raw_pts).all()) or (not np.isfinite(raw_res).all()) or np.any(raw_res < 0.0):
        return dict(status='KINEMATICS_UNAVAILABLE')

    scaled_mm = raw_pts * scale_mm
    if filter_mode == 'sos':
        sos = signal.butter(2, ORACLE_KIN_CUTOFF_HZ, btype='lowpass', fs=fs, output='sos')
        filt = signal.sosfiltfilt(sos, scaled_mm, axis=0, padtype='odd', padlen=9)
    elif filter_mode == 'ba':
        b, a = signal.butter(2, ORACLE_KIN_CUTOFF_HZ, btype='lowpass', fs=fs, output='ba')
        filt = signal.filtfilt(b, a, scaled_mm, axis=0, padtype='odd', padlen=9)
    else:
        raise ValueError(f'UNKNOWN_FILTER_MODE:{filter_mode}')

    centroid_xy = np.mean(filt[:, :, :2], axis=1)
    dxy = np.diff(centroid_xy, axis=0)
    speed = np.sqrt(dxy[:, 0] ** 2 + dxy[:, 1] ** 2) * fs

    mov_50 = _oracle_segment_speed(speed, fs, 50.0)
    ls_50 = float(np.mean(~mov_50))
    mov_med_50 = float(np.median(speed[mov_50])) if np.any(mov_50) else float('nan')
    ls_25 = float(np.mean(~_oracle_segment_speed(speed, fs, 25.0)))
    ls_100 = float(np.mean(~_oracle_segment_speed(speed, fs, 100.0)))
    ls_150 = float(np.mean(~_oracle_segment_speed(speed, fs, 150.0)))
    q50, q90, q95 = [float(q) for q in np.quantile(speed, [0.50, 0.90, 0.95], method='linear')]

    return dict(
        status='VALID_KINEMATICS',
        fs_hz=fs,
        mean_speed_mm_s=float(np.mean(speed)),
        total_path_mm=float(np.sum(speed) / fs),
        median_speed_mm_s=q50,
        peak_speed_p90_mm_s=q90,
        peak_speed_p95_mm_s=q95,
        max_speed_mm_s=float(np.max(speed)),
        low_speed_fraction_50=ls_50,
        moving_speed_median_50=mov_med_50,
        low_speed_fraction_25=ls_25,
        low_speed_fraction_100=ls_100,
        low_speed_fraction_150=ls_150,
        moving_mask_50=mov_50,
    )


def oracle_vicon_phase_split(
    z_uv: np.ndarray,
    clean_mask: np.ndarray,
    fa: float,
    fm: float,
    ratio: int,
    moving_mask_50: np.ndarray,
) -> dict[str, Any]:
    """Independent Vicon single-clock flick vs settle phase-split EMG RMS oracle."""
    mov_analog = np.repeat(np.asarray(moving_mask_50, dtype=bool), int(ratio))
    n_cov = len(mov_analog)
    c_sub = np.asarray(clean_mask[:n_cov], dtype=bool)
    z_sub = np.asarray(z_uv[:n_cov], dtype=np.float64)

    flick_m = c_sub & mov_analog
    settle_m = c_sub & (~mov_analog)
    n_fl = int(np.sum(flick_m))
    n_st = int(np.sum(settle_m))
    min_n = int(round(0.5 * fa))
    if n_fl < min_n or n_st < min_n:
        return dict(
            status='INSUFFICIENT_PHASE_SUPPORT',
            flick_rms_uv=float('nan'),
            settle_rms_uv=float('nan'),
            log2_flick_to_settle=float('nan'),
            flick_clean_s=float(n_fl / fa),
            settle_clean_s=float(n_st / fa),
        )

    fl_rms = float(math.sqrt(float(np.mean(z_sub[flick_m] ** 2))))
    st_rms = float(math.sqrt(float(np.mean(z_sub[settle_m] ** 2))))
    return dict(
        status='VALID_PHASE',
        flick_rms_uv=fl_rms,
        settle_rms_uv=st_rms,
        log2_flick_to_settle=float(math.log2(fl_rms / st_rms)),
        flick_clean_s=float(n_fl / fa),
        settle_clean_s=float(n_st / fa),
    )


def _oracle_read_c3d_analog_float64(c3d_path: Path) -> dict[str, Any]:
    """Independent binary IEEE-754 Intel float32 C3D analog reader in exact float64 scaling."""
    blob = c3d_path.read_bytes()
    if blob[1] != 80:
        raise ValueError('ORACLE_BAD_C3D_HEADER')
    param_off = (blob[0] - 1) * 512
    if blob[param_off + 3] != 84:
        raise ValueError('ORACLE_C3D_NOT_INTEL')
    param_bytes = blob[param_off : param_off + blob[param_off + 2] * 512]

    groups: dict[int, str] = {}
    params: dict[str, Any] = {}
    raw_entries: list[tuple[int, str, Any]] = []
    pos = 4
    while pos + 2 < len(param_bytes):
        sz, gid = struct.unpack_from('<bb', param_bytes, pos)
        if not sz or not gid:
            break
        nm = param_bytes[pos + 2 : pos + 2 + abs(sz)].decode('latin1').strip()
        ptr = pos + 2 + abs(sz)
        jmp = struct.unpack_from('<h', param_bytes, ptr)[0]
        dat = ptr + 2
        if gid < 0:
            groups[-gid] = nm
        else:
            typ, ndim = struct.unpack_from('<bB', param_bytes, dat)
            dims = list(param_bytes[dat + 2 : dat + 2 + ndim])
            beg = dat + 2 + ndim
            cnt = int(np.prod(dims)) if dims else 1
            if typ == -1:
                w = dims[0] if dims else 1
                val = (
                    [param_bytes[i : i + w].decode('latin1').rstrip(' \x00') for i in range(beg, beg + cnt, w)]
                    if w
                    else []
                )
            elif typ in (1, 2, 4):
                dt_code = {1: 'i1', 2: '<i2', 4: '<f4'}[typ]
                val = np.frombuffer(param_bytes, dtype=dt_code, count=cnt, offset=beg).tolist()
            else:
                raise ValueError('ORACLE_C3D_UNSUPPORTED_PARAM')
            raw_entries.append((gid, nm, val))
        if jmp == 0:
            break
        pos = ptr + jmp

    for g_id, nm, val in raw_entries:
        params[f'{groups[g_id]}:{nm}'] = val

    n_pt, n_an_per_frame, first_fr, last_fr = struct.unpack_from('<4H', blob, 2)
    data_blk, ratio = struct.unpack_from('<HH', blob, 16)
    fm = float(struct.unpack_from('<f', blob, 20)[0])
    n_frames = last_fr - first_fr + 1
    n_ch = int(params['ANALOG:USED'][0])
    fa = float(params['ANALOG:RATE'][0])
    labels: list[str] = []
    units: list[str] = []
    for sfx in ('', '2', '3'):
        labels.extend(params.get(f'ANALOG:LABELS{sfx}', []))
        units.extend(params.get(f'ANALOG:UNITS{sfx}', []))

    row_floats = 4 * n_pt + n_an_per_frame
    arr_all = np.frombuffer(
        blob,
        dtype='<f4',
        count=n_frames * row_floats,
        offset=(data_blk - 1) * 512,
    ).reshape(n_frames, row_floats)
    analog_cube = arr_all[:, 4 * n_pt :].reshape(n_frames, ratio, n_ch)

    offsets = params['ANALOG:OFFSET']
    scales = params['ANALOG:SCALE']
    gen_scale = float(params['ANALOG:GEN_SCALE'][0])

    return dict(
        fm=fm,
        fa=fa,
        ratio=int(ratio),
        labels=[str(s).strip() for s in labels],
        units=[str(u).strip() for u in units],
        analog_cube=analog_cube,
        offsets=offsets,
        scales=scales,
        gen_scale=gen_scale,
    )


def _extract_c3d_channel_f64(c3d_info: dict[str, Any], ch_idx: int) -> np.ndarray:
    raw = c3d_info['analog_cube'][:, :, ch_idx].reshape(-1).astype(np.float64)
    off = float(c3d_info['offsets'][ch_idx])
    sc = float(c3d_info['scales'][ch_idx])
    gen = float(c3d_info['gen_scale'])
    return (raw - off) * sc * gen


def oracle_paired_inference_bruteforce(
    diffs: Iterable[float],
    family_size: int,
) -> dict[str, Any]:
    """Independent brute-force itertools.product((-1.0, 1.0), repeat=n) paired inference oracle."""
    d_all = np.asarray(list(diffs), dtype=np.float64)
    d = d_all[np.isfinite(d_all)]
    n = int(d.size)
    n_neg = int(np.sum(d < 0.0))
    n_pos = int(np.sum(d > 0.0))
    n_zer = int(np.sum(d == 0.0))

    if n < 3:
        return dict(
            status='INSUFFICIENT_PAIRS',
            n_pairs=n,
            family_size=int(family_size),
            mean_diff=float(np.mean(d)) if n else float('nan'),
            median_diff=float(np.median(d)) if n else float('nan'),
            sd_diff=float('nan'),
            se_diff=float('nan'),
            ci95_low=float('nan'),
            ci95_high=float('nan'),
            sim_ci95_low=float('nan'),
            sim_ci95_high=float('nan'),
            dz=float('nan'),
            p_perm=float('nan'),
            p_bonferroni=float('nan'),
            p_t=float('nan'),
            q25_diff=float('nan'),
            q75_diff=float('nan'),
            min_diff=float('nan'),
            max_diff=float('nan'),
            n_negative=n_neg,
            n_positive=n_pos,
            n_zero=n_zer,
            loo_min=float('nan'),
            loo_max=float('nan'),
            loo_sign_flip=False,
        )

    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = float(sd_d / math.sqrt(n))
    med_d = float(np.median(d))
    q25, q75 = [float(v) for v in np.quantile(d, [0.25, 0.75], method='linear')]
    min_d = float(np.min(d))
    max_d = float(np.max(d))

    if sd_d > 0.0:
        tt = stats.ttest_1samp(d, 0.0)
        ci95 = tt.confidence_interval(confidence_level=0.95)
        sim_ci = tt.confidence_interval(confidence_level=1.0 - 0.05 / float(family_size))
        ci_lo, ci_hi = float(ci95.low), float(ci95.high)
        sim_lo, sim_hi = float(sim_ci.low), float(sim_ci.high)
        dz = float(mean_d / sd_d)
        p_t = float(tt.pvalue)
    else:
        ci_lo = ci_hi = sim_lo = sim_hi = mean_d
        dz = float('nan')
        p_t = 1.0 if mean_d == 0.0 else 0.0

    if n > 18:
        raise ValueError('ORACLE_BRUTE_FORCE_N_TOO_LARGE')

    d_list = [float(v) for v in d]
    obs_abs = abs(mean_d)
    extreme = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        total += 1
        m_flip = sum(s * v for s, v in zip(signs, d_list)) / n
        if abs(m_flip) >= obs_abs - 1e-12:
            extreme += 1
    p_perm = float(extreme / total)
    p_bonf = float(min(1.0, p_perm * int(family_size)))

    loo_vals = [sum(d_list[j] for j in range(n) if j != omit) / (n - 1) for omit in range(n)]
    loo_min = float(min(loo_vals))
    loo_max = float(max(loo_vals))
    loo_flip = bool(any(lv * mean_d < 0.0 for lv in loo_vals)) if mean_d != 0.0 else False

    return dict(
        status='ESTIMATED',
        n_pairs=n,
        family_size=int(family_size),
        mean_diff=mean_d,
        median_diff=med_d,
        sd_diff=sd_d,
        se_diff=se_d,
        ci95_low=ci_lo,
        ci95_high=ci_hi,
        sim_ci95_low=sim_lo,
        sim_ci95_high=sim_hi,
        dz=dz,
        p_perm=p_perm,
        p_bonferroni=p_bonf,
        p_t=p_t,
        q25_diff=q25,
        q75_diff=q75,
        min_diff=min_d,
        max_diff=max_d,
        n_negative=n_neg,
        n_positive=n_pos,
        n_zero=n_zer,
        loo_min=loo_min,
        loo_max=loo_max,
        loo_sign_flip=loo_flip,
    )


def oracle_ols_speed_adjusted(
    d_emg: Iterable[float],
    d_speed: Iterable[float],
) -> dict[str, Any]:
    """Independent closed-form simple OLS intercept at Delta speed = 0."""
    y_raw = np.asarray(list(d_emg), dtype=np.float64)
    x_raw = np.asarray(list(d_speed), dtype=np.float64)
    fin = np.isfinite(y_raw) & np.isfinite(x_raw)
    y = y_raw[fin]
    x = x_raw[fin]
    n = int(y.size)
    ssx = float(np.sum((x - np.mean(x)) ** 2)) if n >= 1 else 0.0
    if n < 4 or ssx <= 1e-12:
        return dict(
            status='NOT_ESTIMABLE_SPEED_ADJ',
            n_pairs=n,
            intercept=float('nan'),
            se=float('nan'),
            ci95_low=float('nan'),
            ci95_high=float('nan'),
            p_t=float('nan'),
            slope=float('nan'),
            slope_p_t=float('nan'),
            r2=float('nan'),
        )

    xb = float(np.mean(x))
    yb = float(np.mean(y))
    beta = float(np.sum((x - xb) * (y - yb)) / ssx)
    alpha = float(yb - beta * xb)
    resid = y - (alpha + beta * x)
    sse = float(np.sum(resid * resid))
    sst = float(np.sum((y - yb) ** 2))
    s2 = max(0.0, sse / (n - 2))
    se_a = float(math.sqrt(s2 * (1.0 / n + (xb * xb) / ssx)))
    se_b = float(math.sqrt(s2 / ssx))
    tc = float(stats.t.ppf(0.975, n - 2))
    p_a = float(2.0 * stats.t.sf(abs(alpha / se_a), n - 2)) if se_a > 0.0 else (1.0 if abs(alpha) <= 1e-15 else 0.0)
    p_b = float(2.0 * stats.t.sf(abs(beta / se_b), n - 2)) if se_b > 0.0 else (1.0 if abs(beta) <= 1e-15 else 0.0)
    r2 = float(np.clip(1.0 - sse / sst, 0.0, 1.0)) if sst > 1e-24 else (1.0 if sse <= 1e-24 else 0.0)
    return dict(
        status='ESTIMATED',
        n_pairs=n,
        intercept=alpha,
        se=se_a,
        ci95_low=float(alpha - tc * se_a),
        ci95_high=float(alpha + tc * se_a),
        p_t=p_a,
        slope=beta,
        slope_p_t=p_b,
        r2=r2,
    )


def oracle_fe_cr1_projection(
    panel_df: pd.DataFrame,
    outcome_col: str,
    family_size: int = 6,
    min_subjects: int = 6,
) -> dict[str, Any]:
    """Independent QR orthogonal-projection Frisch-Waugh-Lovell + CR1 / t(G-1) estimator."""
    if panel_df.empty:
        return dict(
            status='NOT_ESTIMABLE',
            n_obs=0,
            n_subjects=0,
            df_cluster=0,
            family_size=family_size,
        )

    sub = panel_df.copy()
    for c in (outcome_col, 'log2_rms', 'mean_speed_mm_s'):
        sub[c] = pd.to_numeric(sub[c], errors='coerce')
    fin = (
        np.isfinite(sub[outcome_col].to_numpy(dtype=float))
        & np.isfinite(sub['log2_rms'].to_numpy(dtype=float))
        & np.isfinite(sub['mean_speed_mm_s'].to_numpy(dtype=float))
    )
    sub = sub.loc[fin].copy()
    if not sub.empty:
        cnt = sub.groupby('subject').size()
        sub = sub.loc[sub['subject'].isin(cnt[cnt >= 2].index)].copy()

    if sub.empty:
        return dict(status='NOT_ESTIMABLE', n_obs=0, n_subjects=0, df_cluster=0, family_size=family_size)

    sub['subject'] = sub['subject'].astype(str)
    sub = sub.sort_values(['subject', 'condition', 'capture_trial'], kind='mergesort').reset_index(drop=True)
    subjs = sorted(sub['subject'].unique().tolist())
    n_obs = int(len(sub))
    g_cl = int(len(subjs))
    conds_present = set(sub['condition'].astype(str).unique().tolist())

    if g_cl < min_subjects or 'B' not in conds_present or len(conds_present) < 2:
        return dict(
            status='NOT_ESTIMABLE',
            n_obs=n_obs,
            n_subjects=g_cl,
            df_cluster=max(0, g_cl - 1),
            family_size=family_size,
        )

    # Manual within-subject centering per cluster
    x_raw = sub['log2_rms'].to_numpy(dtype=np.float64)
    v_raw = sub['mean_speed_mm_s'].to_numpy(dtype=np.float64)
    y_vec = sub[outcome_col].to_numpy(dtype=np.float64)
    s_arr = sub['subject'].to_numpy()
    c_arr = sub['condition'].astype(str).to_numpy()

    x_w = np.empty(n_obs, dtype=np.float64)
    v_w = np.empty(n_obs, dtype=np.float64)
    y_w = np.empty(n_obs, dtype=np.float64)
    for g in subjs:
        m_g = s_arr == g
        x_w[m_g] = x_raw[m_g] - float(np.mean(x_raw[m_g]))
        v_w[m_g] = v_raw[m_g] - float(np.mean(v_raw[m_g]))
        y_w[m_g] = y_vec[m_g] - float(np.mean(y_vec[m_g]))

    cols: list[np.ndarray] = [np.ones(n_obs, dtype=np.float64)]
    col_names: list[str] = ['intercept']
    for g in subjs[1:]:
        cols.append((s_arr == g).astype(np.float64))
        col_names.append(f'subject_{g}')
    for c_tag in ('I', 'DA', 'HS'):
        if c_tag in conds_present:
            cols.append((c_arr == c_tag).astype(np.float64))
            col_names.append(f'condition_{c_tag}')
    cols.append(v_w)
    col_names.append('speed_W')
    cols.append(x_w)
    col_names.append('emg_W')

    M = np.column_stack(cols)
    k_p = M.shape[1]
    if n_obs <= k_p or int(np.linalg.matrix_rank(M)) != k_p:
        return dict(
            status='NOT_ESTIMABLE',
            n_obs=n_obs,
            n_subjects=g_cl,
            df_cluster=g_cl - 1,
            family_size=family_size,
        )

    norms = np.linalg.norm(M, axis=0)
    if np.any(norms <= 1e-15):
        return dict(
            status='NOT_ESTIMABLE',
            n_obs=n_obs,
            n_subjects=g_cl,
            df_cluster=g_cl - 1,
            family_size=family_size,
        )
    cond_num = float(np.linalg.cond(M / norms))

    def _qr_orth_resid_and_vif(target_idx: int) -> tuple[np.ndarray, np.ndarray, float]:
        target_v = M[:, target_idx]
        M_other = np.delete(M, target_idx, axis=1)
        Q_o, _ = np.linalg.qr(M_other, mode='reduced')
        r_x = target_v - Q_o @ (Q_o.T @ target_v)
        r_y = y_vec - Q_o @ (Q_o.T @ y_vec)
        tss = float(np.sum((target_v - np.mean(target_v)) ** 2))
        rss = float(r_x @ r_x)
        return r_x, r_y, (float(tss / rss) if rss > 1e-20 else float('inf'))

    idx_spd = col_names.index('speed_W')
    idx_emg = col_names.index('emg_W')
    rx_emg, ry_emg, vif_emg = _qr_orth_resid_and_vif(idx_emg)
    rx_spd, ry_spd, vif_spd = _qr_orth_resid_and_vif(idx_spd)

    if cond_num >= 1e8 or vif_emg >= 20.0 or vif_spd >= 20.0:
        return dict(
            status='NOT_ESTIMABLE',
            n_obs=n_obs,
            n_subjects=g_cl,
            df_cluster=g_cl - 1,
            family_size=family_size,
            vif_emg=vif_emg,
            vif_speed=vif_spd,
            condition_number=cond_num,
        )

    # Frisch-Waugh-Lovell slope estimates + QR full residual vector
    beta_emg_fwl = float((rx_emg @ ry_emg) / (rx_emg @ rx_emg))
    beta_spd_fwl = float((rx_spd @ ry_spd) / (rx_spd @ rx_spd))

    Q_full, R_full = np.linalg.qr(M, mode='reduced')
    beta_full = np.linalg.solve(R_full, Q_full.T @ y_vec)
    e_vec = y_vec - M @ beta_full

    # Explicit bread = R^{-1} R^{-T} = (M^T M)^{-1} and cluster score meat
    R_inv = np.linalg.inv(R_full)
    bread = R_inv @ R_inv.T
    meat = np.zeros((k_p, k_p), dtype=np.float64)
    for g in subjs:
        m_g = s_arr == g
        u_g = M[m_g].T @ e_vec[m_g]
        meat += np.outer(u_g, u_g)

    mult = (g_cl / (g_cl - 1.0)) * ((n_obs - 1.0) / (n_obs - k_p))
    cov_cr1 = mult * (bread @ meat @ bread)

    df_cl = g_cl - 1
    se_emg = float(math.sqrt(max(0.0, float(cov_cr1[idx_emg, idx_emg]))))
    se_spd = float(math.sqrt(max(0.0, float(cov_cr1[idx_spd, idx_spd]))))
    t_emg = float(beta_emg_fwl / se_emg) if se_emg > 0.0 else 0.0
    p_emg = float(2.0 * stats.t.sf(abs(t_emg), df_cl)) if se_emg > 0.0 else 1.0
    p_bonf = float(min(1.0, p_emg * family_size))
    t_spd = float(beta_spd_fwl / se_spd) if se_spd > 0.0 else 0.0
    p_spd = float(2.0 * stats.t.sf(abs(t_spd), df_cl)) if se_spd > 0.0 else 1.0

    tc = float(stats.t.ppf(0.975, df_cl))
    sc = float(stats.t.ppf(1.0 - 0.05 / (2.0 * family_size), df_cl))
    sst_w = float(y_w @ y_w)
    sse = float(e_vec @ e_vec)
    r2_w = float(np.clip(1.0 - sse / sst_w, 0.0, 1.0)) if sst_w > 1e-20 else float('nan')

    return dict(
        status='ESTIMATED',
        n_obs=n_obs,
        n_subjects=g_cl,
        df_cluster=df_cl,
        family_size=family_size,
        beta_emg=beta_emg_fwl,
        se_emg=se_emg,
        t_emg=t_emg,
        p_emg=p_emg,
        p_bonferroni=p_bonf,
        ci95_low=float(beta_emg_fwl - tc * se_emg),
        ci95_high=float(beta_emg_fwl + tc * se_emg),
        sim_ci95_low=float(beta_emg_fwl - sc * se_emg),
        sim_ci95_high=float(beta_emg_fwl + sc * se_emg),
        beta_speed=beta_spd_fwl,
        se_speed=se_spd,
        t_speed=t_spd,
        p_speed=p_spd,
        vif_emg=vif_emg,
        vif_speed=vif_spd,
        condition_number=cond_num,
        r_squared_within=r2_w,
    )


# ---------------------------------------------------------------------------
# 2. Table-Level 100%-of-Rows Independent Recomputations (rtol=1e-9, atol=1e-9)
# ---------------------------------------------------------------------------

def _oracle_subject_cond_means(
    df: pd.DataFrame,
    val_col: str,
    require_positive: bool = False,
) -> dict[tuple[str, str], tuple[str, float]]:
    """Return {(subject, condition): (system, equal_weight_mean)}."""
    if df.empty or val_col not in df.columns:
        return {}
    work = df.copy()
    vals = pd.to_numeric(work[val_col], errors='coerce').to_numpy(dtype=np.float64)
    ok = np.isfinite(vals)
    if require_positive:
        ok &= vals > 0.0
    work = work.loc[ok].copy()
    work['_v'] = vals[ok]
    out: dict[tuple[str, str], tuple[str, float]] = {}
    for (subj, cond), grp in work.groupby(['subject', 'condition'], sort=True):
        sys_name = str(grp['system'].iloc[0])
        out[(str(subj), str(cond))] = (sys_name, float(np.mean(grp['_v'].to_numpy(dtype=np.float64))))
    return out


def _oracle_paired_diffs_from_cells(
    cell_map: dict[tuple[str, str], tuple[str, float]],
    cond_b: str,
    cond_c: str,
    scope: str,
    transform: str,
) -> tuple[list[str], list[float]]:
    subjs = sorted({s for (s, _) in cell_map})
    kept_s: list[str] = []
    diffs: list[float] = []
    for s in subjs:
        if (s, cond_b) not in cell_map or (s, cond_c) not in cell_map:
            continue
        sys_b, vb = cell_map[(s, cond_b)]
        if scope != 'All' and sys_b != scope:
            continue
        _, vc = cell_map[(s, cond_c)]
        if transform == 'log2_ratio':
            if vb > 0.0 and vc > 0.0:
                kept_s.append(s)
                diffs.append(float(math.log2(vb / vc)))
        else:
            kept_s.append(s)
            diffs.append(float(vb - vc))
    return kept_s, diffs


def _compare_paired_row(
    rec: pd.Series,
    oracle: dict[str, Any],
    rtol: float,
    atol: float,
) -> tuple[list[dict[str, Any]], float]:
    errs: list[dict[str, Any]] = []
    max_diff = 0.0
    if str(rec['status']) != str(oracle['status']):
        errs.append(dict(field='status', expected=oracle['status'], actual=str(rec['status'])))
    if int(rec['n_pairs']) != int(oracle['n_pairs']):
        errs.append(dict(field='n_pairs', expected=oracle['n_pairs'], actual=int(rec['n_pairs'])))
    if int(rec['family_size']) != int(oracle['family_size']):
        errs.append(dict(field='family_size', expected=oracle['family_size'], actual=int(rec['family_size'])))
    if bool(rec['loo_sign_flip']) != bool(oracle['loo_sign_flip']):
        errs.append(dict(field='loo_sign_flip', expected=oracle['loo_sign_flip'], actual=bool(rec['loo_sign_flip'])))

    for int_f in ('n_negative', 'n_positive', 'n_zero'):
        if int(rec[int_f]) != int(oracle[int_f]):
            errs.append(dict(field=int_f, expected=oracle[int_f], actual=int(rec[int_f])))

    for num_f in (
        'mean_diff',
        'median_diff',
        'sd_diff',
        'se_diff',
        'ci95_low',
        'ci95_high',
        'sim_ci95_low',
        'sim_ci95_high',
        'dz',
        'p_perm',
        'p_bonferroni',
        'p_t',
        'q25_diff',
        'q75_diff',
        'min_diff',
        'max_diff',
        'loo_min',
        'loo_max',
    ):
        ok_f, diff = _close_or_both_null(rec.get(num_f), oracle[num_f], rtol=rtol, atol=atol)
        if diff is not None and diff > max_diff:
            max_diff = diff
        if not ok_f:
            errs.append(dict(field=num_f, expected=oracle[num_f], actual=rec.get(num_f), abs_diff=diff))
    return errs, max_diff


def _verify_contrast_table_all_rows(
    check_name: str,
    table_df: pd.DataFrame,
    cells_by_entity: dict[str, dict[tuple[str, str], tuple[str, float]]],
    entities: tuple[str, ...],
    family_size: int,
    transform: str,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> dict[str, Any]:
    expected_rows = len(entities) * len(ORACLE_CONTRASTS) * len(ORACLE_SCOPES)
    mismatches: list[dict[str, Any]] = []
    rows_checked = 0
    max_abs_diff = 0.0

    if len(table_df) != expected_rows:
        mismatches.append(dict(issue='ROW_COUNT_MISMATCH', expected=expected_rows, actual=len(table_df)))

    for ent in entities:
        cmap = cells_by_entity.get(ent, {})
        for cond_b, cond_c in ORACLE_CONTRASTS:
            c_tag = f'{cond_b}-{cond_c}'
            for scope in ORACLE_SCOPES:
                sel = table_df[
                    (table_df['entity'] == ent)
                    & (table_df['contrast'] == c_tag)
                    & (table_df['system_scope'] == scope)
                ]
                if len(sel) != 1:
                    mismatches.append(
                        dict(entity=ent, contrast=c_tag, scope=scope, issue='ROW_NOT_UNIQUE', found=len(sel))
                    )
                    continue
                rows_checked += 1
                _, diffs = _oracle_paired_diffs_from_cells(cmap, cond_b, cond_c, scope, transform)
                oracle = oracle_paired_inference_bruteforce(diffs, family_size=family_size)
                row_errs, row_max = _compare_paired_row(sel.iloc[0], oracle, rtol=rtol, atol=atol)
                if row_max > max_abs_diff:
                    max_abs_diff = row_max
                for e in row_errs:
                    mismatches.append(dict(entity=ent, contrast=c_tag, scope=scope, **e))

    return dict(
        check=check_name,
        rows_checked=rows_checked,
        expected_rows=expected_rows,
        rtol=rtol,
        atol=atol,
        max_abs_diff=max_abs_diff,
        mismatch_count=len(mismatches),
        mismatches=mismatches[:20],
        passed=(len(mismatches) == 0 and rows_checked == expected_rows),
    )


def _oracle_wrist_balance_cells(
    prim_valid: pd.DataFrame,
    metric: str,
) -> dict[tuple[str, str], tuple[str, float]]:
    req = (
        ('Extensor Carpi Radialis', 'Extensor Carpi Ulnaris', 'Flexor Carpi Radialis')
        if metric == 'ext_flex_balance'
        else ('Extensor Carpi Radialis', 'Extensor Carpi Ulnaris')
    )
    sub = prim_valid[prim_valid['muscle'].isin(req)].copy()
    if sub.empty:
        return {}
    piv = sub.pivot_table(
        index=['subject', 'system', 'condition', 'capture_trial'],
        columns='muscle',
        values='rms_uv',
        aggfunc='first',
    )
    if any(m not in piv.columns for m in req):
        return {}
    piv = piv[list(req)].dropna(how='any')
    if piv.empty:
        return {}
    pos = np.ones(len(piv), dtype=bool)
    for m in req:
        v = piv[m].to_numpy(dtype=np.float64)
        pos &= np.isfinite(v) & (v > 0.0)
    piv = piv.loc[pos].reset_index()
    out: dict[tuple[str, str], tuple[str, float]] = {}
    for (subj, sys_name, cond), grp in piv.groupby(['subject', 'system', 'condition'], sort=True):
        m_ecr = float(np.mean(grp['Extensor Carpi Radialis'].to_numpy(dtype=np.float64)))
        m_ecu = float(np.mean(grp['Extensor Carpi Ulnaris'].to_numpy(dtype=np.float64)))
        if metric == 'ext_flex_balance':
            m_fcr = float(np.mean(grp['Flexor Carpi Radialis'].to_numpy(dtype=np.float64)))
            val = 0.5 * (math.log2(m_ecr) + math.log2(m_ecu)) - math.log2(m_fcr)
        else:
            val = math.log2(m_ecr) - math.log2(m_ecu)
        out[(str(subj), str(cond))] = (str(sys_name), float(val))
    return out


def _verify_speed_efficiency_and_adjusted_all_rows(
    speed_eff_df: pd.DataFrame,
    prim_valid: pd.DataFrame,
    kin_valid: pd.DataFrame,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> dict[str, Any]:
    expected_rows = len(ORACLE_PRIMARY_MUSCLES) * len(ORACLE_CONTRASTS) * len(ORACLE_SCOPES)
    mismatches: list[dict[str, Any]] = []
    rows_checked = 0
    max_abs_diff = 0.0

    if len(speed_eff_df) != expected_rows:
        mismatches.append(dict(issue='ROW_COUNT_MISMATCH', expected=expected_rows, actual=len(speed_eff_df)))

    joint = pd.merge(
        prim_valid,
        kin_valid[['subject', 'task', 'condition', 'capture_trial', 'mean_speed_mm_s', 'peak_speed_p95_mm_s']],
        on=['subject', 'task', 'condition', 'capture_trial'],
        how='inner',
    )

    for muscle in ORACLE_PRIMARY_MUSCLES:
        msub = joint[joint['muscle'] == muscle].copy() if not joint.empty else pd.DataFrame()
        if not msub.empty:
            rv = pd.to_numeric(msub['rms_uv'], errors='coerce').to_numpy(dtype=np.float64)
            sv = pd.to_numeric(msub['mean_speed_mm_s'], errors='coerce').to_numpy(dtype=np.float64)
            ok = np.isfinite(rv) & (rv > 0.0) & np.isfinite(sv) & (sv > 0.0)
            msub = msub.loc[ok].copy()
            msub['rms_uv'] = rv[ok]
            msub['mean_speed_mm_s'] = sv[ok]
            msub['peak_speed_p95_mm_s'] = pd.to_numeric(msub['peak_speed_p95_mm_s'], errors='coerce')

        eff_cells: dict[tuple[str, str], tuple[str, float]] = {}
        rms_cells: dict[tuple[str, str], tuple[str, float]] = {}
        mspd_cells: dict[tuple[str, str], tuple[str, float]] = {}
        pspd_cells: dict[tuple[str, str], tuple[str, float]] = {}

        if not msub.empty:
            for (subj, sys_v, cond), grp in msub.groupby(['subject', 'system', 'condition'], sort=True):
                mr = float(np.mean(grp['rms_uv'].to_numpy(dtype=np.float64)))
                ms = float(np.mean(grp['mean_speed_mm_s'].to_numpy(dtype=np.float64)))
                p95a = grp['peak_speed_p95_mm_s'].to_numpy(dtype=np.float64)
                p95f = p95a[np.isfinite(p95a)]
                mp = float(np.mean(p95f)) if len(p95f) else float('nan')
                key = (str(subj), str(cond))
                eff_cells[key] = (str(sys_v), mr / ms)
                rms_cells[key] = (str(sys_v), mr)
                mspd_cells[key] = (str(sys_v), ms)
                if math.isfinite(mp):
                    pspd_cells[key] = (str(sys_v), mp)

        for cond_b, cond_c in ORACLE_CONTRASTS:
            c_tag = f'{cond_b}-{cond_c}'
            for scope in ORACLE_SCOPES:
                sel = speed_eff_df[
                    (speed_eff_df['muscle'] == muscle)
                    & (speed_eff_df['contrast'] == c_tag)
                    & (speed_eff_df['system_scope'] == scope)
                ]
                if len(sel) != 1:
                    mismatches.append(dict(muscle=muscle, contrast=c_tag, scope=scope, issue='ROW_NOT_UNIQUE'))
                    continue
                rec = sel.iloc[0]
                rows_checked += 1

                _, d_eff = _oracle_paired_diffs_from_cells(eff_cells, cond_b, cond_c, scope, 'log2_ratio')
                s_rms, d_rms = _oracle_paired_diffs_from_cells(rms_cells, cond_b, cond_c, scope, 'log2_ratio')
                s_ms, d_ms = _oracle_paired_diffs_from_cells(mspd_cells, cond_b, cond_c, scope, 'diff')
                s_ps, d_ps = _oracle_paired_diffs_from_cells(pspd_cells, cond_b, cond_c, scope, 'diff')

                eff_inf = oracle_paired_inference_bruteforce(d_eff, family_size=18)
                rmap = dict(zip(s_rms, d_rms))
                mmap = dict(zip(s_ms, d_ms))
                pmap = dict(zip(s_ps, d_ps))

                cm = sorted(set(rmap) & set(mmap))
                adj_m = oracle_ols_speed_adjusted([rmap[s] for s in cm], [mmap[s] for s in cm])
                cp = sorted(set(rmap) & set(pmap))
                adj_p = oracle_ols_speed_adjusted([rmap[s] for s in cp], [pmap[s] for s in cp])

                if int(rec['n_joint_pairs']) != int(eff_inf['n_pairs']):
                    mismatches.append(dict(muscle=muscle, contrast=c_tag, scope=scope, field='n_joint_pairs'))
                if str(rec['eff_status']) != str(eff_inf['status']):
                    mismatches.append(dict(muscle=muscle, contrast=c_tag, scope=scope, field='eff_status'))
                if str(rec['adj_mean_speed_status']) != str(adj_m['status']):
                    mismatches.append(dict(muscle=muscle, contrast=c_tag, scope=scope, field='adj_mean_speed_status'))
                if str(rec['adj_p95_speed_status']) != str(adj_p['status']):
                    mismatches.append(dict(muscle=muscle, contrast=c_tag, scope=scope, field='adj_p95_speed_status'))

                checks_num = (
                    ('raw_dlog2_rms_mean', float(np.mean(d_rms)) if d_rms else float('nan')),
                    ('raw_dmean_speed_mean', float(np.mean(d_ms)) if d_ms else float('nan')),
                    ('raw_dp95_speed_mean', float(np.mean(d_ps)) if d_ps else float('nan')),
                    ('eff_mean_diff', eff_inf['mean_diff']),
                    ('eff_sd_diff', eff_inf['sd_diff']),
                    ('eff_ci95_low', eff_inf['ci95_low']),
                    ('eff_ci95_high', eff_inf['ci95_high']),
                    ('eff_sim_ci95_low', eff_inf['sim_ci95_low']),
                    ('eff_sim_ci95_high', eff_inf['sim_ci95_high']),
                    ('eff_dz', eff_inf['dz']),
                    ('eff_p_perm', eff_inf['p_perm']),
                    ('eff_p_bonferroni', eff_inf['p_bonferroni']),
                    ('eff_loo_min', eff_inf['loo_min']),
                    ('eff_loo_max', eff_inf['loo_max']),
                    ('adj_mean_speed_intercept', adj_m['intercept']),
                    ('adj_mean_speed_se', adj_m['se']),
                    ('adj_mean_speed_ci95_low', adj_m['ci95_low']),
                    ('adj_mean_speed_ci95_high', adj_m['ci95_high']),
                    ('adj_mean_speed_p_t', adj_m['p_t']),
                    ('adj_mean_speed_slope', adj_m['slope']),
                    ('adj_mean_speed_r2', adj_m['r2']),
                    ('adj_p95_speed_intercept', adj_p['intercept']),
                    ('adj_p95_speed_se', adj_p['se']),
                    ('adj_p95_speed_ci95_low', adj_p['ci95_low']),
                    ('adj_p95_speed_ci95_high', adj_p['ci95_high']),
                    ('adj_p95_speed_p_t', adj_p['p_t']),
                    ('adj_p95_speed_slope', adj_p['slope']),
                    ('adj_p95_speed_r2', adj_p['r2']),
                )
                for fname, exp_v in checks_num:
                    ok_f, diff = _close_or_both_null(rec.get(fname), exp_v, rtol=rtol, atol=atol)
                    if diff is not None and diff > max_abs_diff:
                        max_abs_diff = diff
                    if not ok_f:
                        mismatches.append(
                            dict(
                                muscle=muscle,
                                contrast=c_tag,
                                scope=scope,
                                field=fname,
                                expected=exp_v,
                                actual=rec.get(fname),
                                abs_diff=diff,
                            )
                        )

    return dict(
        check='recompute_speed_efficiency_and_adjusted_contrasts',
        rows_checked=rows_checked,
        expected_rows=expected_rows,
        rtol=rtol,
        atol=atol,
        max_abs_diff=max_abs_diff,
        mismatch_count=len(mismatches),
        mismatches=mismatches[:20],
        passed=(len(mismatches) == 0 and rows_checked == expected_rows),
    )


def _verify_f4a_f4b_fe_cr1_models(
    fe_df: pd.DataFrame,
    prim_valid: pd.DataFrame,
    trial_df: pd.DataFrame,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> dict[str, Any]:
    expected_rows = 2 * len(ORACLE_SCOPES) * len(ORACLE_PRIMARY_MUSCLES)
    mismatches: list[dict[str, Any]] = []
    rows_checked = 0
    max_abs_diff = 0.0

    t_work = trial_df[['subject', 'task', 'condition', 'capture_trial', 'Score', 'accuracy', 'mean_speed_mm_s', 'kinematics_status']].copy()
    bad_k = ~t_work['kinematics_status'].isin(('VALID', 'VALID_KINEMATICS'))
    t_work.loc[bad_k, 'mean_speed_mm_s'] = np.nan

    for fam_code, out_col in (('F4a_fe_score', 'Score'), ('F4b_fe_accuracy', 'accuracy')):
        for scope in ORACLE_SCOPES:
            for muscle in ORACLE_PRIMARY_MUSCLES:
                sel = fe_df[
                    (fe_df['family'] == fam_code)
                    & (fe_df['system_scope'] == scope)
                    & (fe_df['entity'] == muscle)
                ]
                if len(sel) != 1:
                    mismatches.append(dict(family=fam_code, scope=scope, muscle=muscle, issue='ROW_NOT_UNIQUE'))
                    continue
                rec = sel.iloc[0]
                rows_checked += 1

                csub = prim_valid[prim_valid['muscle'] == muscle].copy()
                if scope != 'All':
                    csub = csub[csub['system'] == scope].copy()
                if not csub.empty:
                    rv = pd.to_numeric(csub['rms_uv'], errors='coerce').to_numpy(dtype=np.float64)
                    csub['log2_rms'] = np.where(np.isfinite(rv) & (rv > 0.0), np.log2(rv), np.nan)
                    panel = pd.merge(
                        csub[['subject', 'system', 'task', 'condition', 'capture_trial', 'log2_rms']],
                        t_work,
                        on=['subject', 'task', 'condition', 'capture_trial'],
                        how='inner',
                    )
                else:
                    panel = pd.DataFrame()

                oracle = oracle_fe_cr1_projection(panel, outcome_col=out_col, family_size=6, min_subjects=6)
                if str(rec['status']) != str(oracle['status']):
                    mismatches.append(
                        dict(family=fam_code, scope=scope, muscle=muscle, field='status', expected=oracle['status'], actual=str(rec['status']))
                    )
                    continue
                if int(rec['family_size']) != 6:
                    mismatches.append(dict(family=fam_code, scope=scope, muscle=muscle, field='family_size'))

                if oracle['status'] == 'ESTIMATED':
                    for int_f in ('n_obs', 'n_subjects', 'df_cluster'):
                        if int(rec[int_f]) != int(oracle[int_f]):
                            mismatches.append(dict(family=fam_code, scope=scope, muscle=muscle, field=int_f))
                    for num_f in (
                        'beta_emg',
                        'se_emg',
                        't_emg',
                        'p_emg',
                        'p_bonferroni',
                        'ci95_low',
                        'ci95_high',
                        'sim_ci95_low',
                        'sim_ci95_high',
                        'beta_speed',
                        'se_speed',
                        't_speed',
                        'p_speed',
                        'vif_emg',
                        'vif_speed',
                        'condition_number',
                        'r_squared_within',
                    ):
                        ok_f, diff = _close_or_both_null(rec.get(num_f), oracle[num_f], rtol=rtol, atol=atol)
                        if diff is not None and diff > max_abs_diff:
                            max_abs_diff = diff
                        if not ok_f:
                            mismatches.append(
                                dict(
                                    family=fam_code,
                                    scope=scope,
                                    muscle=muscle,
                                    field=num_f,
                                    expected=oracle[num_f],
                                    actual=rec.get(num_f),
                                    abs_diff=diff,
                                )
                            )

    return dict(
        check='recompute_f4a_f4b_fe_cr1_models',
        rows_checked=rows_checked,
        expected_rows=expected_rows,
        rtol=rtol,
        atol=atol,
        max_abs_diff=max_abs_diff,
        mismatch_count=len(mismatches),
        mismatches=mismatches[:20],
        passed=(len(mismatches) == 0 and rows_checked == expected_rows),
    )


# ---------------------------------------------------------------------------
# 3. Representative Raw-to-Trial Spot Recomputation (Every Subject & System)
# ---------------------------------------------------------------------------

def _verify_raw_to_trial_spot_checks(
    root: Path,
    trial_df: pd.DataFrame,
    channel_df: pd.DataFrame,
    phase_df: pd.DataFrame,
    cortex_order_df: pd.DataFrame,
    rtol_sos: float = 1e-9,
    atol_sos: float = 1e-9,
    rtol_ba: float = 1e-6,
    atol_ba: float = 1e-6,
) -> dict[str, Any]:
    """Recompute representative raw trials across EVERY subject & system in both SOS (1e-9) and BA (1e-6)."""
    if trial_df.empty:
        return dict(check='raw_to_trial_recomputation', passed=False, reason='EMPTY_TRIAL_TABLE')

    sorted_trials = trial_df.sort_values(
        ['system', 'subject', 'condition', 'capture_trial'], kind='mergesort'
    )
    # Pick 1 representative valid trial per subject across ALL subjects
    rep_trials: list[pd.Series] = []
    seen_subjects: set[str] = set()
    for _, row in sorted_trials.iterrows():
        subj = str(row['subject'])
        if subj in seen_subjects:
            continue
        seen_subjects.add(subj)
        rep_trials.append(row)

    issues: list[dict[str, Any]] = []
    max_sos_diff = 0.0
    max_ba_diff = 0.0
    trials_verified = 0
    channels_verified = 0
    phases_verified = 0
    cortex_dates_verified = 0

    for idx_rep, trow in enumerate(rep_trials, start=1):
        subj = str(trow['subject'])
        sys_name = str(trow['system'])
        cond = str(trow['condition'])
        cap_tr = int(trow['capture_trial'])
        start_1b = int(trow['start_1based'])
        mp = source(root, str(trow['motion_path']))
        ep = source(root, str(trow['emg_path']))

        snap_m_before = snapshot(mp)
        snap_e_before = snapshot(ep)
        if snap_m_before['sha256'] != str(trow['motion_sha256']):
            issues.append(dict(rep_index=idx_rep, system=sys_name, issue='MOTION_SHA_MISMATCH'))
            continue
        if snap_e_before['sha256'] != str(trow['emg_sha256']):
            issues.append(dict(rep_index=idx_rep, system=sys_name, issue='EMG_SHA_MISMATCH'))
            continue

        # 1) Raw Mouse Kinematics: SOS (1e-9) & BA (1e-6)
        kin_sos = oracle_mouse_kinematics(mp, system=sys_name, start_1based=start_1b, seconds=20, filter_mode='sos')
        kin_ba = oracle_mouse_kinematics(mp, system=sys_name, start_1based=start_1b, seconds=20, filter_mode='ba')

        if str(trow['kinematics_status']) == kin_sos['status'] == 'VALID_KINEMATICS':
            for kfield in (
                'mean_speed_mm_s',
                'total_path_mm',
                'median_speed_mm_s',
                'peak_speed_p90_mm_s',
                'peak_speed_p95_mm_s',
                'low_speed_fraction_50',
                'low_speed_fraction_25',
                'low_speed_fraction_100',
                'low_speed_fraction_150',
                'moving_speed_median_50',
            ):
                ok_s, d_s = _close_or_both_null(trow.get(kfield), kin_sos[kfield], rtol=rtol_sos, atol=atol_sos)
                if d_s is not None and d_s > max_sos_diff:
                    max_sos_diff = d_s
                if not ok_s:
                    issues.append(dict(rep_index=idx_rep, system=sys_name, domain='kinematics_sos', field=kfield, abs_diff=d_s))

            for kfield_ba in ('mean_speed_mm_s', 'total_path_mm', 'peak_speed_p95_mm_s'):
                ok_b, d_b = _close_or_both_null(trow.get(kfield_ba), kin_ba[kfield_ba], rtol=rtol_ba, atol=atol_ba)
                if d_b is not None and d_b > max_ba_diff:
                    max_ba_diff = d_b
                if not ok_b:
                    issues.append(dict(rep_index=idx_rep, system=sys_name, domain='kinematics_ba', field=kfield_ba, abs_diff=d_b))
        elif str(trow['kinematics_status']) != kin_sos['status']:
            issues.append(dict(rep_index=idx_rep, system=sys_name, domain='kinematics_status'))

        # 2) Raw EMG (all primary valid channels on this representative trial -> covers 2000, 2148.15, 2222.22 Hz!)
        ch_trial = channel_df[
            (channel_df['subject'] == subj)
            & (channel_df['condition'] == cond)
            & (channel_df['capture_trial'] == cap_tr)
            & (channel_df['muscle'].isin(ORACLE_PRIMARY_MUSCLES))
        ]

        if sys_name == 'Vicon':
            c3d_f64 = _oracle_read_c3d_analog_float64(ep)
            c3d_ez = ezc3d.c3d(str(ep))
            ez_labels = [str(s).strip() for s in c3d_ez['parameters']['ANALOG']['LABELS']['value']]
            for sfx in ('2', '3'):
                k = f'LABELS{sfx}'
                if k in c3d_ez['parameters']['ANALOG'] and 'value' in c3d_ez['parameters']['ANALOG'][k]:
                    ez_labels.extend(str(s).strip() for s in c3d_ez['parameters']['ANALOG'][k]['value'])

            for muscle in ORACLE_PRIMARY_MUSCLES:
                p_rows = ch_trial[(ch_trial['muscle'] == muscle) & (ch_trial['variant'] == 'primary_notched')]
                u_rows = ch_trial[(ch_trial['muscle'] == muscle) & (ch_trial['variant'] == 'sens_unnotched')]
                if p_rows.empty or str(p_rows.iloc[0]['status']) != 'VALID':
                    continue
                prow = p_rows.iloc[0]
                raw_ch = str(prow['raw_channel'])
                lo, hi = int(prow['raw_start']), int(prow['raw_stop'])
                ch_i = c3d_f64['labels'].index(raw_ch)
                unit_v = c3d_f64['units'][ch_i]
                fa_v = float(c3d_f64['fa'])
                x_f64 = _extract_c3d_channel_f64(c3d_f64, ch_i)[lo:hi]

                # SOS check at 1e-9
                o_sos = oracle_emg_channel(x_f64, fs=fa_v, system='Vicon', unit=unit_v, apply_notch=True, filter_mode='sos')
                for ef in ('rms_uv', 'p95_env_uv', 'p90_env_uv', 'p50_env_uv', 'burst_tonic_ratio', 'mav_uv', 'iemg_uv_s', 'bandpass_power_fraction', 'notch_rms_uv'):
                    ok_e, d_e = _close_or_both_null(prow.get(ef), o_sos[ef], rtol=rtol_sos, atol=atol_sos)
                    if d_e is not None and d_e > max_sos_diff:
                        max_sos_diff = d_e
                    if not ok_e:
                        issues.append(dict(rep_index=idx_rep, system='Vicon', muscle=muscle, domain='emg_sos', field=ef, abs_diff=d_e))

                if not u_rows.empty and str(u_rows.iloc[0]['status']) == 'VALID':
                    urow = u_rows.iloc[0]
                    o_un = oracle_emg_channel(x_f64, fs=fa_v, system='Vicon', unit=unit_v, apply_notch=False, filter_mode='sos')
                    for ef in ('rms_uv', 'p95_env_uv'):
                        ok_u, d_u = _close_or_both_null(urow.get(ef), o_un[ef], rtol=rtol_sos, atol=atol_sos)
                        if d_u is not None and d_u > max_sos_diff:
                            max_sos_diff = d_u
                        if not ok_u:
                            issues.append(dict(rep_index=idx_rep, system='Vicon', muscle=muscle, domain='emg_unnotched_sos', field=ef, abs_diff=d_u))

                # Alternative ezc3d + BA check at 1e-6
                ez_i = ez_labels.index(raw_ch)
                x_ez = np.asarray(c3d_ez['data']['analogs'][0, ez_i][lo:hi], dtype=np.float64)
                o_ba = oracle_emg_channel(x_ez, fs=fa_v, system='Vicon', unit=unit_v, apply_notch=True, filter_mode='ba')
                for ef_ba in ('rms_uv', 'p95_env_uv'):
                    ok_ba, d_ba = _close_or_both_null(prow.get(ef_ba), o_ba[ef_ba], rtol=rtol_ba, atol=atol_ba)
                    if d_ba is not None and d_ba > max_ba_diff:
                        max_ba_diff = d_ba
                    if not ok_ba:
                        issues.append(dict(rep_index=idx_rep, system='Vicon', muscle=muscle, domain='emg_ba', field=ef_ba, abs_diff=d_ba))

                channels_verified += 1

                # Vicon single-C3D phase-split check at 1e-9
                if kin_sos['status'] == 'VALID_KINEMATICS' and not phase_df.empty:
                    ph_sel = phase_df[
                        (phase_df['subject'] == subj)
                        & (phase_df['condition'] == cond)
                        & (phase_df['capture_trial'] == cap_tr)
                        & (phase_df['muscle'] == muscle)
                    ]
                    if len(ph_sel) == 1 and str(ph_sel.iloc[0]['status']) == 'VALID_PHASE':
                        ph_row = ph_sel.iloc[0]
                        ph_o = oracle_vicon_phase_split(
                            z_uv=o_sos['z_uv'],
                            clean_mask=o_sos['clean_mask'],
                            fa=fa_v,
                            fm=float(c3d_f64['fm']),
                            ratio=int(c3d_f64['ratio']),
                            moving_mask_50=kin_sos['moving_mask_50'],
                        )
                        for pf in ('flick_rms_uv', 'settle_rms_uv', 'log2_flick_to_settle', 'flick_clean_s', 'settle_clean_s'):
                            ok_p, d_p = _close_or_both_null(ph_row.get(pf), ph_o[pf], rtol=rtol_sos, atol=atol_sos)
                            if d_p is not None and d_p > max_sos_diff:
                                max_sos_diff = d_p
                            if not ok_p:
                                issues.append(dict(rep_index=idx_rep, system='Vicon', muscle=muscle, domain='phase_sos', field=pf, abs_diff=d_p))
                        phases_verified += 1

            del c3d_ez
            gc.collect()

        elif sys_name == 'Cortex':
            # Independently verify trigger1 in motion C3D
            m_c3d = _oracle_read_c3d_analog_float64(mp)
            trig_hits = [i for i, l in enumerate(m_c3d['labels']) if l.lower() == 'trigger1']
            if len(trig_hits) != 1:
                issues.append(dict(rep_index=idx_rep, system='Cortex', issue='TRIGGER1_NOT_UNIQUE'))
                continue
            trig_sig = _extract_c3d_channel_f64(m_c3d, trig_hits[0])
            trig_thr = 3.0 * float(np.std(trig_sig[:51]))
            onsets = detect_onset(trig_sig, trig_thr, n_above=10, n_below=0, show=False)
            if len(onsets) != 1:
                issues.append(dict(rep_index=idx_rep, system='Cortex', issue='TRIGGER1_ONSET_AMBIGUOUS'))
                continue
            ti = int(onsets[0, 0])
            emg_start_oracle = (start_1b - 1) / float(m_c3d['fm']) - ti / float(m_c3d['fa'])

            # Independently read sibling .hpf + .csv and check 7-digit slash RecordingDate
            hpf_p = ep.with_suffix('.hpf')
            snap_h_before = snapshot(hpf_p)
            hpf_info, hpf_arrays = decode_hpf(hpf_p.read_bytes())
            csv_frame = pd.read_csv(ep)
            csv_cols = list(csv_frame.columns)
            ch_meta_by_name = {r['Name']: r for r in hpf_info['channels']}

            rec_date_raw = str(hpf_info.get('header', {}).get('RecordingDate', '') or '')
            parsed_dt, _ = oracle_parse_hpf_recording_date(rec_date_raw)
            if not cortex_order_df.empty:
                ord_hit = cortex_order_df[
                    (cortex_order_df['subject'] == subj)
                    & (cortex_order_df['condition'] == cond)
                    & (cortex_order_df['capture_trial'] == cap_tr)
                ]
                if len(ord_hit) == 1 and parsed_dt is not None:
                    exp_iso = parsed_dt.isoformat(sep=' ')
                    if str(ord_hit.iloc[0]['recording_datetime_iso']) != exp_iso:
                        issues.append(dict(rep_index=idx_rep, system='Cortex', issue='HPF_RECORDING_DATE_ISO_MISMATCH'))
                    cortex_dates_verified += 1

            for muscle in ORACLE_PRIMARY_MUSCLES:
                p_rows = ch_trial[(ch_trial['muscle'] == muscle) & (ch_trial['variant'] == 'primary_notched')]
                u_rows = ch_trial[(ch_trial['muscle'] == muscle) & (ch_trial['variant'] == 'sens_unnotched')]
                if p_rows.empty or str(p_rows.iloc[0]['status']) != 'VALID':
                    continue
                prow = p_rows.iloc[0]
                raw_ch = str(prow['raw_channel'])
                c_idx = csv_cols.index(raw_ch)
                ts_csv = pd.to_numeric(csv_frame.iloc[:, c_idx - 1], errors='coerce').to_numpy(dtype=np.float64)
                x_csv = pd.to_numeric(csv_frame[raw_ch], errors='coerce').to_numpy(dtype=np.float64)
                arr_hpf = np.asarray(hpf_arrays[raw_ch], dtype=np.float64)
                n_nat = len(arr_hpf)
                fs_c = float(ch_meta_by_name[raw_ch]['PerChannelSampleRate'])
                unit_c = str(ch_meta_by_name[raw_ch]['Unit']).strip()

                if not np.allclose(arr_hpf, x_csv[:n_nat], rtol=6e-7, atol=1e-12, equal_nan=True):
                    issues.append(dict(rep_index=idx_rep, system='Cortex', muscle=muscle, issue='HPF_CSV_SIGNAL_MISMATCH'))
                    continue
                oracle_verify_float32_clock(ts_csv[:n_nat], fs=fs_c, tol_s=1e-4)

                lo_o = int(math.ceil(emg_start_oracle * fs_c - 1e-8))
                hi_o = int(math.ceil((emg_start_oracle + 20.0) * fs_c - 1e-8))
                if lo_o != int(prow['raw_start']) or hi_o != int(prow['raw_stop']):
                    issues.append(dict(rep_index=idx_rep, system='Cortex', muscle=muscle, issue='SLICE_BOUNDS_MISMATCH'))
                    continue

                x_seg = arr_hpf[lo_o:hi_o]
                blank_m = ~np.isfinite(ts_csv[lo_o:hi_o])

                # SOS check at 1e-9
                o_sos = oracle_emg_channel(x_seg, fs=fs_c, system='Cortex', unit=unit_c, blank_ts_mask=blank_m, apply_notch=True, filter_mode='sos')
                for ef in ('rms_uv', 'p95_env_uv', 'p90_env_uv', 'p50_env_uv', 'burst_tonic_ratio', 'mav_uv', 'iemg_uv_s', 'bandpass_power_fraction', 'notch_rms_uv'):
                    ok_e, d_e = _close_or_both_null(prow.get(ef), o_sos[ef], rtol=rtol_sos, atol=atol_sos)
                    if d_e is not None and d_e > max_sos_diff:
                        max_sos_diff = d_e
                    if not ok_e:
                        issues.append(dict(rep_index=idx_rep, system='Cortex', muscle=muscle, domain='emg_sos', field=ef, abs_diff=d_e))

                if not u_rows.empty and str(u_rows.iloc[0]['status']) == 'VALID':
                    urow = u_rows.iloc[0]
                    o_un = oracle_emg_channel(x_seg, fs=fs_c, system='Cortex', unit=unit_c, blank_ts_mask=blank_m, apply_notch=False, filter_mode='sos')
                    for ef in ('rms_uv', 'p95_env_uv'):
                        ok_u, d_u = _close_or_both_null(urow.get(ef), o_un[ef], rtol=rtol_sos, atol=atol_sos)
                        if d_u is not None and d_u > max_sos_diff:
                            max_sos_diff = d_u
                        if not ok_u:
                            issues.append(dict(rep_index=idx_rep, system='Cortex', muscle=muscle, domain='emg_unnotched_sos', field=ef, abs_diff=d_u))

                # BA check at 1e-6
                o_ba = oracle_emg_channel(x_seg, fs=fs_c, system='Cortex', unit=unit_c, blank_ts_mask=blank_m, apply_notch=True, filter_mode='ba')
                for ef_ba in ('rms_uv', 'p95_env_uv'):
                    ok_ba, d_ba = _close_or_both_null(prow.get(ef_ba), o_ba[ef_ba], rtol=rtol_ba, atol=atol_ba)
                    if d_ba is not None and d_ba > max_ba_diff:
                        max_ba_diff = d_ba
                    if not ok_ba:
                        issues.append(dict(rep_index=idx_rep, system='Cortex', muscle=muscle, domain='emg_ba', field=ef_ba, abs_diff=d_ba))

                channels_verified += 1

            if snapshot(hpf_p) != snap_h_before:
                issues.append(dict(rep_index=idx_rep, system='Cortex', issue='HPF_MUTATED_DURING_READ'))

        if snapshot(mp) != snap_m_before or snapshot(ep) != snap_e_before:
            issues.append(dict(rep_index=idx_rep, system=sys_name, issue='RAW_SOURCE_MUTATED_DURING_READ'))
        trials_verified += 1

    return dict(
        check='raw_to_trial_spot_recomputation_sos_and_ba',
        representative_trials_verified=trials_verified,
        expected_subjects=len(seen_subjects),
        channels_verified=channels_verified,
        vicon_phases_verified=phases_verified,
        cortex_recording_dates_verified=cortex_dates_verified,
        rtol_sos=rtol_sos,
        atol_sos=atol_sos,
        max_sos_abs_diff=max_sos_diff,
        rtol_ba=rtol_ba,
        atol_ba=atol_ba,
        max_ba_abs_diff=max_ba_diff,
        issue_count=len(issues),
        issues=issues[:20],
        passed=(len(issues) == 0 and trials_verified == len(seen_subjects) and channels_verified > 0),
    )


# ---------------------------------------------------------------------------
# 4. Figures, Governance Disclosures & HTML / Markdown Link Verification
# ---------------------------------------------------------------------------

class _HtmlAttrParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for k, v in attrs:
            if k in ('src', 'href') and v is not None:
                self.links.append(v)


def _verify_figures_reports_and_links(report_dir: Path) -> dict[str, Any]:
    issues: list[str] = []
    fig_checked = 0
    for stem in ORACLE_FIGURE_STEMS:
        for ext in ('.png', '.svg'):
            p = report_dir / 'figures' / f'{stem}{ext}'
            fig_checked += 1
            if not p.is_file():
                issues.append(f'MISSING_FIGURE:{stem}{ext}')
            elif p.stat().st_size <= 1024:
                issues.append(f'FIGURE_TOO_SMALL:{stem}{ext}')

    md_path = report_dir / 'REPORT.md'
    html_path = report_dir / 'REPORT.html'
    md_links_checked = 0
    html_links_checked = 0
    rep_resolved = report_dir.resolve()

    if not md_path.is_file() or md_path.stat().st_size <= 1024:
        issues.append('MISSING_OR_TOO_SMALL_REPORT_MD')
    else:
        md_txt = md_path.read_text(encoding='utf-8')
        for req_tok in ('PROVISIONAL', 'ORDER_UNVERIFIED', 'DESCRIPTIVE_NON_CAUSAL'):
            if req_tok not in md_txt:
                issues.append(f'REPORT_MD_MISSING_TOKEN:{req_tok}')
        md_links = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', md_txt)
        if len(md_links) < len(ORACLE_FIGURE_STEMS):
            issues.append('REPORT_MD_INSUFFICIENT_FIGURE_LINKS')
        for raw_l in md_links:
            clean_l = raw_l.strip().split('#', 1)[0].split('?', 1)[0]
            if not clean_l:
                continue
            md_links_checked += 1
            tgt = (rep_resolved / clean_l).resolve()
            if not tgt.is_relative_to(rep_resolved) or not tgt.is_file() or tgt.stat().st_size <= 1024:
                issues.append(f'BROKEN_MD_LINK:{clean_l}')

    if not html_path.is_file() or html_path.stat().st_size <= 1024:
        issues.append('MISSING_OR_TOO_SMALL_REPORT_HTML')
    else:
        html_txt = html_path.read_text(encoding='utf-8')
        for req_tok in ('PROVISIONAL', 'ORDER_UNVERIFIED', 'DESCRIPTIVE_NON_CAUSAL'):
            if req_tok not in html_txt:
                issues.append(f'REPORT_HTML_MISSING_TOKEN:{req_tok}')
        parser = _HtmlAttrParser()
        parser.feed(html_txt)
        for raw_l in parser.links:
            link = raw_l.strip()
            if not link or link.startswith('#'):
                continue
            if any(link.startswith(sc) for sc in ('http://', 'https://', 'mailto:', 'data:')):
                issues.append(f'EXTERNAL_LINK_FORBIDDEN:{link}')
                continue
            clean_l = link.split('#', 1)[0].split('?', 1)[0]
            html_links_checked += 1
            tgt = (rep_resolved / clean_l).resolve()
            if not tgt.is_relative_to(rep_resolved) or not tgt.is_file() or tgt.stat().st_size <= 1024:
                issues.append(f'BROKEN_HTML_LINK:{clean_l}')
        if html_links_checked < 2 * len(ORACLE_FIGURE_STEMS):
            issues.append('REPORT_HTML_INSUFFICIENT_LOCAL_LINKS')

    return dict(
        check='figures_reports_governance_and_links',
        figures_checked=fig_checked,
        md_links_checked=md_links_checked,
        html_links_checked=html_links_checked,
        issues=issues,
        passed=(len(issues) == 0),
    )


def _render_validation_report_md(
    report_seal: str,
    checks: list[dict[str, Any]],
    started_at: str,
    completed_at: str,
) -> str:
    lines = [
        '# LargeFlick 20 秒生物力學封存階段 · 外部獨立 Raw-to-Table 驗收報告',
        '',
        '> **【PROVISIONAL｜封存後外部獨立重算驗證】**  ',
        '> 本驗證器完全不匯入任何 `largeflick_*` 分析模組，直接自原始 C3D、`.hpf` + `.csv`、`All_Score.xlsx` 與封存表格獨立重算驗證。方法層狀態嚴格維持 **`PROVISIONAL`**（`method_approval = False`），工程與數學重算通過不代表確認性臨床或對外產品行銷實證核可。',
        '',
        f'- **被驗證封存階段 `FINAL_HASHES.json` SHA-256**：`{report_seal}`',
        f'- **驗證啟動時間**：`{started_at}`',
        f'- **驗證完成時間**：`{completed_at}`',
        f'- **檢核總項數**：`{len(checks)}`（通過：`{sum(1 for c in checks if c.get("passed") is True)}`）',
        '',
        '## 逐項獨立核驗摘要表',
        '',
        '| 檢核項目 | 狀態 | 檢核筆數／檔案數 | 最大絕對誤差 | 容差設定 |',
        '| --- | --- | --- | --- | --- |',
    ]
    for c in checks:
        name = str(c.get('check', ''))
        st = 'PASS' if c.get('passed') is True else 'FAIL'
        cnt = (
            c.get('rows_checked')
            if 'rows_checked' in c
            else (
                c.get('files_checked')
                if 'files_checked' in c
                else (
                    c.get('channels_verified')
                    if 'channels_verified' in c
                    else c.get('figures_checked', '—')
                )
            )
        )
        mdiff = c.get('max_abs_diff', c.get('max_sos_abs_diff', '—'))
        if isinstance(mdiff, float):
            mdiff_s = f'{mdiff:.3e}' if math.isfinite(mdiff) else '—'
        else:
            mdiff_s = str(mdiff)
        tol = (
            f"rtol={c['rtol']:.0e}, atol={c['atol']:.0e}"
            if 'rtol' in c
            else (
                f"SOS {c['rtol_sos']:.0e} / BA {c['rtol_ba']:.0e}"
                if 'rtol_sos' in c
                else 'exact'
            )
        )
        lines.append(f'| `{name}` | **{st}** | {cnt} | {mdiff_s} | {tol} |')
    lines.append('')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# 5. Post-Seal Archive Validator CLI Entrypoint
# ---------------------------------------------------------------------------

def _resolve_inside_root(root: Path, candidate: str | Path) -> tuple[Path, str]:
    p = Path(candidate)
    if p.is_absolute():
        resolved = p.resolve()
        no_links(resolved, root)
        if not resolved.is_relative_to(root):
            raise ValueError('PATH_OUTSIDE_ROOT')
        rel = resolved.relative_to(root).as_posix()
        return source(root, rel), rel
    rel_norm = str(candidate).replace('\\', '/')
    resolved = source(root, rel_norm)
    return resolved, resolved.relative_to(root).as_posix()


def validate_largeflick_archive(
    data_root: str | Path,
    report_path: str | Path,
    report_seal: str,
    output_path: str | Path,
) -> dict[str, Any]:
    """Run complete post-seal raw-to-table validation on a LargeFlick biomechanics archive."""
    started_at = datetime.now().astimezone().isoformat()
    root = Path(data_root).resolve()

    out_cand = Path(output_path)
    if not out_cand.is_absolute():
        out_cand = (root / out_cand).resolve()
    else:
        out_cand = out_cand.resolve()
    out_dir = new_archive(root, out_cand)

    checks: list[dict[str, Any]] = []
    try:
        report_dir, report_rel = _resolve_inside_root(root, report_path)

        # 1. Report archive seal & manifest verification
        manifest_records = verify_archive(report_dir, expected_seal=report_seal)
        observed_seal = sha(report_dir / 'FINAL_HASHES.json')
        checks.append(
            dict(
                check='report_archive_seal',
                report_seal_sha256=observed_seal,
                files_checked=len(manifest_records),
                passed=(observed_seal == report_seal),
            )
        )

        # 2. Run status & PROVISIONAL governance verification
        run_info = load(report_dir / 'run.json')
        status_ok = (
            run_info.get('status') == 'LARGEFLICK_BIOMECHANICS_EXPLORATORY_COMPLETE'
            and run_info.get('method_status') == 'PROVISIONAL'
            and run_info.get('formal_percent_mvc_available') is False
        )
        checks.append(
            dict(
                check='run_status_and_provisional_governance',
                observed_status=run_info.get('status'),
                observed_method_status=run_info.get('method_status'),
                passed=status_ok,
            )
        )

        # 3. Source invariance (inputs_before == inputs_after == current on-disk SHA-256)
        inputs_before = load(report_dir / 'inputs_before.json')
        inputs_after = load(report_dir / 'inputs_after.json')
        ledger_match = (inputs_before == inputs_after) and (len(inputs_after) > 0)
        changed_on_disk = 0
        for rel_name, rec_snap in inputs_after.items():
            cur_snap = snapshot(source(root, rel_name))
            if cur_snap != rec_snap:
                changed_on_disk += 1
        checks.append(
            dict(
                check='source_invariance_before_after_and_on_disk',
                files_checked=len(inputs_after),
                before_equals_after=ledger_match,
                changed_files_on_disk=changed_on_disk,
                passed=(ledger_match and changed_on_disk == 0),
            )
        )

        # 4. Upstream archive seals & All_Score.xlsx / staging workbook exact-cell equivalence
        archive_inputs = load(report_dir / 'archive_inputs.json')
        upstream_map: dict[str, Path] = {}
        upstream_ok = len(archive_inputs) >= 4
        for entry in archive_inputs:
            up_p = source(root, entry['path'])
            verify_archive(up_p, expected_seal=entry['seal_sha256'])
            upstream_map[str(entry['role'])] = up_p

        angles_p = upstream_map['angles']
        sec_p = upstream_map['secondary_report']
        angles_run = load(angles_p / 'run.json')
        fresh_score = _oracle_sheet_rows(source(root, 'All_Score.xlsx'))
        score_eq = (
            fresh_score == load(angles_p / 'score_cells.json')
            and fresh_score == load(sec_p / 'score_cells.json')
        )
        fresh_staging = _oracle_sheet_rows(source(root, str(angles_run['staging_workbook'])))
        staging_eq = fresh_staging == load(angles_p / 'staging_cells.json')
        checks.append(
            dict(
                check='upstream_seals_and_exact_workbook_cells',
                files_checked=len(archive_inputs) + 2,
                score_cells_equal=score_eq,
                staging_cells_equal=staging_eq,
                passed=(upstream_ok and score_eq and staging_eq),
            )
        )

        # Load report CSV tables
        trial_df = pd.read_csv(report_dir / 'trial_kinematics_and_scores.csv')
        channel_df = pd.read_csv(report_dir / 'trial_channel_emg.csv')
        phase_df = pd.read_csv(report_dir / 'vicon_phase_split_emg.csv')
        cortex_order_df = pd.read_csv(report_dir / 'cortex_order_audit.csv')
        f1_df = pd.read_csv(report_dir / 'f1_distal_rms_contrasts.csv')
        f2_df = pd.read_csv(report_dir / 'f2_distal_p95env_contrasts.csv')
        f3_df = pd.read_csv(report_dir / 'f3_wrist_balance_contrasts.csv')
        k1_df = pd.read_csv(report_dir / 'k1_kinematics_contrasts.csv')
        perf_df = pd.read_csv(report_dir / 'performance_reference_contrasts.csv')
        speed_eff_df = pd.read_csv(report_dir / 'speed_efficiency_and_adjusted_contrasts.csv')
        fe_df = pd.read_csv(report_dir / 'f4_fe_cr1_models.csv')

        # 5. Raw-to-trial spot recomputation across EVERY subject/system (SOS @ 1e-9 + BA @ 1e-6)
        checks.append(
            _verify_raw_to_trial_spot_checks(
                root=root,
                trial_df=trial_df,
                channel_df=channel_df,
                phase_df=phase_df,
                cortex_order_df=cortex_order_df,
                rtol_sos=1e-9,
                atol_sos=1e-9,
                rtol_ba=1e-6,
                atol_ba=1e-6,
            )
        )

        # 6. Complete 100%-of-rows independent table recomputations at rtol=1e-9, atol=1e-9
        prim_valid = channel_df[
            (channel_df['variant'] == 'primary_notched') & (channel_df['status'] == 'VALID')
        ].copy()
        kin_valid = trial_df[
            trial_df['kinematics_status'].isin(('VALID', 'VALID_KINEMATICS'))
        ].copy()

        f1_cells = {
            m: _oracle_subject_cond_means(prim_valid[prim_valid['muscle'] == m], 'rms_uv', require_positive=True)
            for m in ORACLE_PRIMARY_MUSCLES
        }
        checks.append(
            _verify_contrast_table_all_rows(
                check_name='recompute_f1_distal_rms_contrasts',
                table_df=f1_df,
                cells_by_entity=f1_cells,
                entities=ORACLE_PRIMARY_MUSCLES,
                family_size=18,
                transform='log2_ratio',
                rtol=1e-9,
                atol=1e-9,
            )
        )

        f2_cells = {
            m: _oracle_subject_cond_means(prim_valid[prim_valid['muscle'] == m], 'p95_env_uv', require_positive=True)
            for m in ORACLE_PRIMARY_MUSCLES
        }
        checks.append(
            _verify_contrast_table_all_rows(
                check_name='recompute_f2_distal_p95env_contrasts',
                table_df=f2_df,
                cells_by_entity=f2_cells,
                entities=ORACLE_PRIMARY_MUSCLES,
                family_size=18,
                transform='log2_ratio',
                rtol=1e-9,
                atol=1e-9,
            )
        )

        f3_cells = {
            bm: _oracle_wrist_balance_cells(prim_valid, bm)
            for bm in ORACLE_BALANCE_METRICS
        }
        checks.append(
            _verify_contrast_table_all_rows(
                check_name='recompute_f3_wrist_balance_contrasts',
                table_df=f3_df,
                cells_by_entity=f3_cells,
                entities=ORACLE_BALANCE_METRICS,
                family_size=6,
                transform='diff',
                rtol=1e-9,
                atol=1e-9,
            )
        )

        k1_cells = {
            km: _oracle_subject_cond_means(kin_valid, km, require_positive=False)
            for km in ORACLE_KINEMATICS_METRICS
        }
        checks.append(
            _verify_contrast_table_all_rows(
                check_name='recompute_k1_kinematics_contrasts',
                table_df=k1_df,
                cells_by_entity=k1_cells,
                entities=ORACLE_KINEMATICS_METRICS,
                family_size=9,
                transform='diff',
                rtol=1e-9,
                atol=1e-9,
            )
        )

        perf_cells = {
            ep_col: _oracle_subject_cond_means(trial_df, ep_col, require_positive=False)
            for ep_col in ORACLE_PERF_ENDPOINTS
        }
        checks.append(
            _verify_contrast_table_all_rows(
                check_name='recompute_performance_reference_contrasts',
                table_df=perf_df,
                cells_by_entity=perf_cells,
                entities=ORACLE_PERF_ENDPOINTS,
                family_size=3,
                transform='diff',
                rtol=1e-9,
                atol=1e-9,
            )
        )

        checks.append(
            _verify_speed_efficiency_and_adjusted_all_rows(
                speed_eff_df=speed_eff_df,
                prim_valid=prim_valid,
                kin_valid=kin_valid,
                rtol=1e-9,
                atol=1e-9,
            )
        )

        checks.append(
            _verify_f4a_f4b_fe_cr1_models(
                fe_df=fe_df,
                prim_valid=prim_valid,
                trial_df=trial_df,
                rtol=1e-9,
                atol=1e-9,
            )
        )

        # 7. Figures (6 PNG + 6 SVG > 1024 B), REPORT.md/html (> 1024 B), PROVISIONAL & links
        checks.append(_verify_figures_reports_and_links(report_dir))

        # 8. Post-validation seal invariance check on report archive
        verify_archive(report_dir, expected_seal=report_seal)
        checks.append(
            dict(
                check='report_archive_post_validation_seal',
                report_seal_sha256=report_seal,
                passed=True,
            )
        )

        passed_count = sum(1 for c in checks if c.get('passed') is True)
        all_passed = (passed_count == len(checks)) and (len(checks) > 0)
        if not all_passed:
            raise ValueError('VALIDATION_CHECKS_FAILED')

        completed_at = datetime.now().astimezone().isoformat()
        _write_json(out_dir / 'validation_checks.json', checks)
        _write_json(out_dir / 'code_provenance.json', provenance())
        (out_dir / 'REPORT.md').write_text(
            _render_validation_report_md(report_seal, checks, started_at, completed_at),
            encoding='utf-8',
        )

        run_summary = dict(
            status='PASS',
            all_passed=True,
            source_invariance=True,
            method_status='PROVISIONAL',
            method_approval=False,
            started_at=started_at,
            completed_at=completed_at,
            report_path=report_rel,
            report_seal_sha256=report_seal,
            checks_total=len(checks),
            checks_passed=passed_count,
            checks_failed=0,
        )
        _write_json(out_dir / 'run.json', run_summary)
        val_seal = seal(out_dir)
        run_summary['validation_seal_sha256'] = val_seal
        return run_summary
    except Exception:
        (out_dir / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        _write_json(out_dir / 'validation_checks.json', checks)
        _write_json(
            out_dir / 'run.json',
            dict(
                status='INCOMPLETE',
                all_passed=False,
                method_status='PROVISIONAL',
                method_approval=False,
                report_seal_sha256=report_seal,
                failure='See failure.txt; never append or reuse stage',
            ),
        )
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, help='Study data root directory')
    parser.add_argument('--report', required=True, help='Path to sealed LargeFlick report archive')
    parser.add_argument(
        '--report-seal',
        required=True,
        help='Expected SHA-256 hex digest of report FINAL_HASHES.json',
    )
    parser.add_argument(
        '--output',
        required=True,
        help='New non-existing validation output directory inside --data-root',
    )
    args = parser.parse_args(argv)

    try:
        summary = validate_largeflick_archive(
            data_root=args.data_root,
            report_path=args.report,
            report_seal=args.report_seal,
            output_path=args.output,
        )
        print(f"VALIDATION_STATUS {summary['status']}", flush=True)
        print(f"CHECKS_PASSED {summary['checks_passed']}/{summary['checks_total']}", flush=True)
        print('SEALED_LARGEFLICK_BIOMECHANICS_VALIDATION', flush=True)
        return 0
    except Exception:
        print('VALIDATION_STATUS FAIL', flush=True)
        print('INCOMPLETE_LARGEFLICK_BIOMECHANICS_VALIDATION_SEE_FAILURE', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
