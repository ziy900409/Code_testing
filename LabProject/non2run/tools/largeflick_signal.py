"""Native-rate LargeFlick 20s EMG signal processing and 50 ms burst-envelope metrics.

Implements SPEC.md §§2, 3 (provisional exploratory LargeFlick biomechanics branch):
- Delsys .hpf RecordingDate parsing (including slash dates with 7 fractional digits)
- Float32-division CSV clock verification
- Gap/zero-run/flatline/guard-buffer bad-sample masking
- Segmented zero-phase Butterworth bandpass and system-specific 50/60 Hz notch filtering
- Full-window clean RMS/MAV/iEMG and 100%-clean 50 ms sliding RMS burst-envelope quantiles
- Low-SNR diagnostic flag (bandpass power fraction < 0.15 or notched RMS < 5.0 uV)

No participant IDs, source filenames, or empirical study values belong in this module.
"""
from __future__ import annotations

from datetime import datetime
import math
import re
from typing import Any

import numpy as np
from scipy import signal

try:
    import emg_cohort
except ImportError:  # pragma: no cover - fallback when imported as tools.largeflick_signal
    from tools import emg_cohort  # type: ignore[no-redef]


PRIMARY_MUSCLES: tuple[str, ...] = (
    'Extensor Carpi Radialis',
    'Extensor Carpi Ulnaris',
    'Flexor Carpi Radialis',
    '1st Dorsal Interosseous',
    'Abductor Digiti Quinti',
    'Extensor Indicis',
)
SECONDARY_MUSCLES: tuple[str, ...] = (
    'Biceps Brachii',
    'Triceps Brachii',
)
ALL_MUSCLES: tuple[str, ...] = PRIMARY_MUSCLES + SECONDARY_MUSCLES

SPEC_PARAMS: dict[str, Any] = dict(
    total_sec=20.0,
    burst_win_sec=0.050,
    guard_s=0.05,
    zero_min_samples=10,
    const_min_s=0.01,
    f32_tol_s=1e-4,
    max_raw_bad_frac=0.05,
    min_clean_frac=0.50,
    min_clean_burst_win_frac=0.50,
    low_snr_bp_frac=0.15,
    low_snr_rms_uv=5.0,
    bandpass_hz=[20.0 / 0.802, 450.0 / 0.802],
    filter_order=2,
    padlen=15,
    min_segment_samples=31,
    method_status='provisional',
)

_UNIT_TO_UV: dict[str, float] = {
    'v': 1e6,
    'mv': 1e3,
    'uv': 1.0,
    'µv': 1.0,
    'μv': 1.0,
}

_YMD_RE = re.compile(
    r'^(\d{4})([/-])(\d{1,2})\2(\d{1,2})[T\s]+'
    r'(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?'
    r'(?:\s*(AM|PM|am|pm))?'
    r'(?:\s*(?:Z|z|[+-]\d{2}(?::?\d{2})?))?$'
)

_MDY_OR_DMY_RE = re.compile(
    r'^(\d{1,2})([/-])(\d{1,2})\2(\d{4})[T\s]+'
    r'(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?'
    r'(?:\s*(AM|PM|am|pm))?'
    r'(?:\s*(?:Z|z|[+-]\d{2}(?::?\d{2})?))?$'
)


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open (start, stop) intervals for contiguous True runs in a 1D bool array."""
    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.size == 0 or not np.any(mask_bool):
        return []
    padded = np.empty(mask_bool.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask_bool.view(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    stops = np.flatnonzero(diffs == -1)
    return [(int(s), int(e)) for s, e in zip(starts, stops)]


def _unit_scale_to_uv(unit: str | None) -> float | None:
    """Return multiplier converting signal unit to microvolts, or None if unrecognized."""
    if unit is None:
        return None
    key = str(unit).strip().lower()
    return _UNIT_TO_UV.get(key)


def _apply_ampm(hour: int, ampm: str | None) -> int | None:
    """Convert 12-hour clock + AM/PM token into 24-hour integer, or None if invalid."""
    if ampm is None:
        return hour
    if hour < 1 or hour > 12:
        return None
    token = ampm.upper()
    return (hour % 12) + (12 if token == 'PM' else 0)


def parse_hpf_recording_date_info(text: str | None) -> dict[str, Any]:
    """Parse Delsys .hpf RecordingDate string into naive datetime and format metadata.

    Handles YYYY/MM/DD and YYYY-MM-DD dates, space or 'T' separators, 1..9+ fractional
    second digits (truncating sub-microsecond digits cleanly via `((frac or '') + '000000')[:6]`),
    trailing 'Z' or +/-HH:MM timezone suffixes (stripped to naive local datetime), and
    fallback MM/DD/YYYY (or DD/MM/YYYY) and 12-hour AM/PM formats.
    """
    if text is None:
        return dict(dt=None, fmt_kind=None, sep=None, frac_digits=0)
    s = str(text).strip()
    if not s:
        return dict(dt=None, fmt_kind=None, sep=None, frac_digits=0)

    m_ymd = _YMD_RE.match(s)
    if m_ymd is not None:
        year_s, sep, month_s, day_s, hour_s, min_s, sec_s, frac, ampm = m_ymd.groups()
        hour_24 = _apply_ampm(int(hour_s), ampm)
        if hour_24 is not None:
            frac_digits = len(frac) if frac else 0
            us = int(((frac or '') + '000000')[:6])
            try:
                dt = datetime(
                    int(year_s),
                    int(month_s),
                    int(day_s),
                    hour_24,
                    int(min_s),
                    int(sec_s),
                    us,
                )
                base_kind = 'ymd_slash' if sep == '/' else 'ymd_iso'
                fmt_kind = f'{base_kind}_ampm' if ampm else base_kind
                return dict(dt=dt, fmt_kind=fmt_kind, sep=sep, frac_digits=frac_digits)
            except ValueError:
                pass

    m_alt = _MDY_OR_DMY_RE.match(s)
    if m_alt is not None:
        p1_s, sep, p2_s, year_s, hour_s, min_s, sec_s, frac, ampm = m_alt.groups()
        hour_24 = _apply_ampm(int(hour_s), ampm)
        if hour_24 is not None:
            frac_digits = len(frac) if frac else 0
            us = int(((frac or '') + '000000')[:6])
            p1, p2 = int(p1_s), int(p2_s)
            candidates = (
                (p1, p2, 'mdy_ampm' if ampm else 'mdy'),
                (p2, p1, 'dmy_ampm' if ampm else 'dmy'),
            )
            for month_i, day_i, kind in candidates:
                try:
                    dt = datetime(
                        int(year_s),
                        month_i,
                        day_i,
                        hour_24,
                        int(min_s),
                        int(sec_s),
                        us,
                    )
                    return dict(dt=dt, fmt_kind=kind, sep=sep, frac_digits=frac_digits)
                except ValueError:
                    continue

    return dict(dt=None, fmt_kind=None, sep=None, frac_digits=0)


def parse_hpf_recording_date(text: str | None) -> datetime | None:
    """Parse Delsys .hpf RecordingDate string into a naive local datetime, or None."""
    return parse_hpf_recording_date_info(text)['dt']


def verify_float32_division_clock(
    ts: np.ndarray | list[float],
    fs: float,
    tol_s: float = SPEC_PARAMS['f32_tol_s'],
) -> dict[str, int | float]:
    """Verify 1D monotonic finite CSV timestamps against float32(row)/float32(fs) within tol_s."""
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim != 1 or not np.isfinite(fs) or fs <= 0.0 or not np.isfinite(tol_s) or tol_s < 0.0:
        raise ValueError('INVALID_CLOCK_INPUT')

    finite_idx = np.flatnonzero(np.isfinite(arr))
    if finite_idx.size < 3:
        raise ValueError('INVALID_CLOCK_INPUT')

    finite_ts = arr[finite_idx]
    if np.any(np.diff(finite_ts) <= 0.0):
        raise ValueError('NON_MONOTONIC_TIMESTAMPS')

    pred = (finite_idx.astype(np.float32) / np.float32(fs)).astype(np.float64)
    err = np.abs(finite_ts - pred)
    max_abs_err_s = float(np.max(err))
    over_tol_count = int(np.sum(err > tol_s))
    if max_abs_err_s > tol_s:
        raise ValueError('CLOCK_EXCEEDS_FLOAT32_TOLERANCE')

    return dict(
        finite_rows=int(finite_idx.size),
        max_abs_err_s=max_abs_err_s,
        over_tol_count=over_tol_count,
        first_valid_row=int(finite_idx[0]),
        last_valid_row=int(finite_idx[-1]),
    )


def build_bad_mask(
    x: np.ndarray | list[float],
    fs: float,
    blank_ts_mask: np.ndarray | list[bool] | None = None,
    zero_min_samples: int = 10,
    const_min_s: float = 0.01,
    guard_s: float = 0.05,
) -> dict[str, Any]:
    """Build raw and guard-buffered bad-sample masks for a single 20s EMG channel."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError('INVALID_SIGNAL_INPUT')
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError('INVALID_SAMPLE_RATE')
    if (
        zero_min_samples < 1
        or not np.isfinite(const_min_s)
        or const_min_s <= 0.0
        or not np.isfinite(guard_s)
        or guard_s < 0.0
    ):
        raise ValueError('INVALID_MASK_PARAMETERS')

    n = arr.size
    finite = np.isfinite(arr)
    raw_bad_mask = ~finite

    if blank_ts_mask is not None:
        blank = np.asarray(blank_ts_mask, dtype=bool)
        if blank.ndim != 1 or blank.size != n:
            raise ValueError('BLANK_MASK_LENGTH_MISMATCH')
        raw_bad_mask |= blank

    # Contiguous exact-zero runs (== 0.0) of length >= zero_min_samples (10).
    zero_mask = finite & (arr == 0.0)
    for s, e in _true_runs(zero_mask):
        if (e - s) >= zero_min_samples:
            raw_bad_mask[s:e] = True

    # Contiguous constant runs (arr[:-1] == arr[1:]) of length >= max(2, ceil(const_min_s * fs - 1e-12)).
    const_min_samples = max(2, int(math.ceil(const_min_s * fs - 1e-12)))
    if n >= const_min_samples:
        same_next = finite[:-1] & finite[1:] & (arr[:-1] == arr[1:])
        for s, e in _true_runs(same_next):
            run_len = (e - s) + 1
            if run_len >= const_min_samples:
                raw_bad_mask[s : e + 1] = True

    raw_bad_runs = _true_runs(raw_bad_mask)
    guard_samples = int(round(guard_s * fs))
    guarded_bad_mask = raw_bad_mask.copy()
    if guard_samples > 0 and raw_bad_runs:
        for s, e in raw_bad_runs:
            g_lo = max(0, s - guard_samples)
            g_hi = min(n, e + guard_samples)
            guarded_bad_mask[g_lo:g_hi] = True

    max_run_samples = max((e - s) for s, e in raw_bad_runs) if raw_bad_runs else 0
    return dict(
        raw_bad_mask=raw_bad_mask,
        guarded_bad_mask=guarded_bad_mask,
        raw_bad_fraction=float(np.mean(raw_bad_mask)),
        guarded_bad_fraction=float(np.mean(guarded_bad_mask)),
        n_raw_bad_runs=len(raw_bad_runs),
        max_raw_bad_run_ms=float(max_run_samples * 1000.0 / fs),
        raw_bad_runs=raw_bad_runs,
    )


def segmented_filter(
    x: np.ndarray | list[float],
    raw_bad_mask: np.ndarray | list[bool],
    fs: float,
    system: str,
    apply_notch: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter contiguous clean spans independently without crossing raw_bad_mask runs."""
    if system not in emg_cohort.NOTCH:
        raise ValueError(f'UNKNOWN_SYSTEM: {system}')
    bp_hz = SPEC_PARAMS['bandpass_hz']
    if not np.isfinite(fs) or fs <= 2.0 * bp_hz[1]:
        raise ValueError('FS_BELOW_BANDPASS_NYQUIST')

    arr = np.asarray(x, dtype=np.float64)
    bad = np.asarray(raw_bad_mask, dtype=bool)
    if arr.ndim != 1 or bad.ndim != 1 or arr.size != bad.size:
        raise ValueError('SIGNAL_MASK_SHAPE_MISMATCH')
    if np.any(~bad & ~np.isfinite(arr)):
        raise ValueError('NONFINITE_IN_CLEAN_SPAN')

    order = int(SPEC_PARAMS['filter_order'])
    padlen = int(SPEC_PARAMS['padlen'])
    min_seg = int(SPEC_PARAMS['min_segment_samples'])

    bp_sos = signal.butter(order, bp_hz, btype='bandpass', fs=fs, output='sos')
    nyquist = 0.5 * float(fs)
    notch_sos_list = (
        [
            signal.butter(order, cutoff, btype='bandstop', fs=fs, output='sos')
            for cutoff in emg_cohort.NOTCH[system]
            if cutoff[1] < nyquist
        ]
        if apply_notch
        else []
    )

    n = arr.size
    bp_signal = np.zeros(n, dtype=np.float64)
    filtered_signal = np.zeros(n, dtype=np.float64)
    short_unfiltered_mask = np.zeros(n, dtype=bool)

    for s, e in _true_runs(~bad):
        if (e - s) < min_seg:
            short_unfiltered_mask[s:e] = True
            continue
        seg_bp = signal.sosfiltfilt(bp_sos, arr[s:e], padtype='odd', padlen=padlen)
        bp_signal[s:e] = seg_bp
        if apply_notch:
            seg_fin = seg_bp.copy()
            for nsos in notch_sos_list:
                seg_fin = signal.sosfiltfilt(nsos, seg_fin, padtype='odd', padlen=padlen)
            filtered_signal[s:e] = seg_fin
        else:
            filtered_signal[s:e] = seg_bp

    return bp_signal, filtered_signal, short_unfiltered_mask


def compute_sliding_rms_envelope(
    z_uv: np.ndarray | list[float],
    clean_mask: np.ndarray | list[bool],
    fs: float,
    win_sec: float = 0.050,
) -> np.ndarray:
    """Compute 100%-clean sliding short-window RMS envelope using exact float64/int64 cumsums."""
    z_arr = np.asarray(z_uv, dtype=np.float64)
    c_mask = np.asarray(clean_mask, dtype=bool)
    if z_arr.ndim != 1 or c_mask.ndim != 1 or z_arr.size != c_mask.size:
        raise ValueError('SIGNAL_MASK_SHAPE_MISMATCH')
    if not np.isfinite(fs) or fs <= 0.0 or not np.isfinite(win_sec) or win_sec <= 0.0:
        raise ValueError('INVALID_ENVELOPE_PARAMETERS')

    w = int(round(win_sec * fs))
    if w < 1 or z_arr.size < w:
        raise ValueError('WINDOW_EXCEEDS_SIGNAL_LENGTH')

    z_clean = np.where(c_mask, z_arr, 0.0)
    if not np.isfinite(z_clean).all():
        raise ValueError('NONFINITE_IN_CLEAN_SIGNAL')

    sq_cs = np.r_[0.0, np.cumsum(z_clean * z_clean, dtype=np.float64)]
    bad_cs = np.r_[0, np.cumsum((~c_mask).astype(np.int64), dtype=np.int64)]
    valid_win = (bad_cs[w:] - bad_cs[:-w]) == 0
    return np.sqrt(np.maximum(0.0, (sq_cs[w:] - sq_cs[:-w])[valid_win] / float(w)))


def _empty_channel_result(
    status: str,
    reason: str,
    fs: float,
    apply_notch: bool,
    *,
    raw_bad_fraction: float = np.nan,
    guarded_bad_fraction: float = np.nan,
    clean_fraction: float = np.nan,
    n_raw_bad_runs: int = 0,
    max_raw_bad_run_ms: float = np.nan,
    n_clean_samples: int = 0,
    n_clean_burst_windows: int = 0,
    bandpass_power_fraction: float = np.nan,
    notch_rms_uv: float = np.nan,
    low_snr_flag: bool = False,
    return_arrays: bool = False,
    z_uv: np.ndarray | None = None,
    clean_mask: np.ndarray | None = None,
    n_samples: int = 0,
) -> dict[str, Any]:
    out: dict[str, Any] = dict(
        status=status,
        reason=reason,
        envelope_status='NOT_COMPUTED',
        fs_hz=float(fs),
        apply_notch=bool(apply_notch),
        raw_bad_fraction=float(raw_bad_fraction),
        guarded_bad_fraction=float(guarded_bad_fraction),
        clean_fraction=float(clean_fraction),
        n_raw_bad_runs=int(n_raw_bad_runs),
        max_raw_bad_run_ms=float(max_raw_bad_run_ms),
        n_clean_samples=int(n_clean_samples),
        n_clean_burst_windows=int(n_clean_burst_windows),
        bandpass_power_fraction=float(bandpass_power_fraction),
        notch_rms_uv=float(notch_rms_uv),
        low_snr_flag=bool(low_snr_flag),
        rms_uv=np.nan,
        p95_env_uv=np.nan,
        p90_env_uv=np.nan,
        p50_env_uv=np.nan,
        burst_tonic_ratio=np.nan,
        mav_uv=np.nan,
        iemg_uv_s=np.nan,
    )
    if return_arrays:
        out['z_uv'] = (
            z_uv
            if z_uv is not None
            else np.full(n_samples, np.nan, dtype=np.float64)
        )
        out['clean_mask'] = (
            clean_mask
            if clean_mask is not None
            else np.zeros(n_samples, dtype=bool)
        )
    return out


def analyze_emg_channel(
    x: np.ndarray | list[float],
    fs: float,
    system: str,
    unit: str | None,
    blank_ts_mask: np.ndarray | list[bool] | None = None,
    apply_notch: bool = True,
    nominal_sec: float = 20.0,
    return_arrays: bool = False,
) -> dict[str, Any]:
    """Run full single-channel LargeFlick 20s EMG preprocessing, QC gates, and burst analysis."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError('INVALID_SIGNAL_INPUT')
    if not np.isfinite(fs) or fs <= 0.0 or not np.isfinite(nominal_sec) or nominal_sec <= 0.0:
        raise ValueError('INVALID_SAMPLE_RATE_OR_DURATION')

    scale_uv = _unit_scale_to_uv(unit)
    if scale_uv is None:
        return _empty_channel_result(
            status='REJECTED',
            reason='UNKNOWN_SIGNAL_UNIT',
            fs=fs,
            apply_notch=apply_notch,
            low_snr_flag=False,
            return_arrays=return_arrays,
            n_samples=arr.size,
        )

    bm = build_bad_mask(
        arr,
        fs=fs,
        blank_ts_mask=blank_ts_mask,
        zero_min_samples=int(SPEC_PARAMS['zero_min_samples']),
        const_min_s=float(SPEC_PARAMS['const_min_s']),
        guard_s=float(SPEC_PARAMS['guard_s']),
    )
    bp_signal, notched_signal, short_mask = segmented_filter(
        arr,
        bm['raw_bad_mask'],
        fs=fs,
        system=system,
        apply_notch=True,
    )
    active_sig = notched_signal if apply_notch else bp_signal
    z_uv = active_sig * scale_uv
    clean_mask = (~bm['guarded_bad_mask']) & (~short_mask)

    clean_fraction = float(np.mean(clean_mask))
    n_clean_samples = int(np.sum(clean_mask))

    if bm['raw_bad_fraction'] >= float(SPEC_PARAMS['max_raw_bad_frac']):
        return _empty_channel_result(
            status='INSUFFICIENT_CLEAN_SUPPORT',
            reason='RAW_BAD_FRACTION_GE_5PCT',
            fs=fs,
            apply_notch=apply_notch,
            raw_bad_fraction=bm['raw_bad_fraction'],
            guarded_bad_fraction=bm['guarded_bad_fraction'],
            clean_fraction=clean_fraction,
            n_raw_bad_runs=bm['n_raw_bad_runs'],
            max_raw_bad_run_ms=bm['max_raw_bad_run_ms'],
            n_clean_samples=n_clean_samples,
            return_arrays=return_arrays,
            z_uv=z_uv,
            clean_mask=clean_mask,
        )

    if (
        clean_fraction < float(SPEC_PARAMS['min_clean_frac'])
        or n_clean_samples < int(SPEC_PARAMS['min_segment_samples'])
    ):
        return _empty_channel_result(
            status='INSUFFICIENT_CLEAN_SUPPORT',
            reason='CLEAN_FRACTION_BELOW_50PCT',
            fs=fs,
            apply_notch=apply_notch,
            raw_bad_fraction=bm['raw_bad_fraction'],
            guarded_bad_fraction=bm['guarded_bad_fraction'],
            clean_fraction=clean_fraction,
            n_raw_bad_runs=bm['n_raw_bad_runs'],
            max_raw_bad_run_ms=bm['max_raw_bad_run_ms'],
            n_clean_samples=n_clean_samples,
            return_arrays=return_arrays,
            z_uv=z_uv,
            clean_mask=clean_mask,
        )

    win_sec = float(SPEC_PARAMS['burst_win_sec'])
    w = int(round(win_sec * fs))
    if w >= 1 and arr.size >= w:
        clean_env_uv = compute_sliding_rms_envelope(z_uv, clean_mask, fs=fs, win_sec=win_sec)
    else:
        clean_env_uv = np.empty(0, dtype=np.float64)

    n_total_win = max(1, int(arr.size) - w + 1)
    min_burst_win = max(
        10,
        int(math.ceil(float(SPEC_PARAMS['min_clean_burst_win_frac']) * n_total_win)),
    )
    # SPEC §3.2(2): too few 100%-clean 50 ms windows sets ONLY the envelope metrics to NaN.
    # The channel already passed the §3.1(4) estimability gate, so RMS / MAV / iEMG /
    # LOW_SNR_FLAG remain valid and the channel stays VALID for F1, F3 and F4 (DECISIONS D005).
    envelope_ok = len(clean_env_uv) >= min_burst_win
    envelope_status = 'OK' if envelope_ok else 'INSUFFICIENT_CLEAN_BURST_WINDOWS'

    raw_clean = arr[clean_mask]
    bp_clean = bp_signal[clean_mask]
    nt_clean_uv = notched_signal[clean_mask] * scale_uv
    z_clean_uv = z_uv[clean_mask]

    raw_p = float(np.mean(raw_clean * raw_clean))
    bandpass_power_fraction = float(np.mean(bp_clean * bp_clean) / raw_p) if raw_p > 0.0 else 0.0
    notch_rms_uv = float(np.sqrt(np.mean(nt_clean_uv * nt_clean_uv)))
    rms_uv = float(np.sqrt(np.mean(z_clean_uv * z_clean_uv)))
    low_snr_flag = bool(
        (bandpass_power_fraction < float(SPEC_PARAMS['low_snr_bp_frac']))
        or (notch_rms_uv < float(SPEC_PARAMS['low_snr_rms_uv']))
    )

    if (
        not np.isfinite(rms_uv)
        or rms_uv <= 0.0
        or not np.isfinite(notch_rms_uv)
        or notch_rms_uv <= 0.0
    ):
        return _empty_channel_result(
            status='REJECTED',
            reason='NONPOSITIVE_FILTERED_RMS',
            fs=fs,
            apply_notch=apply_notch,
            raw_bad_fraction=bm['raw_bad_fraction'],
            guarded_bad_fraction=bm['guarded_bad_fraction'],
            clean_fraction=clean_fraction,
            n_raw_bad_runs=bm['n_raw_bad_runs'],
            max_raw_bad_run_ms=bm['max_raw_bad_run_ms'],
            n_clean_samples=n_clean_samples,
            n_clean_burst_windows=len(clean_env_uv),
            bandpass_power_fraction=bandpass_power_fraction,
            notch_rms_uv=notch_rms_uv,
            low_snr_flag=low_snr_flag,
            return_arrays=return_arrays,
            z_uv=z_uv,
            clean_mask=clean_mask,
        )

    mav_uv = float(np.mean(np.abs(z_clean_uv)))
    iemg_uv_s = float(nominal_sec * mav_uv)
    if envelope_ok:
        p50_env_uv, p90_env_uv, p95_env_uv = [
            float(q) for q in np.quantile(clean_env_uv, [0.50, 0.90, 0.95], method='linear')
        ]
        burst_tonic_ratio = float(p95_env_uv / p50_env_uv) if p50_env_uv > 0.0 else float('nan')
    else:
        p50_env_uv = p90_env_uv = p95_env_uv = burst_tonic_ratio = float('nan')

    out: dict[str, Any] = dict(
        status='VALID',
        reason='OK',
        envelope_status=envelope_status,
        fs_hz=float(fs),
        apply_notch=bool(apply_notch),
        raw_bad_fraction=float(bm['raw_bad_fraction']),
        guarded_bad_fraction=float(bm['guarded_bad_fraction']),
        clean_fraction=clean_fraction,
        n_raw_bad_runs=int(bm['n_raw_bad_runs']),
        max_raw_bad_run_ms=float(bm['max_raw_bad_run_ms']),
        n_clean_samples=n_clean_samples,
        n_clean_burst_windows=int(len(clean_env_uv)),
        bandpass_power_fraction=bandpass_power_fraction,
        notch_rms_uv=notch_rms_uv,
        low_snr_flag=low_snr_flag,
        rms_uv=rms_uv,
        p95_env_uv=p95_env_uv,
        p90_env_uv=p90_env_uv,
        p50_env_uv=p50_env_uv,
        burst_tonic_ratio=burst_tonic_ratio,
        mav_uv=mav_uv,
        iemg_uv_s=iemg_uv_s,
    )
    if return_arrays:
        out['z_uv'] = z_uv
        out['clean_mask'] = clean_mask
    return out
