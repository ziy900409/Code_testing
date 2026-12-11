"""Native-rate GridShot 150s EMG signal processing and JASA fatigue slope estimation.

Implements SPEC.md §§2, 3, 4 (provisional exploratory fatigue branch):
- Float32-division CSV clock verification
- Gap/flatline/guard-buffer bad-sample masking
- Segmented zero-phase Butterworth bandpass and system-specific notch filtering
- Epoch-wise RMS and clean-segment Welch PSD (MDF / MNF)
- Within-trial baseline normalization, OLS / Theil-Sen slopes, and JASA quadrant classification

No participant IDs, source filenames, or study values belong in this module.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import integrate, signal, stats

try:
    from emg_cohort import NOTCH
except ImportError:  # pragma: no cover - fallback when imported as tools.gridshot_jasa_signal
    from tools.emg_cohort import NOTCH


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
    total_sec=150.0,
    epoch_sec_primary=10.0,
    epoch_sec_sens=5.0,
    welch_sec=1.0,
    welch_step_sec=0.5,
    guard_s=0.05,
    zero_min_samples=10,
    const_min_s=0.01,
    f32_tol_s=1e-4,
    max_raw_bad_frac=0.05,
    min_epoch_valid_frac=0.50,
    min_epoch_welch_frac=0.50,
    min_valid_epochs_10s=10,
    min_end_epochs_10s=2,
    low_snr_bp_frac=0.15,
    low_snr_rms_uv=5.0,
    psd_band_hz=(20.0, 450.0),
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


def _ols_slope_intercept(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute exact ordinary least squares slope and intercept."""
    t_mean = float(np.mean(t))
    y_mean = float(np.mean(y))
    t_c = t - t_mean
    denom = float(np.dot(t_c, t_c))
    if denom <= 0.0 or not np.isfinite(denom):
        raise ValueError('DEGENERATE_TIME_AXIS')
    slope = float(np.dot(t_c, y - y_mean) / denom)
    intercept = float(y_mean - slope * t_mean)
    return slope, intercept


def _unit_scale_to_uv(unit: str | None) -> float | None:
    """Return multiplier converting signal unit to microvolts, or None if unrecognized."""
    if unit is None:
        return None
    key = str(unit).strip().lower()
    return _UNIT_TO_UV.get(key)


def verify_float32_division_clock(
    ts: np.ndarray | list[float],
    fs: float,
    tol_s: float = SPEC_PARAMS['f32_tol_s'],
) -> dict[str, int | float]:
    """Verify CSV timestamps against native float32(row)/float32(fs) division clock."""
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim != 1 or not np.isfinite(fs) or fs <= 0.0 or not np.isfinite(tol_s) or tol_s < 0.0:
        raise ValueError('INVALID_CLOCK_INPUT')

    finite_idx = np.flatnonzero(np.isfinite(arr))
    if finite_idx.size < 3:
        raise ValueError('INVALID_CLOCK_INPUT')

    finite_ts = arr[finite_idx]
    if np.any(np.diff(finite_ts) < 0.0):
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
    zero_min_samples: int = SPEC_PARAMS['zero_min_samples'],
    const_min_s: float = SPEC_PARAMS['const_min_s'],
    guard_s: float = SPEC_PARAMS['guard_s'],
) -> dict[str, Any]:
    """Build raw and guard-buffered bad-sample masks for a single EMG channel."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError('INVALID_SIGNAL_INPUT')
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError('INVALID_SAMPLE_RATE')
    if zero_min_samples < 1 or not np.isfinite(const_min_s) or const_min_s <= 0.0 or not np.isfinite(guard_s) or guard_s < 0.0:
        raise ValueError('INVALID_MASK_PARAMETERS')

    n = arr.size
    finite = np.isfinite(arr)
    raw_bad_mask = ~finite

    if blank_ts_mask is not None:
        blank = np.asarray(blank_ts_mask, dtype=bool)
        if blank.ndim != 1 or blank.size != n:
            raise ValueError('BLANK_MASK_LENGTH_MISMATCH')
        raw_bad_mask |= blank

    # Contiguous exact-zero runs of length >= zero_min_samples.
    zero_mask = finite & (arr == 0.0)
    for s, e in _true_runs(zero_mask):
        if (e - s) >= zero_min_samples:
            raw_bad_mask[s:e] = True

    # Contiguous constant runs (diff == 0) of length >= ceil(const_min_s * fs).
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
    """Filter contiguous clean spans independently without crossing raw bad runs."""
    if system not in NOTCH:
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
    notch_sos_list = (
        [signal.butter(order, cutoff, btype='bandstop', fs=fs, output='sos') for cutoff in NOTCH[system]]
        if apply_notch
        else []
    )

    n = arr.size
    bp_signal = np.zeros(n, dtype=np.float64)
    final_signal = np.zeros(n, dtype=np.float64)
    short_span_mask = np.zeros(n, dtype=bool)

    for s, e in _true_runs(~bad):
        if (e - s) < min_seg:
            short_span_mask[s:e] = True
            continue
        seg_bp = signal.sosfiltfilt(bp_sos, arr[s:e], padtype='odd', padlen=padlen)
        bp_signal[s:e] = seg_bp
        if apply_notch:
            seg_fin = seg_bp.copy()
            for nsos in notch_sos_list:
                seg_fin = signal.sosfiltfilt(nsos, seg_fin, padtype='odd', padlen=padlen)
            final_signal[s:e] = seg_fin
        else:
            final_signal[s:e] = seg_bp

    return bp_signal, final_signal, short_span_mask


def _compute_band_mdf_mnf(f_band: np.ndarray, p_band: np.ndarray) -> tuple[float | None, float | None]:
    """Compute linear-interpolated MDF and power-weighted MNF over a frequency band."""
    if f_band.size < 2 or not np.isfinite(p_band).all():
        return None, None
    power_sum = float(np.sum(p_band))
    if power_sum <= 0.0 or not np.isfinite(power_sum):
        return None, None

    mnf_hz = float(np.sum(f_band * p_band) / power_sum)
    cum = np.concatenate(([0.0], integrate.cumulative_trapezoid(p_band, f_band)))
    total_area = float(cum[-1])
    if total_area <= 0.0 or not np.isfinite(total_area):
        return None, None

    half = 0.5 * total_area
    idx = int(np.searchsorted(cum, half, side='left'))
    if idx <= 0:
        mdf_hz = float(f_band[0])
    elif idx >= f_band.size:
        mdf_hz = float(f_band[-1])
    elif cum[idx] == half:
        mdf_hz = float(f_band[idx])
    else:
        c0 = float(cum[idx - 1])
        c1 = float(cum[idx])
        f0 = float(f_band[idx - 1])
        f1 = float(f_band[idx])
        mdf_hz = float(f0 + (half - c0) / (c1 - c0) * (f1 - f0))
    return mdf_hz, mnf_hz


def compute_epoch_metrics(
    z: np.ndarray | list[float],
    guarded_bad_mask: np.ndarray | list[bool],
    fs: float,
    total_sec: float = SPEC_PARAMS['total_sec'],
    epoch_sec: float = SPEC_PARAMS['epoch_sec_primary'],
    welch_sec: float = SPEC_PARAMS['welch_sec'],
    welch_step_sec: float = SPEC_PARAMS['welch_step_sec'],
    psd_band_hz: tuple[float, float] = SPEC_PARAMS['psd_band_hz'],
) -> list[dict[str, Any]]:
    """Compute epoch-wise RMS and clean-segment Welch MDF / MNF across contiguous epochs."""
    arr = np.asarray(z, dtype=np.float64)
    bad = np.asarray(guarded_bad_mask, dtype=bool)
    if arr.ndim != 1 or bad.ndim != 1 or arr.size != bad.size:
        raise ValueError('SIGNAL_MASK_SHAPE_MISMATCH')
    if (
        not np.isfinite(fs)
        or fs <= 0.0
        or not np.isfinite(total_sec)
        or total_sec <= 0.0
        or not np.isfinite(epoch_sec)
        or epoch_sec <= 0.0
        or not np.isfinite(welch_sec)
        or welch_sec <= 0.0
        or not np.isfinite(welch_step_sec)
        or welch_step_sec <= 0.0
    ):
        raise ValueError('INVALID_EPOCH_PARAMETERS')
    if len(psd_band_hz) != 2 or psd_band_hz[0] < 0.0 or psd_band_hz[0] >= psd_band_hz[1]:
        raise ValueError('INVALID_PSD_BAND')

    n = arr.size
    n_epochs = int(round(total_sec / epoch_sec))
    n_seg = int(round(welch_sec * fs))
    step = int(round(welch_step_sec * fs))
    if n_seg < 2 or step < 1:
        raise ValueError('INVALID_WELCH_PARAMETERS')

    win = signal.windows.hann(n_seg, sym=False)
    scale = float(fs * np.sum(win * win))
    freqs = np.fft.rfftfreq(n_seg, d=1.0 / fs)
    band_mask = (freqs >= psd_band_hz[0]) & (freqs <= psd_band_hz[1])
    f_band = freqs[band_mask]
    is_even = (n_seg % 2) == 0

    min_valid_frac = float(SPEC_PARAMS['min_epoch_valid_frac'])
    min_welch_frac = float(SPEC_PARAMS['min_epoch_welch_frac'])

    results: list[dict[str, Any]] = []
    for k in range(n_epochs):
        w_lo = int(round(k * epoch_sec * fs))
        w_hi = min(n, int(round((k + 1) * epoch_sec * fs)))
        t_start_s = float(k * epoch_sec)
        t_stop_s = float((k + 1) * epoch_sec)
        t_mid_min = float(((k + 0.5) * epoch_sec) / 60.0)

        if w_lo >= n or w_hi <= w_lo:
            results.append(
                dict(
                    epoch_index=k,
                    t_start_s=t_start_s,
                    t_stop_s=t_stop_s,
                    t_mid_min=t_mid_min,
                    valid_sample_frac=0.0,
                    rms=None,
                    n_clean_welch=0,
                    n_total_welch=0,
                    mdf_hz=None,
                    mnf_hz=None,
                    valid_rms=False,
                    valid_spectral=False,
                    valid_epoch=False,
                )
            )
            continue

        epoch_bad = bad[w_lo:w_hi]
        epoch_z = arr[w_lo:w_hi]
        valid_sample_frac = float(np.mean(~epoch_bad))

        rms: float | None = None
        valid_rms = False
        if valid_sample_frac >= min_valid_frac:
            z_valid = epoch_z[~epoch_bad]
            if z_valid.size > 0 and np.isfinite(z_valid).all():
                rms = float(np.sqrt(np.mean(z_valid * z_valid)))
                valid_rms = True

        starts = range(w_lo, w_hi - n_seg + 1, step) if (w_hi - w_lo) >= n_seg else range(0)
        n_total_welch = len(starts)
        clean_starts = [
            s
            for s in starts
            if not np.any(bad[s : s + n_seg]) and np.isfinite(arr[s : s + n_seg]).all()
        ]
        n_clean_welch = len(clean_starts)

        mdf_hz: float | None = None
        mnf_hz: float | None = None
        valid_spectral = False
        min_clean_needed = int(math.ceil(min_welch_frac * n_total_welch)) if n_total_welch > 0 else 1
        if n_total_welch > 0 and n_clean_welch >= min_clean_needed:
            psd_accum = np.zeros(freqs.size, dtype=np.float64)
            for s in clean_starts:
                seg = arr[s : s + n_seg]
                seg_demeaned = seg - float(np.mean(seg))
                spectrum = np.fft.rfft(seg_demeaned * win)
                psd = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag) / scale
                if is_even:
                    psd[1:-1] *= 2.0
                else:
                    psd[1:] *= 2.0
                psd_accum += psd
            psd_mean = psd_accum / float(n_clean_welch)
            mdf_hz, mnf_hz = _compute_band_mdf_mnf(f_band, psd_mean[band_mask])
            valid_spectral = mdf_hz is not None and mnf_hz is not None

        results.append(
            dict(
                epoch_index=k,
                t_start_s=t_start_s,
                t_stop_s=t_stop_s,
                t_mid_min=t_mid_min,
                valid_sample_frac=valid_sample_frac,
                rms=rms,
                n_clean_welch=n_clean_welch,
                n_total_welch=n_total_welch,
                mdf_hz=mdf_hz,
                mnf_hz=mnf_hz,
                valid_rms=valid_rms,
                valid_spectral=valid_spectral,
                valid_epoch=bool(valid_rms and valid_spectral),
            )
        )

    return results


def classify_jasa_quadrant(slope_rms: float | None, slope_mdf: float | None) -> str:
    """Classify (slope_rms, slope_mdf) into Luttmann et al. (2000) JASA quadrants."""
    if slope_rms is None or slope_mdf is None:
        return 'Boundary'
    if not (np.isfinite(slope_rms) and np.isfinite(slope_mdf)):
        return 'Boundary'
    if slope_rms > 0.0 and slope_mdf < 0.0:
        return 'Fatigue'
    if slope_rms > 0.0 and slope_mdf > 0.0:
        return 'Force_Increase'
    if slope_rms < 0.0 and slope_mdf > 0.0:
        return 'Force_Decrease'
    if slope_rms < 0.0 and slope_mdf < 0.0:
        return 'Recovery'
    return 'Boundary'


def fit_jasa_channel(
    x: np.ndarray | list[float],
    fs: float,
    system: str,
    blank_ts_mask: np.ndarray | list[bool] | None = None,
    apply_notch: bool = True,
    epoch_sec: float = SPEC_PARAMS['epoch_sec_primary'],
    unit: str = 'V',
    total_sec: float = SPEC_PARAMS['total_sec'],
) -> dict[str, Any]:
    """Run full single-channel GridShot JASA fatigue estimation pipeline."""
    arr = np.asarray(x, dtype=np.float64)
    mask_info = build_bad_mask(
        arr,
        fs=fs,
        blank_ts_mask=blank_ts_mask,
        zero_min_samples=SPEC_PARAMS['zero_min_samples'],
        const_min_s=SPEC_PARAMS['const_min_s'],
        guard_s=SPEC_PARAMS['guard_s'],
    )

    bp_signal, final_signal, short_span_mask = segmented_filter(
        arr,
        mask_info['raw_bad_mask'],
        fs=fs,
        system=system,
        apply_notch=apply_notch,
    )
    if apply_notch:
        notched_signal = final_signal
    else:
        _, notched_signal, _ = segmented_filter(
            arr,
            mask_info['raw_bad_mask'],
            fs=fs,
            system=system,
            apply_notch=True,
        )

    effective_bad_mask = mask_info['guarded_bad_mask'] | short_span_mask
    clean_mask = ~effective_bad_mask
    unit_scale = _unit_scale_to_uv(unit)

    if np.any(clean_mask):
        raw_clean = arr[clean_mask]
        bp_clean = bp_signal[clean_mask]
        fin_clean = final_signal[clean_mask]
        notch_clean = notched_signal[clean_mask]
        raw_power = float(np.mean(raw_clean * raw_clean))
        bp_power = float(np.mean(bp_clean * bp_clean))
        bandpass_power_fraction = float(bp_power / raw_power) if raw_power > 0.0 else 0.0
        rms_clean = float(np.sqrt(np.mean(fin_clean * fin_clean)))
        notch_rms_clean = float(np.sqrt(np.mean(notch_clean * notch_clean)))
        rms_uv = float(rms_clean * unit_scale) if unit_scale is not None else None
        notch_rms_uv = float(notch_rms_clean * unit_scale) if unit_scale is not None else None
    else:
        bandpass_power_fraction = 0.0
        rms_uv = 0.0 if unit_scale is not None else None
        notch_rms_uv = 0.0 if unit_scale is not None else None

    low_snr_flag = bool(
        bandpass_power_fraction < SPEC_PARAMS['low_snr_bp_frac']
        or (notch_rms_uv is not None and notch_rms_uv < SPEC_PARAMS['low_snr_rms_uv'])
    )

    epochs = compute_epoch_metrics(
        final_signal,
        effective_bad_mask,
        fs=fs,
        total_sec=total_sec,
        epoch_sec=epoch_sec,
        welch_sec=SPEC_PARAMS['welch_sec'],
        welch_step_sec=SPEC_PARAMS['welch_step_sec'],
        psd_band_hz=SPEC_PARAMS['psd_band_hz'],
    )
    for ep in epochs:
        ep['rms_pct'] = None
        ep['mdf_pct'] = None
        ep['mnf_pct'] = None
        ep['rms_log2'] = None

    scale_factor = float(SPEC_PARAMS['epoch_sec_primary']) / float(epoch_sec)
    min_valid = int(round(SPEC_PARAMS['min_valid_epochs_10s'] * scale_factor))
    min_end = int(round(SPEC_PARAMS['min_end_epochs_10s'] * scale_factor))

    valid_epochs = [ep for ep in epochs if ep['valid_epoch']]
    start_epochs = [ep for ep in valid_epochs if ep['t_stop_s'] <= 30.0 + 1e-6]
    end_epochs = [ep for ep in valid_epochs if ep['t_start_s'] >= total_sec - 30.0 - 1e-6]

    base_out: dict[str, Any] = dict(
        status='REJECTED',
        reason=None,
        system=system,
        fs=float(fs),
        unit=unit,
        apply_notch=bool(apply_notch),
        epoch_sec=float(epoch_sec),
        total_sec=float(total_sec),
        n_samples=int(arr.size),
        raw_bad_fraction=mask_info['raw_bad_fraction'],
        guarded_bad_fraction=mask_info['guarded_bad_fraction'],
        short_span_fraction=float(np.mean(short_span_mask)),
        effective_bad_fraction=float(np.mean(effective_bad_mask)),
        n_raw_bad_runs=mask_info['n_raw_bad_runs'],
        max_raw_bad_run_ms=mask_info['max_raw_bad_run_ms'],
        bandpass_power_fraction=bandpass_power_fraction,
        rms_uv=rms_uv,
        notch_rms_uv=notch_rms_uv,
        low_snr_flag=low_snr_flag,
        n_epochs=len(epochs),
        n_valid_epochs=len(valid_epochs),
        n_start_valid_epochs=len(start_epochs),
        n_end_valid_epochs=len(end_epochs),
        rms_0=None,
        mdf_0=None,
        mnf_0=None,
        slope_rms_pct_min=None,
        slope_mdf_pct_min=None,
        slope_mnf_pct_min=None,
        slope_mdf_hz_min=None,
        slope_mnf_hz_min=None,
        slope_rms_log2_min=None,
        theilsen_rms_pct_min=None,
        theilsen_mdf_pct_min=None,
        theilsen_mnf_pct_min=None,
        jasa_quadrant=None,
        jasa_fatigue_index=None,
        epochs=epochs,
    )

    if (
        mask_info['raw_bad_fraction'] >= SPEC_PARAMS['max_raw_bad_frac']
        or len(valid_epochs) < min_valid
        or len(start_epochs) < min_end
        or len(end_epochs) < min_end
    ):
        base_out['reason'] = 'INSUFFICIENT_CLEAN_SUPPORT'
        return base_out

    rms_0 = float(np.median([ep['rms'] for ep in start_epochs]))
    mdf_0 = float(np.median([ep['mdf_hz'] for ep in start_epochs]))
    mnf_0 = float(np.median([ep['mnf_hz'] for ep in start_epochs]))
    if (
        not np.isfinite(rms_0)
        or not np.isfinite(mdf_0)
        or not np.isfinite(mnf_0)
        or rms_0 <= 0.0
        or mdf_0 <= 0.0
        or mnf_0 <= 0.0
    ):
        base_out['reason'] = 'INVALID_BASELINE'
        return base_out

    for ep in valid_epochs:
        ep['rms_pct'] = float(100.0 * (ep['rms'] - rms_0) / rms_0)
        ep['mdf_pct'] = float(100.0 * (ep['mdf_hz'] - mdf_0) / mdf_0)
        ep['mnf_pct'] = float(100.0 * (ep['mnf_hz'] - mnf_0) / mnf_0)
        ep['rms_log2'] = float(math.log2(ep['rms'] / rms_0)) if ep['rms'] > 0.0 else None

    t = np.array([ep['t_mid_min'] for ep in valid_epochs], dtype=np.float64)
    y_rms_pct = np.array([ep['rms_pct'] for ep in valid_epochs], dtype=np.float64)
    y_mdf_pct = np.array([ep['mdf_pct'] for ep in valid_epochs], dtype=np.float64)
    y_mnf_pct = np.array([ep['mnf_pct'] for ep in valid_epochs], dtype=np.float64)
    y_mdf_hz = np.array([ep['mdf_hz'] for ep in valid_epochs], dtype=np.float64)
    y_mnf_hz = np.array([ep['mnf_hz'] for ep in valid_epochs], dtype=np.float64)

    slope_rms_pct_min, _ = _ols_slope_intercept(t, y_rms_pct)
    slope_mdf_pct_min, _ = _ols_slope_intercept(t, y_mdf_pct)
    slope_mnf_pct_min, _ = _ols_slope_intercept(t, y_mnf_pct)
    slope_mdf_hz_min, _ = _ols_slope_intercept(t, y_mdf_hz)
    slope_mnf_hz_min, _ = _ols_slope_intercept(t, y_mnf_hz)

    if all(ep['rms_log2'] is not None for ep in valid_epochs):
        y_rms_log2 = np.array([ep['rms_log2'] for ep in valid_epochs], dtype=np.float64)
        slope_rms_log2_min: float | None = _ols_slope_intercept(t, y_rms_log2)[0]
    else:
        slope_rms_log2_min = None

    theilsen_rms_pct_min = float(stats.theilslopes(y_rms_pct, t)[0])
    theilsen_mdf_pct_min = float(stats.theilslopes(y_mdf_pct, t)[0])
    theilsen_mnf_pct_min = float(stats.theilslopes(y_mnf_pct, t)[0])

    jasa_quadrant = classify_jasa_quadrant(slope_rms_pct_min, slope_mdf_pct_min)
    jasa_fatigue_index = float(slope_rms_pct_min - slope_mdf_pct_min)

    base_out.update(
        status='VALID',
        reason=None,
        rms_0=rms_0,
        mdf_0=mdf_0,
        mnf_0=mnf_0,
        slope_rms_pct_min=slope_rms_pct_min,
        slope_mdf_pct_min=slope_mdf_pct_min,
        slope_mnf_pct_min=slope_mnf_pct_min,
        slope_mdf_hz_min=slope_mdf_hz_min,
        slope_mnf_hz_min=slope_mnf_hz_min,
        slope_rms_log2_min=slope_rms_log2_min,
        theilsen_rms_pct_min=theilsen_rms_pct_min,
        theilsen_mdf_pct_min=theilsen_mdf_pct_min,
        theilsen_mnf_pct_min=theilsen_mnf_pct_min,
        jasa_quadrant=jasa_quadrant,
        jasa_fatigue_index=jasa_fatigue_index,
    )
    return base_out
