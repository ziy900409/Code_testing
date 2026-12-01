"""Per-channel windows in supplied synchronized seconds; no resampling or padding."""
import numpy as np
from scientific_contracts import finite_array, positive


def peak_windows(data, times, peak_times, before, after, fs, grid_tolerance):
    data, times, peak_times = [finite_array(v, 1) for v in (data, times, peak_times)]
    fs, after = positive(fs), positive(after)
    if isinstance(before, (bool, np.bool_)) or not np.isfinite(before) or before < 0:
        raise ValueError('Before duration must be nonnegative.')
    if isinstance(grid_tolerance, (bool, np.bool_)) or not np.isfinite(grid_tolerance) or not 0 <= grid_tolerance < .5:
        raise ValueError('Explicit sample-grid tolerance required.')
    if data.shape != times.shape or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid channel time axis.')
    if np.any(np.abs(np.diff(times) * fs - 1) > grid_tolerance):
        raise ValueError('Nonuniform or unsupported channel clock.')
    bounds = np.column_stack([peak_times - before, peak_times + after])
    if np.any(bounds[:, 0] < times[0]) or np.any(bounds[:, 1] > times[-1] + 1 / fs):
        raise ValueError('Incomplete peak-window support.')
    indices = np.searchsorted(times, bounds, side='left')
    if np.any(indices[:, 0] >= indices[:, 1]):
        raise ValueError('Empty peak window.')
    mean = np.array([np.mean(data[lo:hi]) for lo, hi in indices])
    maximum = np.array([np.max(data[lo:hi]) for lo, hi in indices])
    return dict(indices=indices, mean=mean, max=maximum, bounds=bounds)
