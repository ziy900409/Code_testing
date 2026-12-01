"""EMG elementary reductions only; preprocessing order belongs to explicit caller."""
import numpy as np
from scientific_contracts import finite_array, positive


def rectify(data):
    return np.abs(finite_array(data, 2))


def moving_stats(data, fs, window_seconds, overlap):
    data = finite_array(data, 2)
    fs, window_seconds = positive(fs), positive(window_seconds)
    if isinstance(overlap, (bool, np.bool_)) or not np.isscalar(overlap) or not np.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError('Invalid overlap.')
    width = int(window_seconds * fs)
    step = int(width * (1 - overlap))
    if width <= 0 or step <= 0 or len(data) < width:
        raise ValueError('No complete moving window or zero step.')
    starts = np.arange(0, len(data) - width + 1, step, dtype=int)
    windows = np.stack([data[i:i + width] for i in starts])
    mean = np.mean(windows, axis=1)
    rms = np.sqrt(np.mean(np.square(windows), axis=1))
    if not np.isfinite(rms).all() or not np.isfinite(mean).all():
        raise ValueError('Nonfinite moving statistic.')
    return dict(mean=mean, rms=rms, starts=starts, width=width, step=step,
                discarded=int(len(data) - starts[-1] - width))


def trial_maximum(data):
    return np.max(finite_array(data, 2), axis=0)


def across_trials(maxima):
    return np.max(finite_array(maxima, 2), axis=0)
