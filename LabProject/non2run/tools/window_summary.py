"""Explicit reductions; callers own units, grouping design and window selection."""
import numpy as np
from scientific_contracts import finite_array, positive


def describe(data):
    data = finite_array(data, 2)
    return dict(mean=np.mean(data, axis=0), min=np.min(data, axis=0),
                max=np.max(data, axis=0), std=np.std(data, axis=0, ddof=0))


def block_means(data, fs, seconds, tail):
    data, fs, seconds = finite_array(data, 2), positive(fs), positive(seconds)
    width = int(fs * seconds)
    if tail not in {'reject', 'discard'} or width < 1 or len(data) < width:
        raise ValueError('No complete block or missing explicit tail policy.')
    discarded = len(data) % width
    if tail == 'reject' and discarded:
        raise ValueError('Incomplete tail block.')
    starts = np.arange(0, len(data) - width + 1, width, dtype=int)
    values = np.stack([np.mean(data[i:i + width], axis=0) for i in starts])
    return dict(values=values, starts=starts, discarded=discarded, width=width)


def event_summary(means, maxima):
    means, maxima = finite_array(means, 2), finite_array(maxima, 2)
    if means.shape != maxima.shape or np.any(means > maxima):
        raise ValueError('Inconsistent complete event summaries.')
    return dict(mean=np.mean(means, axis=0), max=np.max(maxima, axis=0))


def group_means(values, keys):
    values, keys = finite_array(values, 2), list(keys)
    if len(keys) != len(values) or any(not isinstance(k, str) or not k for k in keys):
        raise ValueError('Explicit group keys required for every row.')
    groups = list(dict.fromkeys(keys))
    result = np.stack([np.mean(values[[k == g for k in keys]], axis=0) for g in groups])
    counts = np.array([keys.count(g) for g in groups])
    return dict(keys=groups, values=result, counts=counts)
