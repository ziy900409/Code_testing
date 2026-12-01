"""Fixed-threshold local peaks only; historical adaptive selection remains unresolved."""
import numpy as np
from scipy.signal import find_peaks
from scientific_contracts import finite_array, integer


def local_peaks(data, search, polarity, height):
    data = finite_array(data, 1)
    if len(search) != 2:
        raise ValueError('Expected explicit half-open search interval.')
    lo, hi = [integer(v, minimum=0) for v in search]
    if hi > len(data) or lo >= hi:
        raise ValueError('Search interval outside data.')
    if polarity not in {'positive', 'negative'} or isinstance(height, (bool, np.bool_)) or not np.isfinite(height) or height < 0:
        raise ValueError('Explicit polarity and nonnegative height required.')
    search_data = data[lo:hi] if polarity == 'positive' else -data[lo:hi]
    indices, _ = find_peaks(search_data, height=height)
    return indices + lo
