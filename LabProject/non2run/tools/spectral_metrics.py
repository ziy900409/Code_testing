"""Explicit spectral-mass median options and slope axis; no historical IO."""
import numpy as np
from scipy.stats import linregress
from scientific_contracts import finite_array, positive


def spectral_median(data, fs, weighting, grid):
    data, fs = finite_array(data, 1), positive(fs)
    if len(data) < 4 or weighting not in {'amplitude', 'power'} or grid not in {'fft', 'candidate'}:
        raise ValueError('Explicit spectrum definition and sufficient samples required.')
    if grid == 'candidate':
        count = 2 ** (len(data).bit_length() - 1) // 2
        magnitude = np.abs(np.fft.fft(data)[:count])
        frequencies = np.linspace(0, np.ceil(fs / 2), count)
    else:
        magnitude = np.abs(np.fft.rfft(data))
        frequencies = np.fft.rfftfreq(len(data), d=1 / fs)
    mass = magnitude if weighting == 'amplitude' else magnitude ** 2
    total = np.sum(mass)
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Undefined spectral median for zero/nonfinite energy.')
    index = np.searchsorted(np.cumsum(mass), total / 2, side='left')
    return float(frequencies[index])


def linear_slope(x, y):
    x, y = finite_array(x, 1), finite_array(y, 1)
    if x.shape != y.shape or len(x) < 2 or np.ptp(x) <= 0:
        raise ValueError('Slope requires matched nonconstant explicit abscissa.')
    slope = float(linregress(x, y).slope)
    if not np.isfinite(slope):
        raise ValueError('Nonfinite slope.')
    return slope
