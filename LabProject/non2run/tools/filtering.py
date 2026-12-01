"""Explicit per-channel Butterworth/SOS computation; no default method parameters."""
import numpy as np
from scipy import signal
from scientific_contracts import finite_array, positive, integer


def butter_sos(fs, order, cutoff, btype):
    fs = positive(fs)
    order = integer(order, minimum=1)
    if btype not in {'lowpass', 'highpass', 'bandpass', 'bandstop'}:
        raise ValueError('Unsupported explicit filter type.')
    cutoff = np.atleast_1d(np.asarray(cutoff, dtype=float))
    count = 2 if btype in {'bandpass', 'bandstop'} else 1
    if cutoff.shape != (count,) or not np.isfinite(cutoff).all() or np.any(cutoff <= 0) or np.any(cutoff >= fs / 2):
        raise ValueError('Cutoffs must lie strictly inside this channel Nyquist.')
    if count == 2 and cutoff[0] >= cutoff[1]:
        raise ValueError('Cutoffs must increase.')
    sos = signal.butter(order, cutoff if count == 2 else cutoff[0], btype=btype, fs=fs, output='sos')
    return sos


def zero_phase(data, sos, padtype, padlen):
    data = finite_array(data, 1)
    sos = finite_array(sos, 2, last=6)
    padlen = integer(padlen, minimum=0)
    if padtype not in {'odd', 'even', 'constant', None} or (padtype is None and padlen != 0):
        raise ValueError('Padding must be explicit and consistent.')
    if len(data) <= padlen:
        raise ValueError('Insufficient samples for specified padding.')
    if np.any(sos[:, 3] != 1) or np.any(np.abs(np.concatenate([np.roots(row[3:]) for row in sos])) >= 1):
        raise ValueError('Expected stable normalized SOS.')
    output = signal.sosfiltfilt(sos, data, axis=0, padtype=padtype, padlen=padlen)
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite filter output.')
    return output
