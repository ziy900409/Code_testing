"""Synthetic/diagnostic arithmetic, never a formal MVC-reference approval."""
import numpy as np
from scientific_contracts import finite_array


def diagnostic_percent(data, denominators, channels, denominator_channels):
    data, denominators = finite_array(data, 2), finite_array(denominators, 1)
    channels, denominator_channels = list(channels), list(denominator_channels)
    if any(not isinstance(c, str) or not c for c in channels + denominator_channels):
        raise ValueError('Explicit exact channel names required.')
    if len(channels) != data.shape[1] or len(denominator_channels) != len(denominators):
        raise ValueError('Channel shapes disagree.')
    if len(set(channels)) != len(channels) or len(set(denominator_channels)) != len(denominator_channels):
        raise ValueError('Duplicate channels.')
    if set(channels) != set(denominator_channels) or np.any(denominators <= 0):
        raise ValueError('Invalid or unmatched denominators.')
    aligned = np.array([denominators[denominator_channels.index(c)] for c in channels])
    values = np.abs(data) / aligned * 100
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite diagnostic percentage.')
    return dict(values=values, channels=channels, formal_usable=False, diagnostic_only=True)
