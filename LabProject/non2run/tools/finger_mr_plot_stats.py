"""Confidence band for a centered fixed slope; never an individual prediction interval."""
import numpy as np
from scipy.stats import norm


def effect_band(x,beta,se,family=1):
    x=np.asarray(x,dtype=float)
    if (x.ndim!=1 or not np.isfinite(x).all() or not np.isfinite([beta,se]).all() or se<0
            or type(family) is not int or family<1):
        raise ValueError('Invalid slope-band contract.')
    z=norm.ppf(1-.05/(2*family))
    if not np.isfinite(z):raise ValueError('Nonfinite confidence quantile.')
    prediction=beta*x
    half=z*se*np.abs(x)
    return dict(estimate=prediction,lower=prediction-half,upper=prediction+half,
                interval='centered slope confidence band',family=family)
