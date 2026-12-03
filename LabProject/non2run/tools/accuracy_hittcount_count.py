"""Prespecified count-mean sensitivity: Poisson pseudo-likelihood with person FE."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from angle_emg_score import prepare_model, design_matrix, fit_within


def poisson_sensitivity(frame, endpoint, predictors, family):
    gate, _ = fit_within(frame, endpoint, predictors, family)
    result = dict(status='NOT_ESTIMABLE', method='Poisson log-mean QMLE; subject FE; CR1/t(G-1); no offset',
                  n_subjects=gate['n_subjects'], n_observations=gate['n_observations'])
    if gate['status'] != 'EXPLORATORY_CR1_T':
        result['reason'] = gate['reason']; return result
    f = prepare_model(frame, endpoint, predictors)
    y = f[endpoint].to_numpy(float)
    if np.any(y < 0) or np.any(y != np.floor(y)) or (f.groupby('subject')[endpoint].sum() <= 0).any():
        result['reason'] = 'INVALID_COUNT_OR_ZERO_PERSON_TOTAL'; return result
    Xdf = design_matrix(f, predictors); X = Xdf.to_numpy(); n,k = X.shape; g = f.subject.nunique()
    fitted = sm.GLM(y, X, family=sm.families.Poisson()).fit(maxiter=200,tol=1e-10)
    if not fitted.converged:
        result['reason'] = 'GLM_DID_NOT_CONVERGE'; return result
    mu = np.asarray(fitted.mu); residual = y-mu
    bread = np.linalg.inv(X.T @ (mu[:,None]*X))
    scores = np.stack([X[f.subject.to_numpy()==s].T @ residual[f.subject.to_numpy()==s] for s in sorted(f.subject.unique())])
    cov = g/(g-1)*(n-1)/(n-k)*bread @ (scores.T@scores) @ bread
    if not np.isfinite(cov).all() or np.any(np.diag(cov)<-1e-10):
        result['reason']='INVALID_COUNT_CLUSTER_COVARIANCE';return result
    if np.max(np.abs(X.T@residual))>1e-5*(1+np.sum(y)):
        result['reason']='COUNT_SCORE_EQUATIONS_NOT_SOLVED';return result
    se = np.sqrt(np.maximum(0,np.diag(cov))); coefficients={}
    z = stats.t.ppf(.975,g-1)
    for i,c in enumerate(Xdf):
        lo,hi = fitted.params[i]-z*se[i],fitted.params[i]+z*se[i]
        coefficients[c] = dict(estimate=float(fitted.params[i]),se=float(se[i]),ci_low=float(lo),ci_high=float(hi),
                              count_ratio=float(np.exp(fitted.params[i])),ratio_ci_low=float(np.exp(lo)),ratio_ci_high=float(np.exp(hi)))
    result.update(status='EXPLORATORY_PPML_CR1_T',converged=True,coefficients=coefficients,covariance=cov.tolist(),
                  pearson_dispersion=float(np.sum(residual**2/mu)/(n-k)),score_max=float(np.max(np.abs(X.T@residual))),
                  interpretation='Ratio of recorded kill-count conditional means; NOT hit rate, not exposure-adjusted',
                  family=family,secondary_sensitivity_only=True)
    return result
