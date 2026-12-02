"""Independent block-GLS and scalar REML profile, without MixedLM."""
import numpy as np
from scipy import optimize, stats


def block_reml(x, y, groups):
    x, y = np.asarray(x,dtype=float), np.asarray(y,dtype=float)
    groups = np.asarray(groups)
    n,p = x.shape
    blocks = [np.flatnonzero(groups==g) for g in sorted(set(groups))]

    def evaluate(rho):
        inverse = np.eye(n)
        determinant = 0.
        for ids in blocks:
            inverse[np.ix_(ids,ids)] -= rho/(1+len(ids)*rho)
            determinant += np.log1p(len(ids)*rho)
        gram = x.T@inverse@x
        beta = np.linalg.solve(gram,x.T@inverse@y)
        e = y-x@beta
        sigma2 = float(e@inverse@e/(n-p))
        objective = (n-p)*np.log(sigma2)+determinant+np.linalg.slogdet(gram)[1]
        covariance = sigma2*np.linalg.inv(gram)
        return objective,beta,sigma2,covariance

    fit = optimize.minimize_scalar(lambda z:evaluate(np.exp(z))[0],bounds=(-25,25),method='bounded',options={'xatol':1e-10})
    if not fit.success:
        raise AssertionError('Scalar REML oracle failed.')
    rho = float(np.exp(fit.x))
    if evaluate(0)[0] < evaluate(rho)[0]:
        rho = 0.
    _,beta,sigma2,covariance = evaluate(rho)
    se = np.sqrt(np.diag(covariance))
    ci = np.column_stack((beta-stats.norm.ppf(.975)*se,beta+stats.norm.ppf(.975)*se))
    return dict(beta=beta,covariance=covariance,sigma2=sigma2,rho=rho,ci=ci)
