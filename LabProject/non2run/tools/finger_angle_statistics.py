"""Prespecified within/between random-intercept models, with explicit failure states."""
from collections import Counter
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.mixed_linear_model import MixedLM

from dispersion_statistics import condition_anova
from reproduction_io import ReproductionError

CONDITIONS = ('I','B','HS','DA')
ENDPOINTS = ('mean_angle','sd_angle','Score','accuracy','hitcount','heading_area')


def aggregate_pairs(rows, expected):
    ids = [r['trial'] for r in rows]
    if len(set(expected)) != len(expected) or Counter(ids) != Counter(expected):
        raise ReproductionError('INCOMPLETE_OR_DUPLICATE_PAIRED_TRIALS')
    frame = pd.DataFrame(rows)
    required = ['mean_angle','sd_angle','Score']
    if not len(frame) or not np.isfinite(frame[required].to_numpy(dtype=float)).all():
        raise ReproductionError('NONFINITE_PAIRED_ENDPOINT')
    result = []
    for (subject,condition), group in frame.groupby(['subject','condition'],sort=True):
        row = dict(subject=subject,condition=condition,n_trials=len(group),trials=sorted(group.trial.tolist()))
        for endpoint in ENDPOINTS:
            if endpoint not in group:
                continue
            vals = group[endpoint].to_numpy(dtype=float)
            # Endpoint-specific missingness is reported, never pandas skipna.
            row[endpoint] = float(np.mean(vals)) if np.isfinite(vals).all() else None
        result.append(row)
    return result


def decompose(table):
    frame = pd.DataFrame(table).copy().sort_values(['subject','condition']).reset_index(drop=True)
    if frame.duplicated(['subject','condition']).any() or frame.subject.nunique() < 3:
        raise ReproductionError('INVALID_SUBJECT_CONDITION_TABLE')
    if any(set(g.condition) != set(CONDITIONS) or len(g) != 4 for _,g in frame.groupby('subject')):
        raise ReproductionError('INCOMPLETE_FOUR_CONDITION_SUBJECT')
    if not np.isfinite(frame.mean_angle.to_numpy(dtype=float)).all():
        raise ReproductionError('NONFINITE_ANGLE_PREDICTOR')
    individual_mean = frame.groupby('subject').mean_angle.transform('mean')
    frame['theta_W'] = frame.mean_angle-individual_mean
    frame['theta_B'] = individual_mean-individual_mean.groupby(frame.subject).first().mean()
    return frame


def fit_association(table, outcome, adjusted=False, maxiter=2000):
    result = dict(status='FAILED',outcome=outcome,adjusted=adjusted, estimator='REML',optimizer='bfgs',
                  ci_method='two-sided normal Wald', coefficients={},warnings=[])
    try:
        frame = decompose(table)
        y = frame[outcome].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ReproductionError('NONFINITE_MODEL_ENDPOINT')
        design = pd.DataFrame(dict(Intercept=np.ones(len(frame)),theta_W=frame.theta_W,theta_B=frame.theta_B))
        if adjusted:
            for c in CONDITIONS[1:]:
                design['condition_'+c] = (frame.condition==c).astype(float)
        x = design.to_numpy(dtype=float)
        if np.linalg.matrix_rank(x) != x.shape[1] or np.sum(frame.theta_W.to_numpy()**2) <= np.finfo(float).eps:
            raise ReproductionError('MODEL_NOT_IDENTIFIABLE')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = MixedLM(y,design,groups=frame.subject.to_numpy(),missing='raise')
            fit = model.fit(reml=True,method='bfgs',maxiter=maxiter,gtol=1e-8,disp=False,full_output=True)
        result['warnings'] = [str(w.message) for w in caught]
        result['converged'] = bool(fit.converged)
        result['optimizer_history'] = [{k:(v.tolist() if isinstance(v,np.ndarray) else v)
                                       for k,v in h.items() if k != 'allvecs'} for h in fit.hist]
        if not fit.converged:
            raise ReproductionError('MODEL_DID_NOT_CONVERGE')
        covariance = np.asarray(fit.cov_params())[:x.shape[1],:x.shape[1]]
        information = -model.hessian(fit.params_object)[0]
        if (not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance).min() <= 0
                or not np.isfinite(information).all() or np.linalg.eigvalsh(information).min() <= 0):
            raise ReproductionError('NONPOSITIVE_OR_SINGULAR_INFORMATION')
        parameters = np.asarray(fit.fe_params)
        if not np.isfinite(parameters).all() or not np.isfinite(fit.scale) or fit.scale <= 0:
            raise ReproductionError('NONFINITE_MODEL_ESTIMATE')
        se = np.sqrt(np.diag(covariance))
        for name,b,s in zip(design.columns,parameters,se):
            result['coefficients'][name] = dict(estimate=float(b),se=float(s),
                ci95=[float(b-stats.norm.ppf(.975)*s),float(b+stats.norm.ppf(.975)*s)],
                p=float(2*stats.norm.sf(abs(b/s))))
        ratio = float(np.asarray(fit.cov_re)[0,0]/fit.scale)
        residuals = np.asarray(fit.resid)
        fitted = np.asarray(fit.fittedvalues)
        result.update(status='BOUNDARY' if ratio <= 1e-8 else 'SUCCESS',n_subjects=frame.subject.nunique(),
            n_cells=len(frame),subjects=sorted(frame.subject.unique()),
            included_cells=frame[['subject','condition']].to_dict('records'),
            random_intercept_variance=float(np.asarray(fit.cov_re)[0,0]),residual_variance=float(fit.scale),
            variance_ratio=ratio,design_columns=list(design.columns),design=x.tolist(),response=y.tolist(),
            covariance=covariance.tolist(),fitted=fitted.tolist(),residuals=residuals.tolist(),
            condition_number=float(np.linalg.cond(x)),information_min_eigenvalue=float(np.linalg.eigvalsh(information).min()),
            residual_shapiro=dict(W=float(stats.shapiro(residuals).statistic),p=float(stats.shapiro(residuals).pvalue)),
            residual_groups=[dict(subject=s,mean=float(residuals[g.index].mean()),sd=float(residuals[g.index].std(ddof=0)),
                      angle_range=float(np.ptp(g.mean_angle))) for s,g in frame.groupby('subject')])
    except Exception as exc:
        result.update(status='FAILED',reason=getattr(exc,'code','MODEL_EXCEPTION'),exception_type=type(exc).__name__)
        # The runner persists real exception details only inside the research archive.
        import traceback
        result['detail'] = traceback.format_exc()
    return result


def secondary_conditions(table):
    frame = decompose(table)
    matrix = frame.pivot(index='subject',columns='condition',values='mean_angle').loc[:,list(CONDITIONS)].to_numpy()
    anova = condition_anova(matrix,CONDITIONS,'auto')
    contrasts = []
    for a,b in combinations(range(4),2):
        d = matrix[:,a]-matrix[:,b]
        mean, sd = float(d.mean()), float(d.std(ddof=1))
        se = sd/np.sqrt(len(d))
        test = stats.ttest_rel(matrix[:,a],matrix[:,b])
        margin = stats.t.ppf(1-.05/12,len(d)-1)*se
        contrasts.append(dict(A=CONDITIONS[a],B=CONDITIONS[b],difference=mean,
            simultaneous_ci=[float(mean-margin),float(mean+margin)],t=float(test.statistic),
            p=float(test.pvalue),p_bonf=float(min(1,6*test.pvalue)),dz=mean/sd if sd>0 else None))
    return dict(anova=anova,contrasts=contrasts,subjects=sorted(frame.subject.unique()))
