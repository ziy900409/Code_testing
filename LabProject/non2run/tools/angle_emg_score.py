"""Pure auditable joins and compact within-person association calculations."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np
import pandas as pd
from scipy import stats

TASKS = ('GridShot', 'LargeFlick', 'SmallFlick', 'SmallTrack')
CONDITIONS = ('B', 'I', 'DA', 'HS')
KEY = ('subject', 'task', 'condition', 'capture_trial')


def unique_join(left, right, keys):
    """Full outer audit. Ambiguous keys are quarantined on BOTH sides."""
    def key(row):
        value = tuple(row[k] for k in keys)
        if any(v is None or pd.isna(v) for v in value):
            raise ValueError('MISSING_JOIN_KEY')
        normalized=[]
        for field,v in zip(keys,value):
            if field=='capture_trial':
                text=str(v)
                if isinstance(v,bool) or not text.isascii() or not text.isdigit() or int(text)<1:
                    raise ValueError('INVALID_CAPTURE_TRIAL')
                v=int(text)
            normalized.append(v)
        return tuple(normalized)
    a, b = [key(r) for r in left], [key(r) for r in right]
    ca, cb = Counter(a), Counter(b)
    index = {k: r for k, r in zip(b, right)}
    matches, audit = [], []
    for k in sorted(set(a) | set(b)):
        na, nb = ca[k], cb[k]
        status = ('MATCHED' if na == nb == 1 else 'MANY_TO_MANY' if na > 1 and nb > 1
                  else 'ONE_TO_MANY' if nb > 1 else 'MANY_TO_ONE' if na > 1
                  else 'LEFT_ONLY' if na else 'RIGHT_ONLY')
        audit.append(dict(zip(keys, k), left_count=na, right_count=nb, status=status))
    for row, k in zip(left, a):
        if ca[k] == cb[k] == 1:
            matches.append((row, index[k]))
    assert len(matches) <= min(len(left), len(right))
    return matches, audit


def direction(value, higher_is_better):
    """Keep raw score separate; the caller records the chosen sign and formula."""
    if value is None or not np.isfinite(value):
        return np.nan
    return float(value) * (1 if higher_is_better else -1)


def unit_ratio(values, baseline):
    a = np.asarray(values, float)
    if not np.isfinite(baseline) or baseline <= 0 or np.any(~np.isfinite(a)) or np.any(a <= 0):
        raise ValueError('INVALID_POSITIVE_AMPLITUDE_OR_BASELINE')
    return np.log2(a / baseline)


def align_score_grain(features, scores, feature_columns, grain='trial'):
    """Condition scores receive one matched aggregate, never repeated copies."""
    keys = ['subject', 'task', 'condition']
    if grain == 'trial':
        keys.append('capture_trial')
    elif grain != 'condition':
        raise ValueError('UNKNOWN_SCORE_GRAIN')
    f = features.copy()
    if grain == 'condition':
        f = f.dropna(subset=feature_columns).groupby(keys, as_index=False).agg(
            **{c: (c, 'mean') for c in feature_columns},
            recording_ids=('trial', lambda x: '|'.join(sorted(x))),
            contributing_recordings=('trial', 'size'))
    matched, audit = unique_join(f.to_dict('records'), scores.to_dict('records'), keys)
    return pd.DataFrame([{**a, **{k: v for k, v in b.items() if k not in keys}}
                         for a, b in matched]), pd.DataFrame(audit)


def center(frame, columns):
    f = frame.copy().reset_index(drop=True)
    for c in columns:
        f[c+'_mean'] = f.groupby('subject')[c].transform('mean')
        f[c+'_W'] = f[c] - f[c+'_mean']
    return f


def prepare_model(frame, outcome, predictors):
    """Only outcome-specific complete cases, with at least two observations/person."""
    f = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=[outcome, *predictors]).copy()
    counts = f.groupby('subject').size()
    f = f[f.subject.isin(counts[counts >= 2].index)].copy()
    return center(f, predictors)


def design_matrix(frame, predictors, adjust=True):
    f = frame.reset_index(drop=True)
    parts = [pd.DataFrame({'intercept': np.ones(len(f))})]
    parts.append(pd.get_dummies(f.subject, prefix='subject', drop_first=True, dtype=float))
    if adjust:
        for condition in CONDITIONS[1:]:
            if condition in set(f.condition):
                parts.append(pd.DataFrame({'condition_'+condition: (f.condition == condition).astype(float)}))
    parts.append(f[[p+'_W' for p in predictors]].astype(float))
    return pd.concat(parts, axis=1)


def cluster_covariance(X, residual, groups):
    """One-way CR1 with explicit finite-N and finite-G corrections."""
    X, residual, groups = np.asarray(X, float), np.asarray(residual, float), np.asarray(groups)
    n, k = X.shape
    levels = np.unique(groups)
    if len(levels) < 2 or n <= k:
        raise ValueError('INVALID_CLUSTER_DF')
    bread = np.linalg.inv(X.T @ X)
    scores = np.stack([X[groups == g].T @ residual[groups == g] for g in levels])
    return (len(levels)/(len(levels)-1) * (n-1)/(n-k)) * bread @ (scores.T @ scores) @ bread


def fit_within(frame, outcome, predictors, family=1, adjust=True, min_people=6):
    f = prepare_model(frame, outcome, predictors)
    n, g = len(f), f.subject.nunique()
    result = dict(status='NOT_ESTIMABLE', n_observations=n, n_subjects=g, outcome=outcome,
                  predictors=list(predictors), family=family, condition_adjusted=adjust,
                  method='Subject fixed intercepts; CR1 covariance; t(G-1)',
                  between_effect='Absorbed by subject intercepts; separate person-mean description')
    if g < min_people or 'B' not in set(f.condition) or f.condition.nunique() < 2:
        result['reason'] = 'INSUFFICIENT_PEOPLE_OR_CONDITIONS'
        return result, pd.DataFrame()
    Xdf = design_matrix(f, predictors, adjust)
    X, y = Xdf.to_numpy(), f[outcome].to_numpy(float)
    k = X.shape[1]
    result.update(design_columns=list(Xdf), rank=int(np.linalg.matrix_rank(X)), parameters=k,
                  residual_df=n-k, clusters_df=g-1)
    if result['rank'] != k or n <= k:
        result['reason'] = 'RANK_OR_RESIDUAL_DF_FAILURE'
        return result, pd.DataFrame()
    scale = np.linalg.norm(X, axis=0)
    condition_number = float(np.linalg.cond(X/scale))
    result['scaled_design_condition_number'] = condition_number
    diagnostics = f.copy()
    vifs, ranges = {}, {}
    for p in predictors:
        name = p+'_W'; idx = list(Xdf).index(name)
        rest = np.delete(X, idx, axis=1)
        x = X[:, idx]
        residual_x = x - rest @ np.linalg.lstsq(rest, x, rcond=None)[0]
        ss = float(x @ x); partial_ss = float(residual_x @ residual_x)
        vifs[p] = ss/partial_ss if partial_ss > 1e-20 else math.inf
        ranges[p] = dict(raw_min=float(f[p].min()), raw_max=float(f[p].max()),
                         within_sd=float(np.std(x, ddof=1)), partial_sd=float(np.std(residual_x, ddof=1)),
                         partial_min=float(residual_x.min()), partial_max=float(residual_x.max()),
                         nuisance_explained_fraction=1-partial_ss/ss if ss > 0 else None)
        diagnostics[p+'_partial'] = residual_x
        diagnostics[p+'_y_partial'] = y - rest @ np.linalg.lstsq(rest, y, rcond=None)[0]
    result.update(vif={p: v if np.isfinite(v) else None for p, v in vifs.items()}, ranges=ranges)
    if any(v >= 20 for v in vifs.values()) or condition_number >= 1e8:
        result['reason'] = 'HIGH_COLLINEARITY_OR_NO_RESIDUAL_VARIATION'
        return result, diagnostics
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fitted = X @ beta; residual = y-fitted
    cov = cluster_covariance(X, residual, f.subject.to_numpy())
    if not np.isfinite(cov).all() or np.any(np.diag(cov) < -1e-10):
        result['reason'] = 'INVALID_CLUSTER_COVARIANCE'
        return result, diagnostics
    se = np.sqrt(np.maximum(0, np.diag(cov)))
    z, zf = stats.t.ppf(.975, g-1), stats.t.ppf(1-.05/(2*family), g-1)
    coefficients = {}
    for i, name in enumerate(Xdf):
        pvalue = float(2*stats.t.sf(abs(beta[i]/se[i]), g-1)) if se[i] > 0 else None
        coefficients[name] = dict(estimate=float(beta[i]), se=float(se[i]),
            ci_low=float(beta[i]-z*se[i]), ci_high=float(beta[i]+z*se[i]),
            simultaneous_ci_low=float(beta[i]-zf*se[i]), simultaneous_ci_high=float(beta[i]+zf*se[i]),
            p=pvalue, p_bonferroni=min(1., pvalue*family) if pvalue is not None else None)
    leverage = np.sum((X @ np.linalg.inv(X.T @ X))*X, axis=1)
    diagnostics['fitted'] = fitted; diagnostics['residual'] = residual; diagnostics['leverage'] = leverage
    result.update(status='EXPLORATORY_CR1_T', coefficients=coefficients, covariance=cov.tolist(),
        residual_sse=float(residual @ residual), residual_skew=float(stats.skew(residual)),
        max_leverage=float(leverage.max()), warnings=['Small-cluster CR1 intervals are approximate'])
    return result, diagnostics


def condition_aggregate(frame, columns):
    """Same complete recording set for every variable in each condition cell."""
    f = frame.dropna(subset=columns)
    keys = ['subject', 'system', 'task', 'condition']
    if 'muscle' in f:
        keys.append('muscle')
    return f.groupby(keys, as_index=False).agg(**{c: (c, 'mean') for c in columns},
        trial=('trial', lambda s: '|'.join(sorted(s))), contributing_recordings=('trial', 'size'))


def between_description(frame, outcome, predictor):
    """Person is the unit. This is a separate, descriptive estimand."""
    f = prepare_model(frame, outcome, [predictor])
    cells = f.groupby(['subject', 'system'], as_index=False).agg(
        predictor_mean=(predictor, 'mean'), outcome_mean=(outcome, 'mean'), observations=(outcome, 'size'))
    result = dict(status='DESCRIPTIVE_ONLY', n_subjects=len(cells),
                  interpretation='Between people; not the within-person effect; instrument and batch remain confounded')
    if len(cells) >= 6:
        X = np.column_stack([np.ones(len(cells)), cells.predictor_mean.to_numpy(),
                            *[(cells.system == s).to_numpy(float) for s in sorted(cells.system.unique())[1:]]])
        y = cells.outcome_mean.to_numpy(); k = X.shape[1]
        if np.linalg.matrix_rank(X) == k and len(y) > k:
            b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y-X@b
            se = np.sqrt(np.diag(np.linalg.inv(X.T@X))*float(r@r)/(len(y)-k))
            half = stats.t.ppf(.975, len(y)-k)*se[1]
            result.update(beta=float(b[1]), ci_low=float(b[1]-half), ci_high=float(b[1]+half),
                          interval='OLS t(Npeople-K), exploratory descriptive; no multiplicity claim')
    return result, cells
