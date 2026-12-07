"""Endpoint-independent sets, subject-weighted contrasts and established FE/CR1 models."""
import numpy as np
import pandas as pd
from scipy import stats

from angle_emg_score import (KEY, CONDITIONS, unique_join, align_score_grain,
                            fit_within, design_matrix, center)

TASKS = ('LargeFlick', 'SmallFlick', 'SmallTrack', 'GridShot')
METRICS = ('heading_area', 'mr_angle_sd')
ENDPOINTS = ('Score', 'accuracy', 'hittcount')
FAMILIES = dict(A1=8, A2=12, B1=12, B2=18, B3=24)


def finite_rows(frame, metric):
    f = frame.copy()
    values = pd.to_numeric(f[metric], errors='coerce')
    return f.loc[np.isfinite(values)].assign(**{metric: values[np.isfinite(values)]})


def validate_recordings(frame):
    """Reject malformed identities; return unique rows and quarantine the whole duplicate key."""
    f = frame.copy()
    if not set(KEY).issubset(f.columns) or f[list(KEY[:-1])].isna().any().any():
        raise ValueError('MISSING_RECORDING_KEY')
    if not f.task.isin(TASKS).all() or not f.condition.isin(CONDITIONS).all():
        raise ValueError('UNKNOWN_TASK_OR_CONDITION')
    # unique_join applies the established strict trial-type contract on both sides.
    _, audit = unique_join(f.to_dict('records'), [], KEY)
    f['capture_trial'] = f.capture_trial.map(int)
    duplicate = f.duplicated(list(KEY), keep=False)
    if 'system' in f:
        if (f.groupby('subject').system.nunique() != 1).any():
            raise ValueError('SUBJECT_CROSSES_INSTRUMENTS')
    return f.loc[~duplicate].copy(), pd.DataFrame(audit)


def align_metric_score(features, scores, metric, outcome):
    """One metric at a time; a condition score receives one aggregate of valid motion."""
    grains = set(scores.score_grain)
    if len(grains) != 1 or not grains.issubset({'recording_trial', 'condition'}):
        raise ValueError('MIXED_OR_UNKNOWN_SCORE_GRAIN')
    grain = 'trial' if grains == {'recording_trial'} else 'condition'
    f = finite_rows(features, metric)
    s = finite_rows(scores, outcome)
    # Keep only key and endpoint columns to avoid score fields replacing motion lineage.
    keys = list(KEY if grain == 'trial' else KEY[:-1])
    return align_score_grain(f, s[keys + [outcome]], [metric], grain)


def condition_cells(frame, metric):
    if frame.task.nunique() > 1:
        raise ValueError('SINGLE_TASK_REQUIRED')
    if not frame.condition.isin(CONDITIONS).all():
        raise ValueError('UNKNOWN_CONDITION')
    f = finite_rows(frame, metric)
    if f.empty:
        return pd.DataFrame(columns=['subject', 'condition', 'value', 'n_trials', 'trials'])
    return f.groupby(['subject', 'condition'], as_index=False).agg(
        value=(metric, 'mean'), n_trials=(metric, 'size'),
        trials=('capture_trial', lambda s: '|'.join(map(str, sorted(s)))))


def paired_contrast(cells, comparator, family, min_people=6):
    # Historical families remain accepted for explicit replay of older synthetic checks.
    if comparator not in CONDITIONS[1:] or family not in (9, 12, 18, 24):
        raise ValueError('INVALID_FIXED_CONTRAST_FAMILY')
    if cells.duplicated(['subject', 'condition']).any():
        raise ValueError('DUPLICATE_CONDITION_CELL')
    b = cells[cells.condition == 'B'].drop(columns='condition')
    c = cells[cells.condition == comparator].drop(columns='condition')
    pairs = b.merge(c, on='subject', suffixes=('_B', '_C'), validate='one_to_one')
    pairs['difference'] = pairs.value_B - pairs.value_C
    n = len(pairs)
    result = dict(status='DESCRIPTIVE_ONLY', comparator=comparator, direction='B-C',
                  n_pairs=n, family=family, df=n-1 if n else None,
                  noninferiority_status='NOT_ASSESSED_NO_MARGIN',
                  mean_difference=float(pairs.difference.mean()) if n else None,
                  median_difference=float(pairs.difference.median()) if n else None)
    if n < min_people:
        result['reason'] = 'FEWER_THAN_SIX_PAIRS' if n else 'NO_VALID_PAIRS'
        return result, pairs
    differences = pairs.difference.to_numpy(float)
    sd = float(np.std(differences, ddof=1))
    se = sd / np.sqrt(n)
    result.update(sd_difference=sd, se=se)
    if se == 0:
        result['reason'] = 'DEGENERATE_DIFFERENCES'
        return result, pairs
    estimate = result['mean_difference']
    t = estimate/se
    p = float(2*stats.t.sf(abs(t), n-1))
    half = stats.t.ppf(.975, n-1)*se
    simultaneous_half = stats.t.ppf(1-.05/(2*family), n-1)*se
    result.update(status='ESTIMATED', t=float(t), p=p, p_bonferroni=min(1., p*family),
                  ci_low=float(estimate-half), ci_high=float(estimate+half),
                  simultaneous_ci_low=float(estimate-simultaneous_half),
                  simultaneous_ci_high=float(estimate+simultaneous_half))
    return result, pairs


def association_set(frame, outcome, metric):
    f = finite_rows(finite_rows(frame, outcome), metric)
    groups = f.groupby('subject').condition.agg(list)
    keep = {s for s, cs in groups.items() if len(cs) >= 2 and 'B' in cs and any(c != 'B' for c in cs)}
    return f[f.subject.isin(keep)].copy().reset_index(drop=True)


def svd_cluster_estimate(X, y, groups, family):
    """The same FE/CR1 estimand, using one SVD solution for coefficients and residuals."""
    # Fix the evaluation layout as well as the solver: BLAS summation order affects
    # nearly-zero nuisance covariance entries when an endpoint has large units.
    X, y, groups = np.ascontiguousarray(X, dtype=float), np.asarray(y, float), np.asarray(groups)
    n, k = X.shape
    levels, group_index = np.unique(groups, return_inverse=True)
    if len(levels) < 2 or n <= k or np.linalg.matrix_rank(X) != k:
        raise ValueError('INVALID_CLUSTER_DESIGN')
    inverse = np.linalg.pinv(X)
    beta = inverse @ y
    residual = y-X@beta
    scores = np.stack([np.bincount(group_index, weights=column) for column in (X*residual[:, None]).T], axis=1)
    bread = inverse @ inverse.T
    correction = len(levels)/(len(levels)-1) * (n-1)/(n-k)
    covariance = correction * (bread @ (scores.T @ scores) @ bread.T)
    se = np.sqrt(np.maximum(0, np.diag(covariance)))
    critical = stats.t.ppf(.975, len(levels)-1)
    simultaneous = stats.t.ppf(1-.05/(2*family), len(levels)-1)
    coefficients = []
    for b, s in zip(beta, se):
        p = float(2*stats.t.sf(abs(b/s), len(levels)-1)) if s > 0 else None
        coefficients.append(dict(estimate=float(b), se=float(s), ci_low=float(b-critical*s),
            ci_high=float(b+critical*s), simultaneous_ci_low=float(b-simultaneous*s),
            simultaneous_ci_high=float(b+simultaneous*s), p=p,
            p_bonferroni=min(1., p*family) if p is not None else None))
    return dict(coefficients=coefficients, covariance=covariance, fitted=X@beta,
                residual=residual, leverage=np.sum(X*inverse.T, axis=1))


def fit_association(frame, outcome, metric, adjust=True):
    """Keep the old kernel unchanged, adding this plan's per-person and partial-y gates."""
    if frame.task.nunique() > 1:
        raise ValueError('SINGLE_TASK_REQUIRED')
    family = FAMILIES['A1' if outcome == 'Score' else 'A2']
    f = association_set(frame, outcome, metric)
    model, diagnostic = fit_within(f, outcome, [metric], family, adjust=adjust)
    if model['status'] == 'EXPLORATORY_CR1_T':
        partial_y = diagnostic[metric+'_y_partial'].to_numpy(float)
        scale = max(1., float(np.linalg.norm(diagnostic[outcome])))
        if np.linalg.norm(partial_y) <= 1e-10*scale:
            model.update(status='NOT_ESTIMABLE', reason='NO_ADJUSTED_ENDPOINT_VARIATION')
            model.pop('coefficients', None)
            model.pop('covariance', None)
        else:
            Xdf = design_matrix(diagnostic, [metric], adjust)
            estimate = svd_cluster_estimate(Xdf.to_numpy(), diagnostic[outcome].to_numpy(float),
                                            diagnostic.subject.to_numpy(), family)
            model.update(status='ESTIMATED', coefficients=dict(zip(Xdf.columns, estimate['coefficients'])),
                covariance=estimate['covariance'].tolist(), solver='SVD Moore-Penrose inverse',
                residual_sse=float(estimate['residual'] @ estimate['residual']),
                residual_skew=float(stats.skew(estimate['residual'])), max_leverage=float(estimate['leverage'].max()))
            for name in ('fitted', 'residual', 'leverage'): diagnostic[name] = estimate[name]
    model.update(metric=metric, method_judge='PROVISIONAL',
                 noninferiority_status='NOT_ASSESSED_NO_MARGIN')
    if not diagnostic.empty and 'fitted' in diagnostic:
        model['fitted_outside_observed_range'] = int((
            (diagnostic.fitted < f[outcome].min()) | (diagnostic.fitted > f[outcome].max())).sum())
        if outcome == 'accuracy':
            model['fitted_outside_0_100'] = int(((diagnostic.fitted < 0) | (diagnostic.fitted > 100)).sum())
        elif outcome == 'hittcount':
            model['fitted_negative_counts'] = int((diagnostic.fitted < 0).sum())
    return model, diagnostic, f
