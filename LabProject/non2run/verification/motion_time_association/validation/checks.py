"""Independent numerical acceptance checks. Adapter contract is documented in SPEC.md."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster

try:
    from .inputs import model_case, gate_cases
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent))
    from inputs import model_case, gate_cases


def independent_design(frame, metric, adjusted=True):
    # Deliberately do not use production centering, design, or fit helpers.
    people = sorted(set(frame.subject))
    x = frame[metric].to_numpy(float).copy()
    for subject in people:
        ix = frame.subject.to_numpy() == subject
        x[ix] -= np.mean(x[ix])
    arrays = [np.ones(len(frame))]
    names = ['intercept']
    for subject in people[1:]:
        arrays.append((frame.subject == subject).to_numpy(float))
        names.append('subject_'+subject)
    if adjusted:
        for c in ('I', 'DA', 'HS'):
            if c in set(frame.condition):
                arrays.append((frame.condition == c).to_numpy(float))
                names.append('condition_'+c)
    arrays.append(x)
    names.append(metric+'_W')
    return np.column_stack(arrays), names


def check_numerics(fit):
    metric = 'moving_speed_median'
    analytic = model_case()
    model, _, included = fit(analytic, 'Score', metric, family=96)
    coef = model['coefficients'][metric+'_W']
    np.testing.assert_allclose(coef['estimate'], 2., rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(model['partial_r'], np.sqrt(4/7), rtol=1e-9, atol=1e-9)
    assert analytic.groupby('subject')[['Score', metric]].mean().corr().iloc[0, 1] < -.99
    assert len(included) == 72 and model['n_subjects'] == 6
    unadjusted, _, _ = fit(analytic, 'Score', metric, family=96, adjust=False)
    np.testing.assert_allclose(unadjusted['coefficients'][metric+'_W']['estimate'], 241/143,
                               rtol=1e-9, atol=1e-9)
    yield 'hand_slope_partial_r_and_condition_confounding'

    for multiplier in (1., 1000., 100000.):
        frame = model_case(varying_slopes=True)
        frame['Score'] *= multiplier
        model, diagnostic, included = fit(frame, 'Score', metric, family=96)
        design, names = independent_design(included, metric)
        oracle = sm.OLS(included.Score.to_numpy(float), design).fit()
        covariance = cov_cluster(oracle, included.subject.to_numpy(), use_correction=True)
        assert model['design_columns'] == names
        np.testing.assert_allclose([model['coefficients'][name]['estimate'] for name in names],
                                   oracle.params, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(model['covariance'], covariance, rtol=1e-9, atol=1e-8)
        se = np.sqrt(max(0., covariance[-1, -1]))
        coefficient = model['coefficients'][metric+'_W']
        p = 2*stats.t.sf(abs(oracle.params[-1]/se), 5)
        np.testing.assert_allclose(coefficient['p'], p, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(coefficient['p_bonferroni'], min(1., p*96), rtol=1e-9, atol=1e-12)
        half = stats.t.ppf(1-.05/(2*96), 5)*se
        np.testing.assert_allclose([coefficient['simultaneous_ci_low'], coefficient['simultaneous_ci_high']],
                                   oracle.params[-1]+np.array([-half, half]), rtol=1e-9, atol=1e-9)
        nuisance = design[:, :-1]
        x = design[:, -1]-nuisance@np.linalg.pinv(nuisance)@design[:, -1]
        y = included.Score.to_numpy(float)-nuisance@np.linalg.pinv(nuisance)@included.Score.to_numpy(float)
        r = (x@y)/np.sqrt((x@x)*(y@y))
        np.testing.assert_allclose(model['partial_r'], r, rtol=1e-9, atol=1e-9)
        assert model['clusters_df'] == 5 and model['family'] == 96
        assert model['method_judge'] == 'PROVISIONAL'
        yield f'independent_statsmodels_full_CR1_t_Bonferroni_scale_{multiplier:g}'

    for name, frame in gate_cases().items():
        result, _, _ = fit(frame, 'Score', metric, family=96)
        assert result['status'] == 'NOT_ESTIMABLE', (name, result)
        assert result['family'] == 96 and not result.get('coefficients')
        yield 'nonestimable_'+name


def main(module_name):
    adapter = importlib.import_module(module_name)
    failures, errors, passed = [], [], []
    # Separate assertions, runtime errors and exit status; a crash is not a mutant kill.
    try:
        for name in check_numerics(adapter.fit_model):
            passed.append(name)
            print('PASS '+name)
    except AssertionError as exc:
        failures.append(str(exc))
    except Exception as exc:
        errors.append(type(exc).__name__+': '+str(exc))
    result = dict(passed=passed, assertion_failures=failures, errors=errors,
                  exit_code=1 if failures or errors else 0)
    print(json.dumps(result, ensure_ascii=False))
    return result['exit_code']


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
