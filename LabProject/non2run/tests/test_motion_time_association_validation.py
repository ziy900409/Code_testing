"""Independent known answers, not implementation-mirroring tests."""
from pathlib import Path
import sys
import unittest

import numpy as np

VALIDATION = Path(__file__).parents[1]/'verification'/'motion_time_association'/'validation'
sys.path.insert(0, str(VALIDATION.parents[2]))
sys.path.insert(0, str(VALIDATION.parents[2]/'tools'))
from verification.motion_time_association.validation.inputs import model_case
from verification.motion_time_association.validation.checks import check_numerics
from verification.motion_time_association.validation.cohort_checks import check_cohorts, check_normalize
from verification.motion_time_association.validation.io_checks import check_io
from verification.motion_time_association.validation.validator_checks import check_validator, check_artifacts
from motion_time_association_validate import endpoint_oracle, pairing_oracle, model_oracle, normalization_oracle


def test_numeric_known_answers():
    from motion_time_association_models import fit_model
    assert len(list(check_numerics(fit_model))) == 9


def test_cohort_known_answers():
    from motion_time_association_models import prepare_cohorts
    assert len(list(check_cohorts(prepare_cohorts))) == 9


def test_normalization_known_answers():
    from motion_time_association_sources import normalize_rows
    assert len(list(check_normalize(normalize_rows))) == 4


def test_literal_formula_range_and_missing_independently():
    assert endpoint_oracle({'value': '=1+2', 'cache': 3., 'type': 'f'}, 'Score') == (None, 'MISSING_OR_NONNUMERIC')
    assert endpoint_oracle({'value': True, 'type': 'b'}, 'Score') == (None, 'MISSING_OR_NONNUMERIC')
    assert endpoint_oracle(None, 'hittcount') == (None, 'NOT_AVAILABLE_COLUMN')
    assert endpoint_oracle({'value': 101, 'type': 'n'}, 'accuracy') == (None, 'INVALID_PERCENT_RANGE')
    assert endpoint_oracle({'value': -1, 'type': 'n'}, 'hittcount') == (None, 'INVALID_NONNEGATIVE_INTEGER')


def test_pairing_gridshot_and_duplicates_independently():
    score = dict(subject='synthetic', task='GridShot', condition='B', capture_trial=1)
    job = dict(score, job_id='synthetic_job', system='Cortex', capture_trial=4, staging_trial=1)
    assert pairing_oracle([score], [job]) == {'synthetic_job': score}
    assert pairing_oracle([score, dict(score)], [job]) == {}
    assert pairing_oracle([score], [job, dict(job, job_id='other')]) == {}
    assert pairing_oracle([score], [dict(job, system='Vicon')]) == {}


def test_model_oracle_hand_values():
    answer = model_oracle(model_case().to_dict('records'), 'Score', 'moving_speed_median', 96)
    np.testing.assert_allclose(answer['beta'], 2., atol=1e-9)
    np.testing.assert_allclose(answer['partial_r'], np.sqrt(4/7), atol=1e-9)


def test_normalization_oracle_literal_tables():
    from motion_time_association_sources import normalize_rows
    from verification.motion_time_association.validation.inputs import normalize_case
    recordings, primary, secondary, c = normalize_case()
    rows = normalize_rows(recordings, primary, secondary, c)
    assert normalization_oracle(recordings, rows, primary, secondary, c)


def test_io_boundary_chain_and_dependencies():
    import motion_time_association_io
    assert len(list(check_io(motion_time_association_io))) == 3


def test_validator_independent_bad_report_rejection():
    import motion_time_association_validate
    assert len(list(check_validator(motion_time_association_validate))) == 14


def test_validator_artifacts_known_answers():
    import motion_time_association_validate
    assert len(list(check_artifacts(motion_time_association_validate))) == 3


# D018 (post-hoc, user-authorized) covariance rule, written out independently:
# |A_ij-B_ij| <= 1e-9*|B_ij| + max(1e-8, 1e-9*max|B|), B = independent oracle.
def _d018_report():
    """Synthetic report mirroring model_oracle on model_case; only covariance is varied below."""
    from motion_time_association_validate import model_oracle as oracle_of
    frame = model_case(varying_slopes=True)
    frame['job_id'] = ['synthetic_row_'+str(i) for i in range(len(frame))]
    rows = frame.to_dict('records')
    oracle = oracle_of(rows, 'Score', 'moving_speed_median', 96)
    ids = [r['job_id'] for r in rows]
    coefficients = {}
    for i, name in enumerate(oracle['design_columns']):
        coefficients[name] = dict(estimate=float(oracle['coefficients'][i]), se=float(oracle['se'][i]),
            p=None if np.isnan(oracle['p'][i]) else float(oracle['p'][i]),
            p_bonferroni=None if np.isnan(oracle['p_bonferroni'][i]) else float(oracle['p_bonferroni'][i]),
            ci_low=float(oracle['ci'][i][0]), ci_high=float(oracle['ci'][i][1]),
            simultaneous_ci_low=float(oracle['simultaneous_ci'][i][0]),
            simultaneous_ci_high=float(oracle['simultaneous_ci'][i][1]))
    model = dict(pre_model_ids=ids, recording_ids=ids, n_observations=len(rows),
        n_subjects=len({r['subject'] for r in rows}), family=96, outcome='Score', scenario_axis='baseline',
        method_status='PROVISIONAL', researcher_status_judge=None, score_gate='USER_AUTHORIZED_EXPLORATORY_ONLY',
        status='ESTIMATED', beta=float(oracle['beta']), partial_r=float(oracle['partial_r']),
        rank=oracle['rank'], parameters=oracle['parameters'], residual_df=oracle['residual_df'],
        clusters_df=oracle['clusters_df'], design_columns=list(oracle['design_columns']),
        coefficients=coefficients, covariance=np.asarray(oracle['covariance']).tolist())
    expected = dict(rows=rows, recording_ids=set(ids), pre_model_ids=set(ids))
    return model, expected, oracle


def _compare_covariance(a, b):
    from motion_time_association_validate import compare_model
    model, expected, oracle = _d018_report()
    model['covariance'] = np.asarray(a, float).tolist()
    compare_model(model, expected, dict(oracle, covariance=np.asarray(b, float)))


def _must_reject_covariance(a, b, label):
    try:
        _compare_covariance(a, b)
    except AssertionError as exc:
        assert str(exc), 'EMPTY_COVARIANCE_MESSAGE_'+label
        return
    raise AssertionError('VALIDATOR_ACCEPTED_COVARIANCE_'+label)


def _large_scale(k):
    near_zero = 1e-3*(np.ones((k, k))-np.eye(k))
    return np.diag(np.geomspace(1e5, 1e9, k))+near_zero  # max|B| = 1e9


def test_D018_large_scale_near_zero_noise_accepted():
    # (a) noise 0.3 on ~0 off-diagonals: far below 1e-9*max|B| = 1, far above the old fixed 1e-8.
    b = _large_scale(10)
    noise = 0.3*(np.ones_like(b)-np.eye(len(b)))
    _compare_covariance(b+noise+np.diag(np.diag(b))*1e-12, b)


def test_D018_entry_relative_term_needed_on_largest_entry():
    # |B_kk| = max|B| = 1e9: bound = 1 (entry term) + 1 (scale term); diff 1.5 needs both terms.
    b = _large_scale(10)
    a = b.copy()
    a[-1, -1] += 1.5
    _compare_covariance(a, b)


def test_D018_small_scale_floor_accepts_5e_9():
    # max|B| = 0.5 < 10: the 1e-8 floor dominates; 5e-9 is inside it.
    b = 0.5*np.eye(10)+0.1*(np.ones((10, 10))-np.eye(10))
    a = b.copy()
    a[0, 1] += 5e-9
    a[1, 0] += 5e-9
    _compare_covariance(a, b)


def test_D018_discrepancy_1e_7_of_scale_rejected():
    # (b) one element off by 1e-7*max|B| = 100, i.e. ~100x the allowed bound.
    b = _large_scale(10)
    a = b.copy()
    a[2, 3] += 1e-7*np.abs(b).max()
    _must_reject_covariance(a, b, 'SCALE_1E_7')


def test_D018_small_scale_floor_preserved():
    # (c) max|B| < 10: a 2e-8 absolute difference exceeds the 1e-8 floor.
    b = 0.5*np.eye(10)+0.1*(np.ones((10, 10))-np.eye(10))
    a = b.copy()
    a[4, 4] += 2e-8
    _must_reject_covariance(a, b, 'FLOOR_2E_8')


def test_D018_nonfinite_rejected():
    # (d) NaN or inf anywhere in the reported covariance fails.
    b = _large_scale(10)
    for value, label in ((np.nan, 'NAN'), (np.inf, 'INF')):
        a = b.copy()
        a[0, 5] = value
        _must_reject_covariance(a, b, label)


def test_D018_shape_mismatch_rejected():
    # (e) shapes must match exactly.
    b = _large_scale(10)
    _must_reject_covariance(b[:-1, :-1], b, 'SHAPE')


def test_D018_validator_constants_match_frozen_config():
    import motion_time_association_validate as v
    from verification.motion_time_association.validation.inputs import config
    t = config()['engineering_tolerance']
    assert (v.COVARIANCE_RTOL, v.COVARIANCE_ATOL, v.COVARIANCE_SCALE_RTOL) == (
        t['covariance_rtol'], t['covariance_atol'], t['covariance_scale_rtol']), 'VALIDATOR_COVARIANCE_CONSTANTS_NOT_FROZEN'


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in globals().items()
                              if name.startswith('test_') and callable(value))
