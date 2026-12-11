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
    assert len(list(check_validator(motion_time_association_validate))) == 11


def test_validator_artifacts_known_answers():
    import motion_time_association_validate
    assert len(list(check_artifacts(motion_time_association_validate))) == 3


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in globals().items()
                              if name.startswith('test_') and callable(value))
