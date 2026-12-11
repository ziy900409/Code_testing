"""Hand-enumerated cohort and source normalization acceptance criteria."""
from copy import deepcopy
try:
    from .inputs import cohort_case, normalize_case
except ImportError:
    from inputs import cohort_case, normalize_case


def _cell(prepared, axis, scenario, threshold, kind, metric, outcome='Score', task='LargeFlick'):
    matches = []
    for cell in prepared['cells']:
        key = cell.get('key', cell)
        if all(key.get(k) == v for k, v in dict(task=task, outcome=outcome, metric=metric,
                scenario_axis=axis, scenario_id=scenario, threshold_mm_s=threshold, set_kind=kind).items()):
            matches.append(cell)
    assert len(matches) == 1, (axis, scenario, threshold, kind, metric, outcome, len(matches))
    return matches[0]


def check_cohorts(prepare):
    rows, c = cohort_case()
    prepared = prepare(rows, c)
    assert isinstance(prepared, dict) and 'audit' in prepared
    assert len(prepared['cells']) == 6480
    fraction = 'low_speed_fraction'; median = 'moving_speed_median'
    all_score = {'synthetic_0_B', 'synthetic_0_I', 'synthetic_0_DA', 'synthetic_1_B', 'synthetic_1_I'}
    for threshold in c['thresholds_mm_s']:
        cell = _cell(prepared, 'baseline', 'baseline', threshold, 'COMMON_ALL_THRESHOLDS', fraction)
        assert set(cell['pre_model_ids']) == all_score and set(cell['recording_ids']) == all_score
        cell = _cell(prepared, 'baseline', 'baseline', threshold, 'COMMON_ALL_THRESHOLDS', median)
        assert set(cell['pre_model_ids']) == all_score-{'synthetic_0_B'}
        assert set(cell['recording_ids']) == {'synthetic_1_B', 'synthetic_1_I'}
        assert len(cell['rows']) == 2
    available = _cell(prepared, 'baseline', 'baseline', 1, 'AVAILABLE', median)
    assert set(available['recording_ids']) == all_score
    accuracy = _cell(prepared, 'baseline', 'baseline', 1, 'COMMON_ALL_THRESHOLDS', median, 'accuracy')
    assert set(accuracy['recording_ids']) == {'synthetic_1_B','synthetic_1_I','synthetic_1_DA'}
    yield 'separate_metric_endpoint_None_and_COMMON6T_AVAILABLE'
    expected = all_score-{'synthetic_0_I'}
    for scenario in c['axes']['filter']:
        for threshold in c['thresholds_mm_s']:
            cell = _cell(prepared, 'filter', scenario['id'], threshold, 'COMMON_ALL_AXIS_AND_THRESHOLDS', fraction)
            assert set(cell['recording_ids']) == expected
    available = _cell(prepared, 'filter', 'baseline', 1, 'AVAILABLE', fraction)
    assert set(available['recording_ids']) == all_score
    markers = _cell(prepared, 'marker_subset', 'baseline', 20, 'COMMON_ALL_AXIS_AND_THRESHOLDS', fraction)
    assert set(markers['recording_ids']) == all_score
    # Empty task cells remain in the family, with no fabricated observations.
    empty = _cell(prepared, 'baseline', 'baseline', 1, 'AVAILABLE', fraction, task='GridShot')
    assert empty['rows'] == [] and empty['recording_ids'] == []
    yield 'axis_times_threshold_common_and_no_cross_axis_collapse_fixed_empty_cells'
    cases = {}
    cases['duplicate'] = rows+[deepcopy(rows[0])]
    for name, field, value in [('endpoint_conflict','Score',101.), ('identity_conflict','subject','different'),
        ('accuracy_range','accuracy',101.), ('negative_count','hittcount',-1),
        ('fraction_bool','low_speed_fraction',True), ('numeric_string','moving_speed_median','10')]:
        bad = deepcopy(rows);bad[0][field] = value;cases[name] = bad
    for name, bad in cases.items():
        try:
            prepare(bad, c)
        except ValueError:
            yield 'reject_'+name
        else:
            raise AssertionError('Accepted malformed '+name)


def check_normalize(normalize):
    recordings, primary, secondary, c = normalize_case()
    result = normalize(recordings, primary, secondary, c)
    rows = result['rows'] if isinstance(result, dict) else result
    assert len(rows) == 324
    index = {(r['job_id'],r['scenario_axis'],r['scenario_id'],r['threshold_mm_s']):r for r in rows}
    assert len(index) == len(rows)
    for threshold in c['thresholds_mm_s']:
        baseline = index['synthetic_good','baseline','baseline',threshold]
        assert baseline['low_speed_fraction'] == .25
        assert baseline['moving_speed_median'] == (None if threshold == 50 else 10.)
        markerbase = index['synthetic_good','marker_subset','baseline',threshold]
        assert markerbase['low_speed_fraction'] == baseline['low_speed_fraction']
        assert markerbase['moving_speed_median'] == baseline['moving_speed_median']
        unsupported = index['synthetic_good','filter','cutoff_20',threshold]
        assert unsupported['low_speed_fraction'] is None and unsupported['moving_speed_median'] is None
        assert 'SYNTHETIC_UNSUPPORTED_FILTER' in str(unsupported)
    invalid = [r for r in rows if r['job_id']=='synthetic_invalid']
    assert len(invalid) == 162
    assert all(r['low_speed_fraction'] is None and r['moving_speed_median'] is None for r in invalid)
    assert all('INVALID_MOUSE_MARKER_IN_WINDOW' in str(r) for r in invalid)
    yield 'normalization_preserves_median_None_original_mother_and_unsupported_sixT'
    for name in ('missing_computable','duplicate','metadata_conflict'):
        p, s = deepcopy(primary), deepcopy(secondary)
        if name == 'missing_computable': p['rule_grid'].pop(0)
        if name == 'duplicate':p['baseline_summaries'].append(deepcopy(p['baseline_summaries'][0]))
        if name == 'metadata_conflict':p['baseline_summaries'][0]['subject'] = 'different'
        try: normalize(recordings, p, s, c)
        except ValueError: yield 'normalize_reject_'+name
        else: raise AssertionError('Accepted malformed '+name)
