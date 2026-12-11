"""Provisional recording-level exploratory associations; old kernels stay unchanged.

No input/output paths or study data are embedded here. Alternate thresholds and
scenarios are separate models, never additional observations in a model.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import math
from numbers import Real, Integral
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from performance_motion import fit_association, association_set


METRICS = ('low_speed_fraction', 'moving_speed_median')
TASKS = ('LargeFlick', 'SmallFlick', 'SmallTrack', 'GridShot')
CONDITIONS = ('B', 'I', 'DA', 'HS')
ENDPOINTS = ('Score', 'accuracy', 'hittcount')
INFERENCE_FIELDS = frozenset((
    'p', 'p_bonferroni', 'se', 't', 'ci_low', 'ci_high',
    'simultaneous_ci_low', 'simultaneous_ci_high', 'covariance'))
IDENTITY = ('subject', 'task', 'condition')
UNITS = {'low_speed_fraction': 'fraction', 'moving_speed_median': 'mm/s'}


def model_schema():
    """Versioned public model contract; study decisions remain unfilled."""
    return dict(schema_version=1, metrics=list(METRICS), tasks=list(TASKS),
        endpoints=list(ENDPOINTS), coefficient='metric_W',
        inference_fields=sorted(INFERENCE_FIELDS), missing_value=None,
        method_status='PROVISIONAL', researcher_status_judge=None,
        independent_reference_status='NOT_ESTABLISHED',
        score_gate='USER_AUTHORIZED_EXPLORATORY_ONLY',
        partial_r_definition='NORMALIZED_DOT_OF_NUISANCE_RESIDUALS')


def _number(value, name, missing=True):
    if value is None and missing:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError('INVALID_NUMERIC_TYPE:'+name)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('NONFINITE_VALUE:'+name)
    if name == 'low_speed_fraction' and not 0 <= result <= 1:
        raise ValueError('INVALID_FRACTION')
    if name in ('moving_speed_median', 'hittcount') and result < 0:
        raise ValueError('NEGATIVE_VALUE:'+name)
    if name == 'accuracy' and not 0 <= result <= 100:
        raise ValueError('INVALID_ACCURACY')
    if name == 'hittcount' and not result.is_integer():
        raise ValueError('NONINTEGER_COUNT')
    if name == 'fs' and result <= 0:
        raise ValueError('INVALID_FS')
    return result


def _json_safe(value):
    """Nonfinite diagnostics are undefined, not JSON's nonstandard NaN token."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _without_inference(value):
    if isinstance(value, dict):
        return {k: _without_inference(v) for k, v in value.items()
                if k not in INFERENCE_FIELDS}
    if isinstance(value, list):
        return [_without_inference(v) for v in value]
    return value


def dependency_hashes():
    folder = Path(__file__).resolve().parent
    return {name: sha256((folder/name).read_bytes()).hexdigest()
            for name in ('performance_motion.py', 'angle_emg_score.py')}


def _validate_frame(frame, outcome, metric):
    if outcome not in ENDPOINTS or metric not in METRICS:
        raise ValueError('UNKNOWN_OUTCOME_OR_METRIC')
    f = frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame, dtype=object)
    required = {*IDENTITY, outcome, metric}
    if not required.issubset(f.columns):
        raise ValueError('MISSING_MODEL_COLUMNS')
    for name in IDENTITY:
        if not all(isinstance(v, str) and v for v in f[name]):
            raise ValueError('INVALID_RECORDING_IDENTITY')
    if not f.task.isin(TASKS).all() or not f.condition.isin(CONDITIONS).all():
        raise ValueError('UNKNOWN_TASK_OR_CONDITION')
    if f.task.nunique() > 1:
        raise ValueError('SINGLE_TASK_REQUIRED')
    if outcome == 'hittcount' and any(t not in TASKS[:2] for t in f.task):
        raise ValueError('HITTCOUNT_NOT_AVAILABLE_FOR_TASK')
    if 'job_id' in f:
        if not all(isinstance(v, str) and v for v in f.job_id):
            raise ValueError('INVALID_JOB_ID')
        if f.job_id.duplicated().any():
            raise ValueError('DUPLICATE_MODEL_RECORDING')
    if 'capture_trial' in f:
        if not all(isinstance(v, Integral) and not isinstance(v, (bool, np.bool_)) and v > 0
                   for v in f.capture_trial):
            raise ValueError('INVALID_CAPTURE_TRIAL')
        if f.duplicated([*IDENTITY, 'capture_trial']).any():
            raise ValueError('DUPLICATE_MODEL_RECORDING')
    if 'system' in f and (f.groupby('subject').system.nunique() > 1).any():
        raise ValueError('SUBJECT_CROSSES_INSTRUMENTS')
    for name in (metric, outcome):
        # Object dtype preserves None: NaN/inf and numeric strings are rejected.
        values = [_number(v, name) for v in f[name].tolist()]
        f[name] = pd.Series(values, index=f.index, dtype=float)
    # Validation has already distinguished explicit None from forbidden NaN.
    # Numeric dtypes here avoid pandas' deprecated implicit downcast in the
    # unchanged kernel; this does not change complete-case membership.
    return f.infer_objects(copy=False)


def fit_model(frame, outcome, metric, family=96, adjust=True, inferential=True):
    """Reuse the established FE/CR1 gates; apply this stage's fixed family.

    Missing inputs must be explicit None (use object dtype when constructing a
    DataFrame). Unadjusted mode exists only for synthetic discriminating checks;
    the stage's fit_models always uses condition adjustment.
    """
    if isinstance(family, (bool, np.bool_)) or family not in (96, 144):
        raise ValueError('INVALID_FIXED_ASSOCIATION_FAMILY')
    if not isinstance(adjust, bool) or not isinstance(inferential, bool):
        raise ValueError('INVALID_MODEL_SWITCH')
    f = _validate_frame(frame, outcome, metric)
    model, diagnostic, included = fit_association(f, outcome, metric, adjust=adjust)
    model = deepcopy(model)
    legacy_family = model['family']
    model.update(schema_version=1, family=int(family), legacy_kernel_family=legacy_family,
        beta=None, partial_r=None, partial_r_definition='NORMALIZED_DOT_OF_NUISANCE_RESIDUALS',
        beta_units=outcome+'/'+UNITS[metric], analysis_role='BASELINE_EXPLORATORY' if inferential else 'DESCRIPTIVE_STRESS',
        method_status='PROVISIONAL', researcher_status_judge=None,
        independent_reference_status='NOT_ESTABLISHED', score_gate='USER_AUTHORIZED_EXPLORATORY_ONLY',
        sample_size_unit='RECORDINGS_CLUSTERED_BY_SUBJECT', dependency_hashes=dependency_hashes())
    if model['status'] == 'ESTIMATED':
        degrees = model['clusters_df']
        simultaneous = float(stats.t.ppf(1-.05/(2*family), degrees))
        for coefficient in model['coefficients'].values():
            coefficient['p_bonferroni'] = (min(1., coefficient['p']*family)
                                           if coefficient['p'] is not None else None)
            coefficient['simultaneous_ci_low'] = coefficient['estimate']-simultaneous*coefficient['se']
            coefficient['simultaneous_ci_high'] = coefficient['estimate']+simultaneous*coefficient['se']
        x = diagnostic[metric+'_partial'].to_numpy(float)
        y = diagnostic[metric+'_y_partial'].to_numpy(float)
        denominator = float(np.linalg.norm(x)*np.linalg.norm(y))
        if denominator <= 0 or not math.isfinite(denominator):
            raise ValueError('INVALID_PARTIAL_CORRELATION_DENOMINATOR')
        r = float((x/np.linalg.norm(x)) @ (y/np.linalg.norm(y)))
        if abs(r) > 1+1e-10:
            raise ValueError('PARTIAL_CORRELATION_OUT_OF_RANGE')
        model.update(beta=model['coefficients'][metric+'_W']['estimate'], partial_r=max(-1., min(1., r)))
    elif inferential:
        model.update({k: None for k in INFERENCE_FIELDS if k != 'covariance'})
    if not inferential:
        model = _without_inference(model)
    return _json_safe(model), diagnostic, included


def _validate_config(config):
    expected_endpoints = {task: list(ENDPOINTS if task in TASKS[:2] else ENDPOINTS[:2]) for task in TASKS}
    expected_scenarios = dict(
        baseline=['baseline'],
        rule_grid=[f'min_{m:g}_gap_{g:g}' for m in (0, .05, .1, .2) for g in (0, .025, .05, .1)],
        marker_subset=['baseline', 'markers_1_2', 'markers_1_3', 'markers_2_3'],
        filter=['baseline', 'cutoff_6', 'cutoff_20', 'pad_even', 'pad_constant', 'padlen_21'])
    if (config.get('thresholds_mm_s') != [1, 2, 5, 10, 20, 50]
            or config.get('metrics') != list(METRICS)
            or config.get('endpoints') != expected_endpoints
            or set(config.get('tasks', {})) != set(TASKS)
            or config.get('families', {}).get('Score') != 96
            or config.get('families', {}).get('auxiliary') != 144
            or config.get('model', {}).get('minimum_people') != 6
            or config.get('model', {}).get('condition_adjusted') is not True
            or config.get('judgement', {}).get('score_gate') != 'USER_AUTHORIZED_EXPLORATORY_ONLY'
            or config.get('judgement', {}).get('researcher_status_judge') is not None):
        raise ValueError('FIXED_CONFIG_CONTRACT_MISMATCH')
    actual = {axis: [s['id'] for s in scenarios] for axis, scenarios in config['axes'].items()}
    if actual != expected_scenarios:
        raise ValueError('FIXED_SCENARIO_DOMAIN_MISMATCH')
    return expected_scenarios


def _validate_rows(rows, config, scenarios, axes):
    lookup = {}; jobs = {}; by_subject = {}; group_fs = {}
    required = {'job_id', *IDENTITY, 'system', 'fs', 'capture_trial', 'scenario_axis',
                'scenario_id', 'threshold_mm_s', *METRICS, *ENDPOINTS}
    for source in rows:
        if not isinstance(source, dict) or not required.issubset(source):
            raise ValueError('MISSING_LONG_ROW_COLUMNS')
        row = deepcopy(source)
        for field in ('job_id', *IDENTITY, 'system'):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError('INVALID_RECORDING_IDENTITY')
        if row['task'] not in TASKS or row['condition'] not in CONDITIONS or row['system'] not in ('Vicon', 'Cortex'):
            raise ValueError('UNKNOWN_TASK_CONDITION_OR_SYSTEM')
        if not isinstance(row['capture_trial'], Integral) or isinstance(row['capture_trial'], (bool, np.bool_)) or row['capture_trial'] <= 0:
            raise ValueError('INVALID_CAPTURE_TRIAL')
        row['fs'] = _number(row['fs'], 'fs', missing=False)
        for name in (*METRICS, *ENDPOINTS):
            row[name] = _number(row[name], name)
        if row['task'] not in TASKS[:2] and row['hittcount'] is not None:
            raise ValueError('HITTCOUNT_NOT_AVAILABLE_FOR_TASK')
        axis = row['scenario_axis']; scenario = row['scenario_id']
        if axis not in scenarios or scenario not in scenarios[axis]:
            raise ValueError('UNKNOWN_SCENARIO')
        threshold = _number(row['threshold_mm_s'], 'threshold_mm_s', missing=False)
        if threshold not in config['thresholds_mm_s']:
            raise ValueError('UNKNOWN_THRESHOLD')
        row['threshold_mm_s'] = threshold
        job = row['job_id']; key = (job, axis, scenario, threshold)
        if key in lookup:
            raise ValueError('DUPLICATE_RECORDING_SCENARIO_THRESHOLD')
        identity = tuple(row[name] for name in (*IDENTITY, 'system', 'fs', 'capture_trial', *ENDPOINTS))
        if job in jobs and jobs[job]['identity'] != identity:
            raise ValueError('RECORDING_IDENTITY_OR_ENDPOINT_CONFLICT')
        jobs[job] = dict(identity=identity, task=row['task'], subject=row['subject'], condition=row['condition'])
        if row['subject'] in by_subject and by_subject[row['subject']] != row['system']:
            raise ValueError('SUBJECT_CROSSES_INSTRUMENTS')
        by_subject[row['subject']] = row['system']
        group = tuple(row[name] for name in (*IDENTITY, 'system'))
        if group in group_fs and group_fs[group] != row['fs']:
            raise ValueError('MIXED_NATIVE_FS_GROUP')
        group_fs[group] = row['fs']
        lookup[key] = row
    recording_keys = {}
    for job, info in jobs.items():
        key = info['identity'][:3]+(info['identity'][5],)
        if key in recording_keys and recording_keys[key] != job:
            raise ValueError('DUPLICATE_CANONICAL_RECORDING_KEY')
        recording_keys[key] = job
        for axis in axes:
            for scenario in scenarios[axis]:
                for threshold in config['thresholds_mm_s']:
                    if (job, axis, scenario, threshold) not in lookup:
                        raise ValueError('MISSING_NORMALIZED_SOURCE_ROW')
    return lookup, jobs


def prepare_cohorts(rows, config, axes=None):
    """Fixed slots and exact recording intersections, separately by endpoint/metric.

    The common domain is all configured scenarios and thresholds within one
    axis. Subject eligibility is then applied on that fixed recording set.
    """
    scenarios = _validate_config(config)
    axes = list(scenarios) if axes is None else list(axes)
    if not axes or len(set(axes)) != len(axes) or any(axis not in scenarios for axis in axes):
        raise ValueError('INVALID_AXES')
    lookup, jobs = _validate_rows(rows, config, scenarios, axes)
    cells = []; audit = []
    for task in TASKS:
        mother = sorted(job for job in jobs if jobs[job]['task'] == task)
        for outcome in config['endpoints'][task]:
            for metric in METRICS:
                for axis in axes:
                    domain = [(scenario, threshold) for scenario in scenarios[axis] for threshold in config['thresholds_mm_s']]
                    common = [job for job in mother if all(lookup[job, axis, scenario, threshold][metric] is not None
                        and lookup[job, axis, scenario, threshold][outcome] is not None for scenario, threshold in domain)]
                    common_name = 'COMMON_ALL_THRESHOLDS' if axis == 'baseline' else 'COMMON_ALL_AXIS_AND_THRESHOLDS'
                    for scenario, threshold in domain:
                        available = [job for job in mother if lookup[job, axis, scenario, threshold][metric] is not None
                                     and lookup[job, axis, scenario, threshold][outcome] is not None]
                        for kind, selected in ((common_name, common), ('AVAILABLE', available)):
                            key = dict(task=task, outcome=outcome, metric=metric, scenario_axis=axis,
                                       scenario_id=scenario, threshold_mm_s=threshold, set_kind=kind)
                            by_person = {}
                            for job in selected:
                                by_person.setdefault(jobs[job]['subject'], []).append(job)
                            people = {person for person, ids in by_person.items() if len(ids) >= 2
                                      and any(jobs[job]['condition'] == 'B' for job in ids)
                                      and any(jobs[job]['condition'] != 'B' for job in ids)}
                            included = [job for job in selected if jobs[job]['subject'] in people]
                            excluded = [job for job in mother if job not in included]
                            cells.append(dict(key=key, mother_ids=mother.copy(), pre_model_ids=selected.copy(),
                                recording_ids=included, excluded_ids=excluded,
                                subject_ids=sorted(people), rows=[lookup[job, axis, scenario, threshold] for job in included]))
                            for job in excluded:
                                row = lookup[job, axis, scenario, threshold]
                                if job in selected:
                                    reason = 'SUBJECT_REQUIRES_AT_LEAST_TWO_ROWS_B_AND_NON_B'
                                elif row[outcome] is None:
                                    reason = 'MISSING_ENDPOINT'
                                elif row[metric] is None:
                                    reason = row.get(metric+'_reason') or row.get(metric+'_status') or 'MISSING_METRIC'
                                else:
                                    reason = 'NOT_COMMON_ACROSS_AXIS_AND_THRESHOLDS'
                                audit.append(dict(key=key, job_id=job, reason=reason,
                                    metric_status=row.get(metric+'_status'), metric_reason=row.get(metric+'_reason'),
                                    endpoint_status=row.get(outcome+'_status'), original_reason=row.get('original_reason')))
    return dict(cells=cells, audit=audit)


def fit_models(prepared, config):
    """Fit every prepared slot, preserving empty and nonestimable models."""
    _validate_config(config)
    models = []; diagnostics = []
    for cell in prepared['cells']:
        key = cell['key']; inferential = key['scenario_axis'] == 'baseline'
        family = 96 if key['outcome'] == 'Score' else 144
        columns = list(dict.fromkeys(['job_id', *IDENTITY, 'capture_trial', 'system', 'fs', key['outcome'], key['metric']]))
        frame = pd.DataFrame(cell['rows'], dtype=object) if cell['rows'] else pd.DataFrame(columns=columns, dtype=object)
        model, diagnostic, included = fit_model(frame, key['outcome'], key['metric'], family=family,
                                                adjust=True, inferential=inferential)
        actual = included.job_id.tolist() if len(included) else []
        if actual != cell['recording_ids']:
            raise ValueError('PREPARED_AND_KERNEL_COHORT_DISAGREE')
        model.update(key, mother_ids=cell['mother_ids'], pre_model_ids=cell['pre_model_ids'],
                     recording_ids=actual, subject_ids=cell['subject_ids'], excluded_ids=cell['excluded_ids'])
        models.append(model)
        for row in diagnostic.to_dict('records'):
            diagnostics.append(_json_safe(dict(row, **key)))
    return dict(models=models, diagnostics=diagnostics)


def summarize_sensitivity(models, config):
    """Report effect and exact cohort changes against each axis's fixed baseline."""
    scenarios = _validate_config(config)
    models = models['models'] if isinstance(models, dict) else models
    index = {}
    for model in models:
        key = tuple(model[name] for name in ('task', 'outcome', 'metric', 'scenario_axis', 'scenario_id', 'threshold_mm_s', 'set_kind'))
        if key in index:
            raise ValueError('DUPLICATE_MODEL_CELL')
        index[key] = model
    results = []
    for model in models:
        axis = model['scenario_axis']
        if axis == 'baseline':
            continue
        baseline_id = 'min_0.1_gap_0.05' if axis == 'rule_grid' else 'baseline'
        reference = index.get(tuple(model[name] if name != 'scenario_id' else baseline_id
            for name in ('task', 'outcome', 'metric', 'scenario_axis', 'scenario_id', 'threshold_mm_s', 'set_kind')))
        if reference is None:
            raise ValueError('MISSING_AXIS_BASELINE_MODEL')
        current_ids = set(model['recording_ids']); baseline_ids = set(reference['recording_ids'])
        row = {name: model[name] for name in ('task', 'outcome', 'metric', 'scenario_axis', 'scenario_id', 'threshold_mm_s', 'set_kind')}
        row.update(analysis_role='DESCRIPTIVE_STRESS', baseline_scenario_id=baseline_id,
            status=model['status'], reason=model.get('reason'), baseline_status=reference['status'],
            n_observations=model['n_observations'], n_subjects=model['n_subjects'],
            beta=model['beta'], partial_r=model['partial_r'], baseline_beta=reference['beta'],
            baseline_partial_r=reference['partial_r'], same_recordings=current_ids == baseline_ids,
            added_recording_ids=sorted(current_ids-baseline_ids), removed_recording_ids=sorted(baseline_ids-current_ids),
            method_status='PROVISIONAL', researcher_status_judge=None)
        for field in ('beta', 'partial_r'):
            a, b = model[field], reference[field]
            row['delta_'+field] = a-b if a is not None and b is not None else None
            row[field+'_sign'] = (int(a > 0)-int(a < 0)) if a is not None else None
        results.append(row)
    return _json_safe(results)
