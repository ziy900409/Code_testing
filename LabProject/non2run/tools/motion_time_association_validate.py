"""Independent post-seal cell, cohort and model oracles.

No new association source/model implementation is imported. Source files and
archive access may be shared; cell extraction, pairing, cohorts and designs are
independently enumerated here. Any real output belongs in the research root.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import math
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter
import pandas as pd
from PIL import Image
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster

from reproduction_io import load, source, verify_archive, sha, dump, snapshot


ENDPOINTS = ('Score', 'accuracy', 'hittcount')
FORBIDDEN_INFERENCE = frozenset(('p', 'p_bonferroni', 'se', 't', 'ci_low', 'ci_high',
    'simultaneous_ci_low', 'simultaneous_ci_high', 'covariance'))


def reread_cells(workbook):
    """Independently enumerate every nonempty row, including blanks and formulas."""
    formula = openpyxl.load_workbook(workbook, read_only=True, data_only=False, keep_links=False)
    cached = openpyxl.load_workbook(workbook, read_only=True, data_only=True, keep_links=False)
    records = []
    try:
        for sheet in formula.sheetnames:
            a, b = formula[sheet], cached[sheet]
            headers = [a.cell(1, col).value for col in range(1, a.max_column+1)]
            nonempty = [h for h in headers if h is not None]
            assert len(nonempty) == len(set(nonempty)), 'DUPLICATE_HEADER'
            for number in range(2, a.max_row+1):
                values = [a.cell(number, col) for col in range(1, len(headers)+1)]
                if all(cell.value is None for cell in values):
                    continue
                cells = {}
                for col, (name, cell) in enumerate(zip(headers, values), 1):
                    if name is not None:
                        cells[name] = dict(cell=f'{get_column_letter(col)}{number}', value=cell.value,
                            type=cell.data_type, cache=b.cell(number, col).value)
                records.append(dict(sheet=sheet, excel_row=number, cells=cells))
    finally:
        formula.close()
        cached.close()
    return records


def _trial(value):
    assert not isinstance(value, bool)
    text = str(value)
    assert text.isdigit() and int(text) >= 1, 'INVALID_TRIAL'
    return int(text)


def endpoint_oracle(cell, name):
    if cell is None:
        return None, 'NOT_AVAILABLE_COLUMN'
    value = cell['value']
    if cell['type'] == 'f' or type(value) not in (int, float) or not math.isfinite(value):
        return None, 'MISSING_OR_NONNUMERIC'
    if name == 'accuracy' and not 0 <= value <= 100:
        return None, 'INVALID_PERCENT_RANGE'
    if name == 'hittcount' and (value < 0 or value != int(value)):
        return None, 'INVALID_NONNEGATIVE_INTEGER'
    return float(value), 'VALID'


def literal_scores(cells, mapping, tasks):
    """Use literal numeric cells; a formula cache never becomes an endpoint."""
    result = []
    aliases = {'SamllFlick': 'SmallFlick', 'SamllTrack': 'SmallTrack'}
    for row in cells:
        task = aliases.get(row['sheet'], row['sheet'])
        if task not in tasks:
            continue
        values = {name: cell['value'] for name, cell in row['cells'].items()}
        assert aliases.get(values['task'], values['task']) == task
        record = dict(subject=mapping[values['subject']], task=task, condition=values['mouse'],
            capture_trial=_trial(values['trial']), sheet=row['sheet'], excel_row=row['excel_row'])
        for name in ENDPOINTS:
            record[name], record[name+'_status'] = endpoint_oracle(row['cells'].get(name), name)
        result.append(record)
    return result


def pairing_oracle(scores, jobs):
    """Explicit Counter join; ambiguous keys on either side cannot be matched."""
    def score_key(row):
        return row['subject'], row['task'], row['condition'], _trial(row['capture_trial'])
    def job_key(job):
        trial = job['staging_trial'] if job['system'] == 'Cortex' and job['task'] == 'GridShot' else job['capture_trial']
        return job['subject'], job['task'], job['condition'], _trial(trial)
    score_counts = Counter(map(score_key, scores))
    job_counts = Counter(map(job_key, jobs))
    lookup = {score_key(row): row for row in scores}
    return {job['job_id']: lookup[job_key(job)] for job in jobs
            if score_counts[job_key(job)] == 1 and job_counts[job_key(job)] == 1}


def cohort_oracle(rows, c):
    """Enumerate all fixed cells from already independently checked long rows."""
    index = {}
    for row in rows:
        key = row['job_id'], row['scenario_axis'], row['scenario_id'], row['threshold_mm_s']
        assert key not in index, 'DUPLICATE_NORMALIZED_KEY'
        index[key] = row
    result = {}
    for task, outcomes in c['endpoints'].items():
        jobs = {row['job_id'] for row in rows if row['task'] == task}
        for outcome in outcomes:
            for metric in c['metrics']:
                for axis, scenarios in c['axes'].items():
                    domain = [(s['id'], t) for s in scenarios for t in c['thresholds_mm_s']]
                    available = {}
                    for scenario, threshold in domain:
                        available[scenario, threshold] = {job for job in jobs
                            if index[job, axis, scenario, threshold][metric] is not None
                            and index[job, axis, scenario, threshold][outcome] is not None}
                    common = set.intersection(*(available[key] for key in domain))
                    for scenario, threshold in domain:
                        for kind, selected in (
                            ('AVAILABLE', available[scenario, threshold]),
                            ('COMMON_ALL_THRESHOLDS' if axis == 'baseline' else 'COMMON_ALL_AXIS_AND_THRESHOLDS', common)):
                            people = defaultdict(list)
                            for job in selected:
                                row = index[job, axis, scenario, threshold]
                                people[row['subject']].append(row)
                            included = {row['job_id'] for observations in people.values()
                                if len(observations) >= 2 and any(r['condition']=='B' for r in observations)
                                and any(r['condition']!='B' for r in observations) for row in observations}
                            key = task, outcome, metric, axis, scenario, threshold, kind
                            result[key] = dict(pre_model_ids=selected, recording_ids=included,
                                rows=[index[job, axis, scenario, threshold] for job in sorted(included)])
    return result


def model_oracle(rows, outcome, metric, family, inferential=True):
    """Independent dummy design and statsmodels OLS/CR1, including old gates."""
    frame = pd.DataFrame(rows)
    n = len(frame)
    if n == 0:
        return None
    people = sorted(set(frame.subject))
    g = len(people)
    if g < 6 or 'B' not in set(frame.condition) or frame.condition.nunique() < 2:
        return None
    x = frame[metric].to_numpy(float).copy()
    for person in people:
        ix = (frame.subject == person).to_numpy()
        x[ix] -= np.mean(x[ix])
    columns = [np.ones(n)]
    names = ['intercept']
    for person in people[1:]:
        columns.append((frame.subject == person).to_numpy(float))
        names.append('subject_'+person)
    for condition in ('I', 'DA', 'HS'):
        if condition in set(frame.condition):
            columns.append((frame.condition == condition).to_numpy(float))
            names.append('condition_'+condition)
    columns.append(x)
    names.append(metric+'_W')
    design = np.column_stack(columns)
    y = frame[outcome].to_numpy(float)
    k = design.shape[1]
    if n <= k or np.linalg.matrix_rank(design) != k:
        return None
    rest = design[:, :-1]
    rx = x-rest@np.linalg.lstsq(rest, x, rcond=None)[0]
    ry = y-rest@np.linalg.lstsq(rest, y, rcond=None)[0]
    if (rx@rx <= 1e-20 or (x@x)/(rx@rx) >= 20
        or np.linalg.cond(design/np.linalg.norm(design, axis=0)) >= 1e8
        or np.linalg.norm(ry) <= 1e-10*max(1., np.linalg.norm(y))):
        return None
    fitted = sm.OLS(y, design).fit()
    partial_r = float((rx/np.linalg.norm(rx))@(ry/np.linalg.norm(ry)))
    result = dict(beta=fitted.params[-1], partial_r=partial_r, coefficients=fitted.params,
        design_columns=names, fitted=fitted.fittedvalues, residual=fitted.resid,
        leverage=fitted.get_influence().hat_matrix_diag, rank=k, parameters=k,
        residual_df=n-k, clusters_df=g-1, n_observations=n, n_subjects=g,
        partial_x=rx, partial_y=ry)
    if inferential:
        covariance = cov_cluster(fitted, frame.subject.to_numpy(), use_correction=True)
        se = np.sqrt(np.maximum(0., np.diag(covariance)))
        p = np.array([2*stats.t.sf(abs(b/s), g-1) if s > 0 else np.nan
                      for b, s in zip(fitted.params, se)])
        critical = stats.t.ppf(.975, g-1)
        simultaneous = stats.t.ppf(1-.05/(2*family), g-1)
        result.update(covariance=covariance, se=se, p=p, p_bonferroni=np.minimum(1., p*family),
            ci=np.column_stack((fitted.params-critical*se, fitted.params+critical*se)),
            simultaneous_ci=np.column_stack((fitted.params-simultaneous*se, fitted.params+simultaneous*se)))
    return result


def assert_no_inference(value):
    if isinstance(value, dict):
        assert not FORBIDDEN_INFERENCE.intersection(value), 'INFERENCE_IN_STRESS'
        for child in value.values():
            assert_no_inference(child)
    elif isinstance(value, list):
        for child in value:
            assert_no_inference(child)


def normalization_oracle(recordings, rows, primary, secondary, c):
    """Verify each emitted value against a literal sealed table row and pointer."""
    mother = {r['job_id']: r for r in recordings}
    assert len(mother) == len(recordings)
    raw = {}
    for role, tables in (('primary', primary), ('secondary', secondary)):
        for filename, records in tables.items():
            for number, row in enumerate(records):
                job = row['job_id']
                assert job in mother
                for field in ('subject','task','condition','system','fs','capture_trial',
                              'raw_indices','interval_indices','source_unit','length_to_mm'):
                    if field in row:
                        assert row[field] == mother[job].get(field), 'RAW_ROW_METADATA'
                if filename == 'baseline_summaries':
                    axis, scenario = 'baseline', 'baseline'
                elif filename == 'rule_grid':
                    axis = 'rule_grid'
                    scenario = f"min_{row['minimum_move_s']:g}_gap_{row['merge_low_gap_s']:g}"
                elif filename == 'marker_sensitivity':
                    axis, scenario = 'marker_subset', 'markers_'+'_'.join(map(str,row['marker_subset']))
                else:
                    axis, scenario = 'filter', row['filter_id']
                assert scenario in {s['id'] for s in c['axes'][axis]}
                threshold = row.get('threshold_mm_s')
                if threshold is None:
                    assert axis == 'filter' and row['status'] != 'COMPUTED_PROVISIONAL' and row.get('reason')
                else:
                    assert threshold in c['thresholds_mm_s']
                key = job, axis, scenario, threshold
                assert key not in raw
                raw[key] = row, role, filename+'.json', number
    expected_keys = {(job,axis,s['id'],t) for job in mother
                     for axis, scenarios in c['axes'].items() for s in scenarios for t in c['thresholds_mm_s']}
    actual_keys = {(r['job_id'],r['scenario_axis'],r['scenario_id'],r['threshold_mm_s']) for r in rows}
    assert len(actual_keys) == len(rows) and actual_keys == expected_keys, 'NORMALIZED_UNIVERSE'
    for row in rows:
        job, axis, scenario, threshold = (row[k] for k in ('job_id','scenario_axis','scenario_id','threshold_mm_s'))
        original = mother[job]
        assert row['original_status'] == original['status'] and row['original_reason'] == original.get('reason')
        for field in ('subject','task','condition','system','fs','capture_trial'):
            assert row[field] == original[field]
        raw_axis = 'baseline' if axis == 'marker_subset' and scenario == 'baseline' else axis
        entry = raw.get((job,raw_axis,scenario,threshold)) or raw.get((job,raw_axis,scenario,None))
        if entry is None:
            assert original['status'] != 'COMPUTED_PROVISIONAL', 'MISSING_COMPUTABLE_SOURCE'
        else:
            record, role, filename, number = entry
            pointer = row['row_source']
            assert (pointer['source_role'],pointer['file'],pointer['row_index']) == (role,filename,number)
        for metric in c['metrics']:
            expected = entry[0].get(metric) if entry else None
            np.testing.assert_equal(row[metric], expected)
            if original['status'] != 'COMPUTED_PROVISIONAL':
                assert expected is None
                assert row[metric+'_status'] == original['status']
                assert row[metric+'_reason'] == original['reason']
            elif entry[0].get('status') not in (None,'COMPUTED_PROVISIONAL'):
                assert expected is None and row[metric+'_status'] == entry[0]['status']
                assert row[metric+'_reason'] == entry[0]['reason']
            elif expected is None:
                assert metric == 'moving_speed_median'
                assert row[metric+'_status'] == (entry[0].get(metric+'_status') or 'NOT_ESTIMABLE_NO_MOVING_INTERVALS')
            else:
                assert row[metric+'_status'] == 'COMPUTED_PROVISIONAL'
                assert math.isfinite(expected) and expected >= 0
                if metric == 'low_speed_fraction':
                    assert expected <= 1
    return True


CELL_FIELDS = ('task','outcome','metric','scenario_axis','scenario_id','threshold_mm_s','set_kind')


def cell_key(row):
    row = row.get('key', row)
    return tuple(row[name] for name in CELL_FIELDS)


# D018 (post-hoc, user-authorized) covariance tolerance. compare_model has no
# config handle, so these mirror the frozen analysis_config.json
# engineering_tolerance covariance_rtol / covariance_atol / covariance_scale_rtol.
COVARIANCE_RTOL, COVARIANCE_ATOL, COVARIANCE_SCALE_RTOL = 1e-9, 1e-8, 1e-9


def assert_covariance_close(actual, oracle):
    """Elementwise |A-B| <= rtol*|B_ij| + max(atol, scale_rtol*max|B|); B is the independent oracle."""
    a, b = np.asarray(actual, dtype=float), np.asarray(oracle, dtype=float)
    assert a.shape == b.shape, f'COVARIANCE_SHAPE_MISMATCH {a.shape} != {b.shape}'
    assert np.isfinite(a).all() and np.isfinite(b).all(), 'COVARIANCE_NONFINITE'
    scale = float(np.abs(b).max()) if b.size else 0.
    bound = COVARIANCE_RTOL*np.abs(b)+max(COVARIANCE_ATOL, COVARIANCE_SCALE_RTOL*scale)
    ratio = np.abs(a-b)/bound
    if ratio.size and not (ratio <= 1).all():
        worst = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        raise AssertionError(f'COVARIANCE_D018_TOLERANCE max |A-B|/bound={ratio[worst]:.6g} at {tuple(map(int, worst))}; '
                             f'{int((ratio > 1).sum())}/{ratio.size} elements exceed; max|B|={scale:.6g}')


def compare_model(model, expected, oracle):
    for field in ('pre_model_ids', 'recording_ids'):
        assert set(model[field]) == expected[field], 'MODEL_COHORT_'+field
    assert model['n_observations'] == len(expected['rows'])
    assert model['n_subjects'] == len({r['subject'] for r in expected['rows']})
    assert model['family'] == (96 if model['outcome']=='Score' else 144)
    assert model['method_status'] == 'PROVISIONAL' and model['researcher_status_judge'] is None
    assert model['score_gate'] == 'USER_AUTHORIZED_EXPLORATORY_ONLY'
    inferential = model['scenario_axis'] == 'baseline'
    if not inferential:
        assert_no_inference(model)
    assert (oracle is not None) == (model['status']=='ESTIMATED'), 'ESTIMABILITY'
    if oracle is None:
        assert model['beta'] is None and model['partial_r'] is None
        return
    for name in ('beta','partial_r'):
        np.testing.assert_allclose(model[name], oracle[name], rtol=1e-9, atol=1e-9)
    for name in ('rank','parameters','residual_df','clusters_df'):
        assert model[name] == oracle[name]
    assert model['design_columns'] == oracle['design_columns']
    np.testing.assert_allclose([model['coefficients'][name]['estimate'] for name in oracle['design_columns']],
                              oracle['coefficients'], rtol=1e-9, atol=1e-9)
    if inferential:
        assert_covariance_close(model['covariance'], oracle['covariance'])
        for index, name in enumerate(oracle['design_columns']):
            coefficient = model['coefficients'][name]
            np.testing.assert_allclose(coefficient['se'], oracle['se'][index], rtol=1e-9, atol=1e-9)
            for field in ('p','p_bonferroni'):
                if np.isnan(oracle[field][index]):
                    assert coefficient[field] is None
                else:
                    np.testing.assert_allclose(coefficient[field], oracle[field][index], rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose([coefficient['ci_low'],coefficient['ci_high']], oracle['ci'][index], rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose([coefficient['simultaneous_ci_low'],coefficient['simultaneous_ci_high']],
                                      oracle['simultaneous_ci'][index], rtol=1e-9, atol=1e-9)


def sensitivity_oracle(models, sensitivity):
    index = {cell_key(model):model for model in models}
    actual = {cell_key(row):row for row in sensitivity}
    expected_keys = {key for key,model in index.items() if model['scenario_axis']!='baseline'}
    assert len(actual) == len(sensitivity) and set(actual) == expected_keys
    for key in expected_keys:
        row, model = actual[key], index[key]
        reference_key = list(key)
        reference_key[4] = 'min_0.1_gap_0.05' if model['scenario_axis']=='rule_grid' else 'baseline'
        reference = index[tuple(reference_key)]
        a, b = set(model['recording_ids']), set(reference['recording_ids'])
        assert row['same_recordings'] == (a==b)
        assert set(row['added_recording_ids']) == a-b
        assert set(row['removed_recording_ids']) == b-a
        assert row['status'] == model['status'] and row['baseline_status'] == reference['status']
        for field in ('beta','partial_r'):
            np.testing.assert_equal(row[field],model[field])
            np.testing.assert_equal(row['baseline_'+field],reference[field])
            delta = model[field]-reference[field] if model[field] is not None and reference[field] is not None else None
            np.testing.assert_equal(row['delta_'+field],delta)
            sign = int(model[field]>0)-int(model[field]<0) if model[field] is not None else None
            assert row[field+'_sign'] == sign
        assert_no_inference(row)


def presentation_oracle(report, models):
    report = Path(report)
    facts = load(report/'report_facts.json')
    assert facts == load(report/'facts.json')
    assert facts['total_models'] == len(models)
    assert facts['baseline_models'] == sum(m['scenario_axis']=='baseline' for m in models)
    assert facts['stress_models'] == sum(m['scenario_axis']!='baseline' for m in models)
    fields = ('scenario_axis','task','outcome','metric','family','status')
    expected = Counter(tuple(m[field] for field in fields) for m in models)
    actual = {tuple(row[field] for field in fields):row['count'] for row in facts['counts']}
    assert len(actual) == len(facts['counts']) and actual == expected
    roles = {m['analysis_role'] for m in models}
    assert facts['estimated_counts_by_role'] == {role:sum(m['analysis_role']==role and m['status']=='ESTIMATED' for m in models) for role in roles}
    assert facts['nonestimable_counts_by_role'] == {role:sum(m['analysis_role']==role and m['status']!='ESTIMATED' for m in models) for role in roles}
    assert facts['method_status']=='PROVISIONAL' and facts['researcher_status_judge'] is None
    assert facts['score_gate']=='USER_AUTHORIZED_EXPLORATORY_ONLY' and facts['independent_measurement_validated'] is False
    figures = load(report/'figure_manifest.json')
    assert figures and len({f['id'] for f in figures})==len(figures)
    for figure in figures:
        assert {'id','title','png','svg','source_table','nonblank'}.issubset(figure)
        assert figure['nonblank'] is True and figure['title']
        assert source(report,figure['source_table']).is_file()
        with Image.open(source(report,figure['png'])) as png:
            values = np.asarray(png.convert('RGB'))
            assert min(values.shape[:2]) > 20 and np.ptp(values)>0
        svg = ET.parse(source(report,figure['svg'])).getroot()
        assert svg.tag.endswith('svg') and len(list(svg.iter()))>5
    page = (report/'REPORT.html').read_text(encoding='utf-8')
    for link in re.findall(r'(?:href|src)=["\']([^"\']+)["\']',page):
        if not link.startswith(('#','https:','http:','data:','mailto:')):
            assert source(report,link.split('#')[0]).is_file(), 'BROKEN_REPORT_LINK'
    for text in ('PROVISIONAL','USER_AUTHORIZED_EXPLORATORY_ONLY','COMMON','AVAILABLE'):
        assert text in page, 'MISSING_REPORT_LIMITATION_OR_COHORT_LABEL'


def validate(root, out, args, c):
    """Validate a sealed analysis; root wrapper controls the new archive and seal."""
    root, out = Path(root), Path(out)
    report = source(root, args.report)
    verify_archive(report, args.report_seal)
    references_file = report/'references.json' if (report/'references.json').is_file() else report/'refs.json'
    references = load(references_file)
    if (report/'source_manifest.json').is_file():
        preflight = report
    else:
        links = [r for r in references if r['role']=='preflight']
        assert len(links) == 1
        preflight = source(root, links[0]['path'])
        verify_archive(preflight, links[0]['seal_sha256'])
    manifest = load(preflight/'source_manifest.json')
    rows = load(report/'rows.json' if (report/'rows.json').is_file() else preflight/'rows.json')
    recordings = load(preflight/'recordings.json')
    refs = {r['role']:r for r in manifest['references']}
    checks = []
    def check(label, call):
        try:
            call()
        except AssertionError as exc:
            checks.append(dict(check=label, passed=False, failure=str(exc), error=False))
        except Exception as exc:
            checks.append(dict(check=label, passed=False, failure=type(exc).__name__+': '+str(exc), error=True))
        else:
            checks.append(dict(check=label, passed=True, error=False))
    def sources():
        for ref in manifest['references']:
            verify_archive(source(root,ref['path']),ref['seal_sha256'])
        assert c == load(report/'analysis_config.json'), 'CONFIG_CHANGED'
        assert c['judgement']['score_gate'] == 'USER_AUTHORIZED_EXPLORATORY_ONLY'
        assert c['judgement']['researcher_status_judge'] is None
        assert reread_cells(source(root,'All_Score.xlsx')) == manifest['score_cells']
        angle_run = load(source(root,refs['legacy_upstream_angles']['path'])/'run.json')
        assert reread_cells(source(root,angle_run['staging_workbook'])) == manifest['staging_cells']
        for name, before in manifest['inputs_before'].items():
            assert snapshot(source(root,name)) == before
    check('Independent original cells/types/caches/locations, source hashes and sealed references', sources)
    def lineage():
        scores = literal_scores(manifest['score_cells'],manifest['identity_mapping'],c['tasks'])
        jobs = manifest.get('pairing_jobs')
        if jobs is None:
            jobs = load(source(root,refs['legacy_upstream_angles']['path'])/'jobs.json')
        jobs = [j for j in jobs if j['task'] in c['tasks']]
        assert {j['job_id'] for j in jobs} == {r['job_id'] for r in recordings}
        pairs = pairing_oracle(scores,jobs)
        for row in rows:
            score = pairs.get(row['job_id'])
            for endpoint in ENDPOINTS:
                np.testing.assert_equal(row[endpoint],score[endpoint] if score else None)
                assert row[endpoint+'_status'] == (score[endpoint+'_status'] if score else 'UNMATCHED_SCORE')
            if score:
                assert row['score_source']['sheet'] == score['sheet']
                assert row['score_source']['excel_row'] == score['excel_row']
    check('Independent literal endpoints, global identities and exact capture/GridShot pairing', lineage)
    def summaries():
        primary = {name:load(source(root,refs['primary']['path'])/(name+'.json')) for name in ('baseline_summaries','rule_grid')}
        secondary = {name:load(source(root,refs['secondary']['path'])/(name+'.json')) for name in ('marker_sensitivity','filter_sensitivity')}
        normalization_oracle(recordings,rows,primary,secondary,c)
    check('Independent sealed summary values, pointers, placeholders and mother/scenario universe', summaries)
    expected = cohort_oracle(rows,c)
    cohorts = load(report/'cohorts.json')
    cohorts = cohorts['cells'] if isinstance(cohorts,dict) else cohorts
    models = load(report/'models.json')
    diagnostics = load(report/'diagnostics.json')
    diagnostic_index = defaultdict(list)
    for row in diagnostics:
        diagnostic_index[cell_key(row)].append(row)
    def fixed_cells():
        assert len(expected) == len(models) == len(cohorts) == 6480
        assert {cell_key(m) for m in models} == set(expected)
        assert {cell_key(m) for m in cohorts} == set(expected)
        for cell in cohorts:
            oracle = expected[cell_key(cell)]
            assert set(cell['pre_model_ids']) == oracle['pre_model_ids']
            assert set(cell['recording_ids']) == oracle['recording_ids']
    check('Independent fixed families, all 6480 cells and exact COMMON/AVAILABLE memberships', fixed_cells)
    for model in models:
        def replay(model=model):
            key = cell_key(model)
            subset = expected[key]
            oracle = model_oracle(subset['rows'],model['outcome'],model['metric'],model['family'],model['scenario_axis']=='baseline')
            compare_model(model,subset,oracle)
            actual = diagnostic_index[key]
            assert len({r['job_id'] for r in actual}) == len(actual)
            assert {r['job_id'] for r in actual}.issubset(subset['recording_ids'])
            if oracle:
                assert {r['job_id'] for r in actual} == subset['recording_ids']
                by_id = {r['job_id']:r for r in actual}
                ordered = [by_id[r['job_id']] for r in subset['rows']]
                for field in ('fitted','residual','leverage'):
                    np.testing.assert_allclose([r[field] for r in ordered],oracle[field],rtol=1e-9,atol=1e-8)
                for suffix, reference in (('_partial','partial_x'),('_y_partial','partial_y')):
                    np.testing.assert_allclose([r[model['metric']+suffix] for r in ordered],oracle[reference],rtol=1e-9,atol=1e-8)
        check('Independent model/cohort '+repr(cell_key(model)),replay)
    check('Independent effect-only sensitivity values, exact signs and membership deltas',
          lambda:sensitivity_oracle(models,load(report/'sensitivity.json')))
    check('Independent report facts, artifacts, links and exploratory boundary',
          lambda:presentation_oracle(report,models))
    dump(out/'checks.json',checks)
    status = 'PASS_MOTION_TIME_ASSOCIATION_POSTSEAL' if all(r['passed'] for r in checks) else 'FAIL_MOTION_TIME_ASSOCIATION_POSTSEAL'
    run = dict(status=status,report=args.report,report_seal_sha256=args.report_seal,
        method_status='PROVISIONAL',researcher_status_judge=None,
        independent_measurement_validated=False,checks=len(checks),failures=sum(not r['passed'] for r in checks),
        assertion_failures=sum(not r['passed'] and not r['error'] for r in checks),
        errors=sum(r['error'] for r in checks))
    return run
