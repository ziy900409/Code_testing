"""Synthetic known answers and deliberate bad-report rejection for the validator."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
try:
    from .inputs import model_case, normalize_case
except ImportError:
    from inputs import model_case, normalize_case


def must_reject(call, label):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError('VALIDATOR_ACCEPTED_'+label)


def check_validator(v):
    # Production forms the report fixture; v uses a separately built statsmodels
    # design. Its slope/r are also checked against analytic known answers.
    from motion_time_association_models import fit_model
    from motion_time_association_sources import normalize_rows
    frame = model_case(varying_slopes=True)
    frame['job_id'] = ['synthetic_row_'+str(i) for i in range(len(frame))]
    model, _, included = fit_model(frame,'Score','moving_speed_median',family=96)
    model.update(task='LargeFlick',outcome='Score',metric='moving_speed_median',scenario_axis='baseline',
        scenario_id='baseline',threshold_mm_s=1,set_kind='AVAILABLE',
        recording_ids=included.job_id.tolist(),pre_model_ids=included.job_id.tolist())
    expected = dict(rows=included.to_dict('records'),recording_ids=set(included.job_id),pre_model_ids=set(included.job_id))
    oracle = v.model_oracle(expected['rows'],'Score','moving_speed_median',96)
    np.testing.assert_allclose(oracle['beta'],2.,atol=1e-9)
    v.compare_model(model,expected,oracle)
    yield 'independent_model_report_M0'
    for field in ('beta','partial_r','covariance','membership','family'):
        bad = deepcopy(model)
        if field in ('beta','partial_r'):bad[field] += .1
        elif field=='covariance':bad[field][-1][-1] *= .5
        elif field=='membership':bad['recording_ids'] = bad['recording_ids'][1:]
        elif field=='family':bad['family'] = 8
        must_reject(lambda bad=bad:v.compare_model(bad,expected,oracle),field)
        yield 'reject_report_'+field
    # D018 covariance rule via compare_model: |A-B| <= 1e-9|B_ij| + max(1e-8, 1e-9 max|B|).
    k = len(oracle['design_columns'])
    off = np.ones((k,k))-np.eye(k)
    large = np.diag(np.geomspace(1e5,1e9,k))+1e-3*off  # max|B| = 1e9
    small = .5*np.eye(k)+.1*off                          # max|B| < 10: 1e-8 floor governs
    def covariance_pair(a,b):
        bad = deepcopy(model);bad['covariance'] = np.asarray(a,float).tolist()
        v.compare_model(bad,expected,dict(oracle,covariance=np.asarray(b,float)))
    covariance_pair(large+.3*off,large)  # ~0 entries: noise >> 1e-8, << 1e-9*max|B|
    edge = large.copy();edge[-1,-1] += 1.5  # needs both entry (1) and scale (1) terms
    covariance_pair(edge,large)
    yield 'accept_covariance_D018_scale_and_entry_terms'
    edge = small.copy();edge[0,1] += 5e-9
    covariance_pair(edge,small)
    yield 'accept_covariance_D018_floor'
    excess = large.copy();excess[2,3] += 1e-7*1e9
    floor = small.copy();floor[4,4] += 2e-8
    nan = large.copy();nan[0,5] = np.nan
    for label,(a,b) in dict(SCALE_1E_7=(excess,large),FLOOR_2E_8=(floor,small),NAN=(nan,large),
                            SHAPE=(large[:-1,:-1],large)).items():
        must_reject(lambda a=a,b=b:covariance_pair(a,b),'COVARIANCE_D018_'+label)
    yield 'reject_covariance_D018_excess_floor_nonfinite_shape'
    stress, _, _ = fit_model(frame,'Score','moving_speed_median',family=96,inferential=False)
    stress.update({key:model[key] for key in ('task','outcome','metric','scenario_id','threshold_mm_s','set_kind','recording_ids','pre_model_ids')})
    stress['scenario_axis'] = 'filter'
    stress_oracle = v.model_oracle(expected['rows'],'Score','moving_speed_median',96,False)
    v.compare_model(stress,expected,stress_oracle)
    bad = deepcopy(stress);bad['coefficients']['moving_speed_median_W']['p'] = .01
    must_reject(lambda:v.compare_model(bad,expected,stress_oracle),'STRESS_INFERENCE')
    yield 'reject_nested_stress_inference'
    cell = dict(value='=1+2',cache=3.,type='f')
    assert v.endpoint_oracle(cell,'Score') == (None,'MISSING_OR_NONNUMERIC'), 'VALIDATOR_FORMULA_CACHE_USED_AS_SCORE'
    score = dict(subject='synthetic',task='GridShot',condition='B',capture_trial=1)
    job = dict(score,job_id='synthetic_recapture',system='Cortex',capture_trial=4,staging_trial=1)
    assert v.pairing_oracle([score],[job]) == {job['job_id']:score}, 'VALIDATOR_GRIDSHOT_RECAPTURE_NOT_PAIRED_BY_STAGING'
    assert v.pairing_oracle([score,dict(score)],[job]) == {}, 'VALIDATOR_ACCEPTED_DUPLICATE_SCORE_KEY'
    yield 'literal_formula_cache_and_GridShot_recapture_duplicate'
    recordings, p, s, c = normalize_case()
    rows = normalize_rows(recordings,p,s,c)
    assert v.normalization_oracle(recordings,rows,p,s,c), 'VALIDATOR_REJECTED_CORRECT_NORMALIZATION'
    for field in ('value','pointer','mother'):
        bad = deepcopy(rows)
        if field=='value':bad[0]['moving_speed_median'] = 999.
        if field=='pointer':bad[0]['row_source']['row_index'] += 1
        if field=='mother':bad = [r for r in bad if r['job_id']!='synthetic_invalid']
        must_reject(lambda bad=bad:v.normalization_oracle(recordings,bad,p,s,c),field)
        yield 'reject_normalized_'+field


def check_artifacts(v):
    base = dict(task='LargeFlick',outcome='Score',metric='moving_speed_median',threshold_mm_s=1,
        set_kind='AVAILABLE',status='ESTIMATED',family=96,beta=2.,partial_r=.5,
        recording_ids=['synthetic_a','synthetic_b'])
    models = [dict(base,scenario_axis='baseline',scenario_id='baseline',analysis_role='BASELINE_EXPLORATORY'),
              dict(base,scenario_axis='filter',scenario_id='baseline',analysis_role='DESCRIPTIVE_STRESS'),
              dict(base,scenario_axis='filter',scenario_id='cutoff_6',analysis_role='DESCRIPTIVE_STRESS',
                   beta=3.,partial_r=.75,recording_ids=['synthetic_a','synthetic_c'])]
    sensitivity = []
    for model in models[1:]:
        row = {field:model[field] for field in v.CELL_FIELDS}
        row.update(status='ESTIMATED',baseline_status='ESTIMATED',beta=model['beta'],partial_r=model['partial_r'],
            baseline_beta=2.,baseline_partial_r=.5,delta_beta=model['beta']-2.,delta_partial_r=model['partial_r']-.5,
            beta_sign=1,partial_r_sign=1,same_recordings=model['scenario_id']=='baseline',
            added_recording_ids=[] if model['scenario_id']=='baseline' else ['synthetic_c'],
            removed_recording_ids=[] if model['scenario_id']=='baseline' else ['synthetic_b'])
        sensitivity.append(row)
    v.sensitivity_oracle(models,sensitivity)
    bad = deepcopy(sensitivity);bad[-1]['delta_beta'] = 999.
    must_reject(lambda:v.sensitivity_oracle(models,bad),'SENSITIVITY_DELTA')
    yield 'sensitivity_M0_and_wrong_delta_rejected'
    with tempfile.TemporaryDirectory(prefix='association-report-synthetic-') as name:
        out = Path(name)
        facts = dict(total_models=3,baseline_models=1,stress_models=2,
            estimated_counts_by_role=dict(BASELINE_EXPLORATORY=1,DESCRIPTIVE_STRESS=2),
            nonestimable_counts_by_role=dict(BASELINE_EXPLORATORY=0,DESCRIPTIVE_STRESS=0),
            method_status='PROVISIONAL',researcher_status_judge=None,
            score_gate='USER_AUTHORIZED_EXPLORATORY_ONLY',independent_measurement_validated=False,
            counts=[dict(scenario_axis=axis,task='LargeFlick',outcome='Score',metric='moving_speed_median',
                         family=96,status='ESTIMATED',count=count) for axis,count in [('baseline',1),('filter',2)]])
        for filename in ('facts.json','report_facts.json'):
            (out/filename).write_text(json.dumps(facts),encoding='utf-8')
        Image.fromarray(np.repeat(np.arange(32,dtype=np.uint8)[None,:,None],32,axis=0).repeat(3,axis=2)).save(out/'figure.png')
        (out/'figure.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg">'+''.join('<rect x="0" y="0" width="1" height="1"/>' for _ in range(6))+'</svg>',encoding='utf-8')
        (out/'models.csv').write_text('synthetic\n',encoding='utf-8')
        (out/'figure_manifest.json').write_text(json.dumps([dict(id='synthetic',title='Synthetic',png='figure.png',svg='figure.svg',source_table='models.csv',nonblank=True)]),encoding='utf-8')
        html = '<html>PROVISIONAL USER_AUTHORIZED_EXPLORATORY_ONLY COMMON AVAILABLE <img src="figure.png"></html>'
        (out/'REPORT.html').write_text(html,encoding='utf-8')
        v.presentation_oracle(out,models)
        changed = dict(facts,total_models=4)
        for filename in ('facts.json','report_facts.json'):
            (out/filename).write_text(json.dumps(changed),encoding='utf-8')
        must_reject(lambda:v.presentation_oracle(out,models),'REPORT_COUNT')
        yield 'presentation_M0_and_wrong_facts_rejected'
        for filename in ('facts.json','report_facts.json'):
            (out/filename).write_text(json.dumps(facts),encoding='utf-8')
        (out/'REPORT.html').write_text(html+'<a href="missing.csv">bad</a>',encoding='utf-8')
        must_reject(lambda:v.presentation_oracle(out,models),'REPORT_LINK')
        yield 'broken_report_link_rejected'
