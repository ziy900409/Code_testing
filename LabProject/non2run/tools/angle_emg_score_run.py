"""Append-only Asymmetry integration. Real outputs stay in the study root."""
from __future__ import annotations

import argparse
from datetime import datetime
import io
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
import unittest

import numpy as np
import pandas as pd

from angle_emg_score import (KEY, TASKS, CONDITIONS, unique_join, direction, unit_ratio,
                            fit_within, condition_aggregate, between_description)
from asymmetry_exploration import canonical_task, numeric_cell, TASK_SECONDS
from asymmetry_exploration_run import sheet_rows, fields, resources
from cortex_staging_exploration import pair_staging_scores
from reproduction_io import (UNIT, REPO, load, source, sha, snapshot, verify_archive,
                             new_archive, seal, provenance)
from repro_audit import validate_destination

SPEC = UNIT/'verification/angle_emg_score/SPEC.md'
DEFAULTS = dict(angles='cortex_staging_mr_angles_20261202_02',
                pairing='cortex_staging_mr_analysis_20261202_01',
                raw='emg_raw_cohort_20261203_01',
                validation='emg_independent_validation_20261203_01',
                decisions='emg_exploratory_final_20261203_01',
                condition='emg_condition_activity_20261203_02',
                condition_validation='emg_condition_activity_validation_20261203_01',
                audit='emg_source_completeness_20261203_02')


def clean(value):
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def save(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(clean(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def csv(out, name, frame):
    frame.to_csv(out/name, index=False, encoding='utf-8-sig', float_format='%.17g')


def synthetic_validation(out):
    """M0 and independent-module mutations, preserving errors separately from failures."""
    target = UNIT/'tests/test_angle_emg_score.py'
    text = (UNIT/'tools/angle_emg_score.py').read_text(encoding='utf-8')
    mutations = {
        'M0':None,
        'join_ignores_trial':("value = tuple(row[k] for k in keys)", "value = tuple(row[k] for k in keys if k != 'capture_trial')"),
        'condition_sum_instead_mean':("**{c: (c, 'mean') for c in feature_columns}", "**{c: (c, 'sum') for c in feature_columns}"),
        'omit_centering':("f[c+'_W'] = f[c] - f[c+'_mean']", "f[c+'_W'] = f[c]"),
        'invert_EMG_ratio':('np.log2(a / baseline)', 'np.log2(baseline / a)'),
        'wrong_score_direction':('(1 if higher_is_better else -1)', '(-1 if higher_is_better else 1)'),
        'omit_cluster_correction':('(len(levels)/(len(levels)-1) * (n-1)/(n-k))', '(1.)'),
    }
    rows = []
    for label, change in mutations.items():
        with tempfile.TemporaryDirectory(prefix='angle-emg-synthetic-') as tmp:
            code = text
            if change:
                if change[0] not in code: raise ValueError('MUTATION_ANCHOR_ABSENT')
                code = code.replace(*change, 1)
            Path(tmp,'angle_emg_score.py').write_text(code, encoding='utf-8')
            original_module = sys.modules['angle_emg_score']
            try:
                spec=importlib.util.spec_from_file_location('angle_emg_score',Path(tmp,'angle_emg_score.py'))
                module=importlib.util.module_from_spec(spec);sys.modules['angle_emg_score']=module
                spec.loader.exec_module(module)
                test_spec=importlib.util.spec_from_file_location('synthetic_acceptance_'+label,target)
                test_module=importlib.util.module_from_spec(test_spec);test_spec.loader.exec_module(test_module)
                buffer=io.StringIO()
                result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_module))
                rows.append(dict(case=label,exit_code=0 if result.wasSuccessful() else 1,
                    assertion_failures=len(result.failures),errors=len(result.errors),output=buffer.getvalue(),
                    killed_by_assertion=bool(change and result.failures),
                    crash_is_not_kill=bool(result.errors and not result.failures)))
            finally:sys.modules['angle_emg_score']=original_module
            print('SYNTHETIC_CASE_COMPLETE '+label,flush=True)
    save(out/'synthetic_checks_and_mutations.json',rows)
    if rows[0]['exit_code'] or any(not r['killed_by_assertion'] or r['errors'] for r in rows[1:]):
        raise ValueError('SYNTHETIC_ACCEPTANCE_OR_MUTATION_FAILURE')
    print('SYNTHETIC_ACCEPTANCE_AND_MUTATIONS_PASS', flush=True)


def input_stages(root, out, config):
    paths = {k:source(root,'6.Reproducibility/'+v) for k,v in config.items()}
    refs = []
    for role, path in paths.items():
        verify_archive(path)
        refs.append(dict(role=role,path=path.relative_to(root).as_posix(),seal_sha256=sha(path/'FINAL_HASHES.json')))
        print('VERIFIED_INPUT_ARCHIVE '+role, flush=True)
    raw_run = load(paths['raw']/'run.json')
    v = load(paths['validation']/'run.json')
    decision = load(paths['decisions']/'run.json')
    condition = load(paths['condition']/'run.json')
    angle = load(paths['angles']/'run.json')
    pairing = load(paths['pairing']/'run.json')
    if (raw_run['status'] != 'RAW_COHORT_EXPLORATORY_PROCESSING_COMPLETE' or
        v['status'] != 'PASS' or v['raw_seal'] != sha(paths['raw']/'FINAL_HASHES.json') or
        decision['raw_seal_sha256'] != sha(paths['raw']/'FINAL_HASHES.json') or
        condition['status'] != 'CONDITION_ACTIVITY_EXPLORATORY_COMPLETE_PRIMARY_NORMALIZED_UNAVAILABLE' or
        pairing['trial_policy'] != 'capture' or angle['definition'] != 'M-R' or angle['task_seconds'] != TASK_SECONDS):
        raise ValueError('UPSTREAM_STATUS_OR_CROSS_REFERENCE_FAILURE')
    for file in ('independent_checks.json',):
        checks = load(paths['validation']/file)
        if not checks or not all(r['passed'] for r in checks): raise ValueError('UPSTREAM_CHECK_FAILURE')
    checks = load(paths['condition_validation']/'checks.json')
    if not checks or not all(r['passed'] for r in checks): raise ValueError('CONDITION_CHECK_FAILURE')
    selected = load(paths['condition']/'input_archives.json')
    if not any(r['path'] == paths['raw'].relative_to(root).as_posix() and
               r['seal_sha256'] == sha(paths['raw']/'FINAL_HASHES.json') for r in selected):
        raise ValueError('CONDITION_RAW_REFERENCE_MISMATCH')
    save(out/'input_archives.json',refs)
    return paths, refs


def original_hashes(root, out, paths):
    expected = {}
    for role in ('angles','raw'):
        for name, old in load(paths[role]/'inputs_before.json').items():
            if name in expected and expected[name]['sha256'] != old['sha256']:
                raise ValueError('UPSTREAM_SOURCE_HASH_CONFLICT')
            expected[name] = old
    before = {}; revisions=[];conflicts=[]
    for i,(name,old) in enumerate(expected.items(),1):
        current = snapshot(source(root,name))
        if current['sha256'] != old['sha256']:
            if name=='All_Score.xlsx':
                original_cells=load(paths['angles']/'score_cells.json')
                current_cells=sheet_rows(source(root,name))
                equivalent=original_cells==current_cells
                revisions.append(dict(path=name,upstream_snapshot=old,current_snapshot=current,
                    all_source_cells_exactly_equal=equivalent,source_rows=len(current_cells),
                    changed_rows=sum(x!=y for x,y in zip(original_cells,current_cells)),
                    cause='Workbook-byte change cause unknown; no inference about formatting or editing',
                    decision='Read current designated workbook; reuse pairing evidence only with exact cell equality'))
                if not equivalent:conflicts.append(dict(path=name,reason='SCORE_CELL_CHANGE_REQUIRES_NEW_PAIRING_AUDIT'))
            else:conflicts.append(dict(path=name,upstream_snapshot=old,current_snapshot=current,reason='ORIGINAL_SOURCE_CHANGED'))
        before[name] = current
        if i % 100 == 0: print('SOURCE_HASH_CHECKPOINT '+str(i), flush=True)
    save(out/'inputs_before.json',before)
    save(out/'source_revision_audit.json',revisions)
    save(out/'source_conflicts.json',conflicts)
    if conflicts:raise ValueError('ORIGINAL_SOURCE_CONFLICTS_SEE_AUDIT')
    return before


def integrate(root, out, paths):
    jobs = load(paths['angles']/'jobs.json')
    angles = load(paths['angles']/'trial_angles.json')
    mapping = load(paths['angles']/'identity_mapping.json')
    if len(set(mapping.values())) != len(mapping): raise ValueError('IDENTITY_NOT_BIJECTIVE')
    inverse = {v:k for k,v in mapping.items()}
    scores_raw = sheet_rows(source(root,'All_Score.xlsx'))
    stage_name = load(paths['angles']/'run.json')['staging_workbook']
    staging_raw = sheet_rows(source(root,stage_name))
    if scores_raw != load(paths['angles']/'score_cells.json') or staging_raw != load(paths['angles']/'staging_cells.json'):
        raise ValueError('SOURCE_CELLS_CHANGED_SINCE_VERIFIED_PAIRING')
    save(out/'score_cells.json',scores_raw); save(out/'staging_cells.json',staging_raw)
    save(out/'identity_mapping.json',mapping)
    scores = []
    for row in scores_raw:
        f = fields(row)
        if f['subject'] not in mapping or canonical_task(f['task']) != canonical_task(row['sheet']):
            raise ValueError('SCORE_IDENTITY_OR_TASK_CONFLICT')
        scores.append(dict(subject=mapping[f['subject']],task=canonical_task(row['sheet']),
            condition=f['mouse'],score_trial=f['trial'],Score=numeric_cell(row['cells'].get('Score')),
            score_source=dict(workbook='All_Score.xlsx',sha256=sha(source(root,'All_Score.xlsx')),**row)))
    # Explicitly verify that this source really contains recording-level trial labels.
    if any(s['score_trial'] is None for s in scores): raise ValueError('CONDITION_SCORE_REQUIRES_AGGREGATION')
    pairs, score_failures, unmatched = pair_staging_scores(scores,jobs,'capture')
    prior = load(paths['pairing']/'pairs.json')
    def fingerprint(p):
        return (p['motion']['job_id'],p['score']['subject'],p['score']['score_trial'],
                p['score']['score_source']['sheet'],p['score']['score_source']['excel_row'])
    if sorted(map(fingerprint,pairs)) != sorted(map(fingerprint,prior)):
        raise ValueError('FRESH_PAIRING_DIFFERS_FROM_VERIFIED_POLICY')
    by_score = {}
    for pair in pairs:
        j,s = pair['motion'],pair['score']
        if j['job_id'] in by_score: raise ValueError('RECORDING_HAS_MULTIPLE_SCORES')
        by_score[j['job_id']] = pair
    save(out/'score_pair_failures.json',score_failures); save(out/'unmatched_score_recordings.json',unmatched)
    angle_failures = {r['pair']['motion']['job_id']:r['reason'] for r in load(paths['angles']/'angle_failures.json')}
    angle_matches, audit = unique_join([dict(j,trial=j['job_id']) for j in jobs], angles, KEY)
    save(out/'angle_join_audit.json',audit)
    # jobs are the master universe; ambiguity can never expand this universe.
    if len({j['job_id'] for j in jobs}) != len(jobs): raise ValueError('DUPLICATE_MASTER_RECORDING')
    if any(r['status'] not in ('MATCHED','LEFT_ONLY') for r in audit): raise ValueError('AMBIGUOUS_ANGLE_KEYS')
    angle_by = {}
    for j,a in angle_matches:
        src = a['motion_source']; lo = j['start_1based']-1
        if (a['trial'] != j['job_id'] or src['path'] != j['path'] or src['sha256'] != j['sha256'] or
            src['raw_indices'] != [lo,lo+round(src['fs']*TASK_SECONDS[j['task']])] or a['seconds'] != TASK_SECONDS[j['task']]):
            raise ValueError('ANGLE_SOURCE_OR_WINDOW_CONFLICT')
        angle_by[j['job_id']] = a
    base = []
    for j in jobs:
        a = angle_by.get(j['job_id']); pair = by_score.get(j['job_id']); s = pair['score'] if pair else None
        stage = j.get('staging_evidence')
        row = dict(subject=j['subject'],score_subject=inverse[j['subject']],system=j['system'],task=j['task'],
            condition=j['condition'],trial=j['job_id'],capture_trial=j['capture_trial'],staging_trial=j['staging_trial'],
            score_trial=s['score_trial'] if s else None,score_trial_policy=pair['motion']['score_trial_policy'] if pair else None,
            motion_path=j['path'],motion_sha256=j['sha256'],motion_start_1based=j['start_1based'],
            analysis_seconds=TASK_SECONDS[j['task']],angle=a['mean_angle'] if a else None,
            angle_sd=a['sd_angle'] if a else None,angle_status='VALID' if a else angle_failures.get(j['job_id'],'ANGLE_UNAVAILABLE'),
            angle_unit='degree',angle_source=a['motion_source'] if a else None,
            Score=s['Score'] if s else None,score_better=direction(s['Score'] if s else None,True),
            score_status='VALID' if s and s['Score'] is not None else 'MISSING_OR_NONNUMERIC_SCORE',
            score_source=s['score_source'] if s else None,score_grain='recording_trial',score_direction_formula='score_better = Score',
            score_unit='workbook original score units; algorithm not documented',
            score_duration_seconds=None,score_time_status='ACTUAL_SCORING_DURATION_UNCONFIRMED',
            staging_evidence=stage)
        base.append(row)
    base = pd.DataFrame(base)
    raw = load(paths['raw']/'trial_channel_results.json'); lineage = load(paths['raw']/'trial_lineage.json')
    line_by = {r['trial']:r for r in lineage}
    if len(line_by) != len(lineage) or set(line_by) != set(base.trial): raise ValueError('RAW_MASTER_UNIVERSE_MISMATCH')
    ranking = pd.read_csv(paths['condition']/'candidate_ranking.csv').sort_values('rank')
    selected = ranking[ranking.candidate].head(3).muscle.tolist()
    if len(selected) != 3: raise ValueError('THREE_PRESPECIFIED_CANDIDATES_REQUIRED')
    csv(out,'selected_muscles.csv',ranking[ranking.muscle.isin(selected)])
    supplement = load(paths['condition']/'researcher_supplement.json')
    save(out/'source_selection.json',dict(selected='Uniform twelve-person raw RMS, not legacy summaries',
        angle='Verified M-R mean with fresh source/key/window equality', selected_muscles=selected,
        selection='Same-data B-comparison ranking; exploratory, not independently validated',
        channel_evidence=supplement,formal_MVC_available=False,
        score_direction='Higher is better, confirmed by researcher in this session',
        score_duration='Unknown; no imputed 20/150-second scoring duration'))
    shutil.copyfile(paths['condition']/'sensor_mapping.csv',out/'sensor_mapping.csv')
    shutil.copyfile(paths['condition']/'instrument_participant_batch.csv',out/'instrument_participant_batch.csv')
    rows = []; emg_audit=[]
    for muscle in selected:
        channel = [r for r in raw if r['muscle'] == muscle]
        matches, checks = unique_join(base.to_dict('records'),channel,KEY)
        emg_audit.extend([dict(r,muscle=muscle) for r in checks])
        if len(matches) != len(base): raise ValueError('EMG_CHANNEL_MASTER_KEY_NOT_ONE_TO_ONE')
        for b,r in matches:
            l = line_by[b['trial']]
            if (r['trial'] != b['trial'] or l['motion_source']['sha256'] != b['motion_sha256'] or
                l['motion_source']['path'] != b['motion_path'] or l['start_1based'] != b['motion_start_1based'] or
                r['source_path'] != l['emg_source']['path'] or r['source_sha256'] != l['emg_source']['sha256']):
                raise ValueError('EMG_IDENTITY_OR_RECORDING_SOURCE_CONFLICT')
            valid = r['status'] == 'VALID_RAW_AMPLITUDE'
            if valid and (r['duration_seconds'] != b['analysis_seconds'] or
                not np.isclose(l['emg_interval_seconds'][1]-l['emg_interval_seconds'][0],b['analysis_seconds'],rtol=0,atol=1e-8)):
                raise ValueError('EMG_ANALYSIS_INTERVAL_CONFLICT')
            if b['angle'] is not None and pd.notna(b['angle']) and valid:
                if r['angle_mean_degrees'] is None or not np.isclose(r['angle_mean_degrees'],b['angle'],rtol=0,atol=1e-10):
                    raise ValueError('PINNED_EMG_ANGLE_VALUE_CONFLICT')
            rows.append(dict(b,muscle=muscle,rms=r.get('rms') if valid else None,unit=r.get('unit'),
                emg_status=r['status'],emg_reason=r.get('reason'),raw_channel=r.get('raw_channel'),
                emg_source_path=r['source_path'],emg_source_sha256=r['source_sha256'],
                emg_start_seconds=r.get('emg_start_seconds'),emg_raw_start=r.get('raw_start'),emg_raw_stop=r.get('raw_stop'),
                emg_fs=r.get('rate_hz'),synchronization='Vicon co-recorded; first sample task origin confirmed' if b['system']=='Vicon'
                else 'Cortex trigger mapping provisional; delay/drift not recorded',
                normalization='NO_CONFIRMED_PERCENT_MVC',possible_flatline=r.get('possible_flatline'),
                historic_notch_rms=r.get('historic_notch_rms'),edge_trim_rms=r.get('edge_trim_rms'),
                emg_interval_seconds=l.get('emg_interval_seconds'),synchronization_evidence=l['synchronization']))
    frame = pd.DataFrame(rows)
    if len(frame) != len(base)*len(selected): raise ValueError('INTEGRATION_ROW_INFLATION')
    frame = add_emg_ratio(frame,'rms')
    save(out/'emg_join_audit.json',emg_audit)
    save(out/'integrated_recordings.json',base.to_dict('records'))
    save(out/'integrated_trial_channels.json',frame.to_dict('records'))
    csv(out,'integrated_recordings.csv',pd.json_normalize(clean(base.to_dict('records'))))
    csv(out,'integrated_trial_channels.csv',pd.json_normalize(clean(frame.to_dict('records'))))
    csv(out,'join_uniqueness.csv',pd.DataFrame(audit+emg_audit))
    return base,frame,selected


def add_emg_ratio(frame, metric):
    f = frame.copy(); f['emg'] = np.nan; f['B_reference_rms'] = np.nan; f['emg_ratio_status'] = 'NO_VALID_B_REFERENCE'
    for _,g in f.groupby(['subject','task','muscle']):
        valid = g[(g.emg_status=='VALID_RAW_AMPLITUDE') & g[metric].notna() & (g[metric] > 0)]
        b = valid[valid.condition=='B']
        if not len(b) or valid.unit.nunique(dropna=False) != 1: continue
        baseline = float(b[metric].mean())
        f.loc[valid.index,'B_reference_rms'] = baseline
        f.loc[valid.index,'emg'] = unit_ratio(valid[metric],baseline)
        f.loc[valid.index,'emg_ratio_status'] = 'EXPLORATORY_LOG2_RMS_OVER_PERSON_TASK_MUSCLE_B'
    return f


def analyse(out, base, frame, selected):
    all_models={}; summary=[]; diagnostics=[]; loo=[]; sensitivities=[]; between=[]; person_means=[]; exclusions=[]; flows=[]
    subset_dir=out/'subsets';subset_dir.mkdir()
    for task in TASKS:
        b = base[base.task==task].copy()
        A = b.dropna(subset=['angle','score_better']).copy()
        csv(subset_dir,task+'_A_angle_score.csv',pd.json_normalize(clean(A.to_dict('records'))))
        flows.append(dict(task=task,muscle='ALL',recordings=len(b),people=b.subject.nunique(),
            valid_angles=int(b.angle.notna().sum()),valid_scores=int(b.score_better.notna().sum()),
            A_observations=len(A),A_people=A.subject.nunique()))
        groups=[('A','ALL',A,'score_better',['angle'],4)]
        for muscle in selected:
            f = frame[(frame.task==task)&(frame.muscle==muscle)].copy()
            B = f.dropna(subset=['angle','emg']); C = f.dropna(subset=['angle','emg','score_better'])
            for label,sub in [('B_angle_emg',B),('C_complete',C)]:
                csv(subset_dir,task+'_'+label+'_'+str(selected.index(muscle)+1)+'.csv',pd.json_normalize(clean(sub.to_dict('records'))))
            flows.append(dict(task=task,muscle=muscle,recordings=len(f),people=f.subject.nunique(),
                valid_emg=int(f.emg.notna().sum()),B_observations=len(B),B_people=B.subject.nunique(),
                C_observations=len(C),C_people=C.subject.nunique()))
            groups += [('B',muscle,B,'emg',['angle'],12),('C',muscle,C,'score_better',['angle','emg'],12)]
            for row in f.to_dict('records'):
                for analysis,fields_needed in [('A',['angle','score_better']),('B',['angle','emg']),('C',['angle','emg','score_better'])]:
                    if analysis=='A':continue
                    missing=[x for x in fields_needed if pd.isna(row[x])]
                    if missing: exclusions.append(dict(task=task,muscle=muscle,analysis=analysis,subject=row['subject'],trial=row['trial'],
                        reason='MISSING_'+','.join(missing),angle_status=row['angle_status'],score_status=row['score_status'],
                        emg_status=row['emg_status'],emg_reason=row['emg_reason'],ratio_status=row['emg_ratio_status']))
        for row in b[b.angle.isna()|b.score_better.isna()].to_dict('records'):
            exclusions.append(dict(task=task,muscle='ALL',analysis='A',subject=row['subject'],trial=row['trial'],
                reason='MISSING_ANGLE_OR_SCORE',angle_status=row['angle_status'],score_status=row['score_status']))
        for label,muscle,sub,y,x,family in groups:
            key=task+'/'+label+'/'+muscle
            model,diag=fit_within(sub,y,x,family)
            all_models[key]=model
            focus='emg' if label=='C' else 'angle'
            coeff=model.get('coefficients',{}).get(focus+'_W',{})
            row=dict(task=task,analysis=label,muscle=muscle,status=model['status'],reason=model.get('reason'),
                n_subjects=model['n_subjects'],n_observations=model['n_observations'],family=family,
                predictor=focus,outcome=y,**coeff)
            if coeff:
                scale=np.log2(1.1) if label=='C' else 5.
                row.update(display_scale=scale,scaled_beta=coeff['estimate']*scale,
                           scaled_ci_low=coeff['ci_low']*scale,scaled_ci_high=coeff['ci_high']*scale,
                           effect_unit='Score per 10% RMS increase' if label=='C' else 'log2 RMS ratio per 5 deg' if label=='B' else 'Score per 5 deg')
                if label=='B':row.update(RMS_ratio_per_5deg=2**(5*coeff['estimate']),
                    RMS_ratio_ci_low=2**(5*coeff['ci_low']),RMS_ratio_ci_high=2**(5*coeff['ci_high']))
            summary.append(row)
            if len(diag):
                diagnostics.extend(diag.assign(model_key=key,analysis=label).to_dict('records'))
            if label=='C':
                baseline,_=fit_within(sub,y,['angle'],family)
                all_models[key+'/same_sample_without_EMG']=baseline
                all_models[key]['same_sample_base_status']=baseline['status']
                if baseline['status']=='EXPLORATORY_CR1_T' and model['status']=='EXPLORATORY_CR1_T':
                    model['in_sample_SSE_reduction']=baseline['residual_sse']-model['residual_sse']
                    model['SSE_interpretation']='Descriptive training fit only; not validated prediction improvement or mediation'
            desc,cells=between_description(sub,y,focus)
            between.append(dict(task=task,analysis=label,muscle=muscle,**desc))
            person_means.extend(cells.assign(task=task,analysis=label,muscle=muscle).to_dict('records'))
            for subject in sorted(sub.subject.unique()):
                r,_=fit_within(sub[sub.subject!=subject],y,x,family)
                c=r.get('coefficients',{}).get(focus+'_W',{})
                loo.append(dict(task=task,analysis=label,muscle=muscle,omitted_subject=subject,
                    status=r['status'],n_subjects=r['n_subjects'],estimate=c.get('estimate'),
                    direction_reversed=(c['estimate']*coeff['estimate']<0) if c and coeff else None))
            variants={'condition_cell_mean':condition_aggregate(sub,[y,*x])}
            for system in ('Vicon','Cortex'): variants['instrument_'+system]=sub[sub.system==system].copy()
            if label!='A':
                f=frame[(frame.task==task)&(frame.muscle==muscle)]
                for name in ('historic_notch_rms','edge_trim_rms'):
                    v=add_emg_ratio(f,name).dropna(subset=[y,*x])
                    variants[name]=v
                variants['exclude_existing_flatline']=sub[sub.possible_flatline != True]
            for variant,v in variants.items():
                r,_=fit_within(v,y,x,family)
                c=r.get('coefficients',{}).get(focus+'_W',{})
                sensitivities.append(dict(task=task,analysis=label,muscle=muscle,variant=variant,status=r['status'],
                    n_subjects=r['n_subjects'],n_observations=r['n_observations'],estimate=c.get('estimate'),
                    ci_low=c.get('ci_low'),ci_high=c.get('ci_high'),reason=r.get('reason'),
                    same_recording_membership={t for value in v.trial for t in value.split('|')}==set(sub.trial),
                    direction_reversed=(c['estimate']*coeff['estimate']<0) if c and coeff else None))
        print('MODELS_AND_SENSITIVITIES_COMPLETE '+task, flush=True)
    save(out/'models.json',all_models)
    outputs=dict(model_summary=summary,model_diagnostics=diagnostics,leave_one_subject_out=loo,
                 sensitivity=sensitivities,between_person_descriptive=between,person_means=person_means,
                 exclusions=exclusions,flow_counts=flows)
    result={k:pd.DataFrame(v) for k,v in outputs.items()}
    for name,f in result.items():
        csv(out,name+'.csv',pd.json_normalize(clean(f.to_dict('records'))))
    for name in ('angle','score_better','rms','emg'):
        data=base if name in ('angle','score_better') else frame
        keys=['task','system']+(['muscle'] if name in ('rms','emg') else [])
        csv(out,'eda_'+name+'.csv',data.groupby(keys)[name].describe().reset_index())
    return result,all_models


def run(args):
    root=args.data_root.absolute()
    validate_destination(root,args.output)
    out=new_archive(root,args.output)
    try:
        config=dict(DEFAULTS)
        if args.prior_attempt:
            prior=source(root,args.prior_attempt)
            if not (prior/'INCOMPLETE').exists():raise ValueError('PRIOR_ATTEMPT_NOT_INCOMPLETE')
            save(out/'prior_attempt.json',dict(path=args.prior_attempt,
                files={p.relative_to(prior).as_posix():sha(p) for p in prior.rglob('*') if p.is_file()},
                resolution='Prior bytes preserved; capture trial text/integer representations normalize to validated positive ASCII integer keys while raw fields remain unchanged. Current score workbook byte revision requires exact source-cell equality.'))
        save(out/'config.json',dict(stages=config,analysis_date='2026-12-03',score_higher_is_better=True,
            score_duration_seconds=None,model='FE_CR1_t_Gminus1',min_people=6,VIF_max=20,
            comparison_families=dict(A=4,B=12,C=12),causal_mediation=False,
            methods_status='PROVISIONAL_EXPLORATORY',parameters_frozen_before_results=True))
        save(out/'resources.json',resources(root))
        shutil.copyfile(SPEC,out/'SPEC.md')
        code=out/'code';code.mkdir()
        for path in sorted((UNIT/'tools').glob('*.py')):
            shutil.copyfile(path,code/path.name)
        shutil.copyfile(UNIT/'tests/test_angle_emg_score.py',code/'test_angle_emg_score.py')
        save(out/'code_version.json',provenance())
        synthetic_validation(out)
        paths,refs=input_stages(root,out,config)
        before=original_hashes(root,out,paths)
        base,frame,selected=integrate(root,out,paths)
        tables,models=analyse(out,base,frame,selected)
        from angle_emg_score_report import make_figures, write_report, validate_outputs
        pictures=make_figures(out,base,frame,selected,tables,models)
        write_report(out,base,frame,selected,tables,models,pictures)
        checks=validate_outputs(out,base,frame,tables,models,pictures)
        save(out/'output_acceptance.json',checks)
        if not all(c['passed'] for c in checks): raise ValueError('OUTPUT_ACCEPTANCE_FAILURE')
        print('FINAL_SOURCE_AND_ARCHIVE_INVARIANCE_CHECK',flush=True)
        after={}
        for i,name in enumerate(before,1):
            after[name]=snapshot(source(root,name))
            if after[name]!=before[name]:raise ValueError('INPUT_CHANGED_DURING_ANALYSIS')
            if i%100==0:print('FINAL_HASH_CHECKPOINT '+str(i),flush=True)
        save(out/'inputs_after.json',after)
        for ref in refs:verify_archive(source(root,ref['path']),ref['seal_sha256'])
        tool_changed=[p.name for p in (UNIT/'tools').glob('*.py') if sha(p)!=sha(code/p.name)]
        if tool_changed:raise ValueError('ANALYSIS_CODE_CHANGED_DURING_RUN')
        save(out/'run.json',dict(status='EXPLORATORY_INTEGRATION_COMPLETE_WITH_MVC_AND_TIMING_LIMITS',
            completed_at=datetime.now().astimezone().isoformat(),analysis_date='2026-12-03',
            independent_people=int(base.subject.nunique()),recordings=len(base),selected_muscles=selected,
            formal_percent_MVC_available=False,score_direction_confirmed=True,score_time_window_confirmed=False,
            source_invariance=True,old_archives_invariance=True,synthetic_acceptance=True,
            output_acceptance=True,figures=len(pictures),models=len(tables['model_summary']),
            method_judge='PROVISIONAL',causal_claim=False,mediation_analysis=False))
        command = f"& '{sys.executable}' -B '{UNIT/'tools/angle_emg_score_run.py'}' --data-root '{root}' --output (Join-Path '{root}' '6.Reproducibility/angle_emg_score_REPLAY_NEW_NAME')\n"
        (out/'RUN.ps1').write_text(command,encoding='utf-8-sig')
        seal(out);print('SEALED_INTEGRATION_REPORT_COMPLETE',flush=True)
        return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_INTEGRATION_STAGE_SEE_RESEARCH_FAILURE_LOG',flush=True)
        return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prior-attempt');a=p.parse_args()
    try:return run(a)
    except Exception:
        print('INTEGRATION_REJECTED_BEFORE_START',flush=True);return 2


if __name__=='__main__':raise SystemExit(main())
