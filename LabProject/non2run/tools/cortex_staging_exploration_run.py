"""Incremental stage-sheet integration; reuse pinned angles, never rewrite study archives."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import traceback

import numpy as np
import pandas as pd

from asymmetry_exploration import TASK_SECONDS,canonical_task,numeric_cell,endpoint_cells
from asymmetry_emg_semantics import correct_labels
from asymmetry_exploration_run import (save,sheet_rows,fields,record_input,calculate_angles,
    performance_analysis,legacy_emg,emg_analysis,plots,report,resources)
from cortex_staging_exploration import build_staging_jobs,pair_staging_scores
from finger_mr_angle import FILTER
from reproduction_io import (UNIT,load,source,snapshot,sha,new_archive,verify_archive,seal,
    provenance,ReproductionError)
from repro_audit import validate_destination


def reference(root,path):
    p=source(root,str(path.absolute().relative_to(root)));verify_archive(p)
    return p,dict(path=p.relative_to(root).as_posix(),seal_sha256=sha(p/'FINAL_HASHES.json'))


def unchanged(root,inputs):
    after={k:snapshot(source(root,k)) for k in inputs}
    if after!=inputs:raise ReproductionError('INPUT_CHANGED')
    return after


def source_stage(root,out,staging,previous):
    prior,ref=reference(root,previous);state=load(prior/'run.json')
    if state['definition']!='M-R' or state['filter']!=FILTER or state['task_seconds']!=TASK_SECONDS:
        raise ReproductionError('PRIOR_ANGLE_PROTOCOL_DIFFERS')
    inputs={}
    staging_name=str(staging.absolute().relative_to(root)).replace('\\','/')
    record_input(root,inputs,staging_name)
    stage_rows=sheet_rows(source(root,staging_name));save(out/'staging_cells.json',stage_rows)
    record_input(root,inputs,'All_Score.xlsx');score_rows=sheet_rows(source(root,'All_Score.xlsx'))
    save(out/'score_cells.json',score_rows)
    subjects={fields(r)['subject'] for r in score_rows}
    old_map=load(prior/'identity_mapping.json')
    cohort_name='6.Reproducibility/integration_20261201_01/cohort_manifest.json'
    cohort_pin=next(x for x in state['prior_archives'] if x['path']=='6.Reproducibility/integration_20261201_01')
    verify_archive(root/cohort_pin['path'],cohort_pin['seal_sha256'])
    record_input(root,inputs,cohort_name)
    jobs,mapping,ignored=build_staging_jobs(stage_rows,load(source(root,cohort_name))['jobs'],subjects,old_map)
    if set(mapping)!=subjects:raise ReproductionError('SCORE_IDENTITIES_NOT_FULLY_COVERED')
    expected_cortex={s for s,identity in old_map.items() if identity.startswith('Cortex:')}
    if {j['score_subject'] for j in jobs if j['system']=='Cortex'}!=expected_cortex:
        raise ReproductionError('STAGING_DOES_NOT_COVER_EXISTING_CORTEX_COHORT')
    save(out/'identity_mapping.json',mapping);save(out/'jobs.json',jobs);save(out/'ignored_staging_rows.json',ignored)
    save(out/'resources.json',resources(root))
    old={r['trial']:r for r in load(prior/'trial_metrics.json')}
    old_checks={r['trial']:r for r in load(prior/'angle_oracle_checks.json')}
    reused=[];todo=[];reuse_checks=[]
    for j in jobs:
        record_input(root,inputs,j['path'],j['sha256'])
        r=old.get(j['job_id'])
        if r is not None:
            src=r['motion_source'];lo=j['start_1based']-1;hi=lo+round(src['fs']*TASK_SECONDS[j['task']])
            same=(r['subject']==j['subject'] and r['task']==j['task'] and r['condition']==j['condition']
                  and src['path']==j['path'] and src['sha256']==j['sha256']
                  and src['raw_indices']==[lo,hi] and r['seconds']==TASK_SECONDS[j['task']])
            if same:
                check=old_checks[j['job_id']]
                if not check['passed']:raise ReproductionError('OLD_ANGLE_ORACLE_NOT_PASSED')
                with np.load(prior/'signals'/(j['job_id']+'.npz')) as data:
                    np.testing.assert_allclose([data['angles'].mean(),data['angles'].std(ddof=0)],
                                               [r['mean_angle'],r['sd_angle']],atol=1e-10,rtol=1e-10)
                    np.testing.assert_array_equal(data['raw_indices'],[lo,hi])
                value=deepcopy(r)
                for name in ('Score','accuracy','hitcount'):value[name]=None
                value['score_source']=dict(status='NOT_JOINED_AT_ANGLE_STAGE')
                value['staging_trial']=j['staging_trial']
                reused.append(value);reuse_checks.append(dict(trial=j['job_id'],passed=True,
                    basis='Pinned prior raw/BA oracle plus current array mean/SD and source/window equality',
                    prior_archive=ref,prior_check=check));continue
        dummy=dict(Score=None,accuracy=None,hitcount=None,score_source=dict(status='NOT_JOINED_AT_ANGLE_STAGE'))
        todo.append(dict(motion=j,score=dummy))
    new=out/'new_angles';new.mkdir()
    fresh=calculate_angles(root,new,todo,inputs)
    metrics=reused+fresh
    checks=reuse_checks+load(new/'angle_oracle_checks.json')
    save(out/'trial_angles.json',metrics);save(out/'reuse_checks.json',reuse_checks)
    save(out/'angle_oracle_checks.json',checks);save(out/'angle_failures.json',load(new/'angle_failures.json'))
    save(out/'inputs_before.json',inputs);save(out/'inputs_after.json',unchanged(root,inputs))
    verify_archive(prior,ref['seal_sha256']);verify_archive(root/cohort_pin['path'],cohort_pin['seal_sha256'])
    save(out/'run.json',dict(status='ANGLES_AND_WORKSHEET_IDENTITY_VERIFIED_SCORE_POLICY_PENDING',
        definition='M-R',task_seconds=TASK_SECONDS,filter=FILTER,staging_workbook=staging_name,
        reused_trials=len(reused),new_angle_trials=len(fresh),failed_angle_trials=len(todo)-len(fresh),
        selected_jobs=len(jobs),score_trial_policy='PENDING_RESEARCHER',prior_archives=[ref,cohort_pin],
        source_invariance=True,provenance=provenance(),method_judge='PROVISIONAL'))


def analysis_stage(root,out,angles,previous_report,policy):
    angle,ar=reference(root,angles);prior,pr=reference(root,previous_report)
    state=load(angle/'run.json');inputs=load(angle/'inputs_before.json')
    unchanged(root,inputs)
    jobs=load(angle/'jobs.json');mapping=load(angle/'identity_mapping.json');raw=load(angle/'score_cells.json')
    scores=[]
    for row in raw:
        f=fields(row);task=canonical_task(row['sheet'])
        if canonical_task(f['task'])!=task:raise ReproductionError('SCORE_TASK_CONFLICT')
        scores.append(dict(subject=mapping[f['subject']],task=task,condition=f['mouse'],score_trial=f['trial'],
            Score=numeric_cell(row['cells'].get('Score')),accuracy=numeric_cell(row['cells'].get('accuracy')),
            hitcount=numeric_cell(row['cells'].get('hittcount')),
            score_source=dict(workbook='All_Score.xlsx',sha256=inputs['All_Score.xlsx']['sha256'],**row)))
    pairs,failures,unmatched=pair_staging_scores(scores,jobs,policy)
    save(out/'pairs.json',pairs);save(out/'pair_failures.json',failures);save(out/'unmatched_motion.json',unmatched)
    for name in ('score_cells.json','identity_mapping.json','staging_cells.json','angle_oracle_checks.json','angle_failures.json'):
        shutil.copyfile(angle/name,out/name)
    cache={r['trial']:r for r in load(angle/'trial_angles.json')};metrics=[]
    for p in pairs:
        j,s=p['motion'],p['score'];r=cache.get(j['job_id'])
        if r is None:continue
        value=deepcopy(r)
        for field in ('Score','accuracy','hitcount','score_source'):value[field]=s[field]
        value.update(score_trial=s['score_trial'],staging_trial=j['staging_trial'],
                     capture_trial=j['capture_trial'],score_trial_policy=j['score_trial_policy'],
                     staging_evidence=j.get('staging_evidence'))
        metrics.append(value)
    save(out/'trial_metrics.json',metrics)
    pd.json_normalize(metrics).to_csv(out/'trial_metrics.csv',encoding='utf-8-sig',index=False)
    old_mr={r['trial']:r for r in load(prior/'trial_metrics.json') if r['task']=='SmallFlick'}
    mr_checks=[]
    for r in metrics:
        if r['task']=='SmallFlick' and r['trial'] in old_mr:
            old=old_mr[r['trial']]
            np.testing.assert_allclose([r['mean_angle'],r['sd_angle']],
                                       [old['mean_angle'],old['sd_angle']],atol=1e-10,rtol=1e-10)
            mr_checks.append(dict(trial=r['trial'],passed=True))
    save(out/'prior_mr_comparison.json',mr_checks)
    flat,tables,models,cohorts=performance_analysis(out,metrics,scores)
    values,flags=legacy_emg(root,out,jobs,inputs)
    old_values=load(prior/'legacy_emg_trial_values.json');old_cohorts=load(prior/'emg_cohorts.json')
    reuse=values==old_values;membership=[]
    for key,v in values.items():
        task=key.split('/')[0]
        _,c=endpoint_cells([r for r in metrics if r['task']==task],'unused',v)
        old=old_cohorts.get(key,{})
        same=all(c.get(k)==old.get(k) for k in ('included_subjects','included_trials','all_available_cells'))
        membership.append(dict(metric=key,complete_cell_values_and_trials_equal=same));reuse &= same
    save(out/'emg_reuse_checks.json',membership)
    if reuse:
        for name in ('emg_models.json','emg_cohorts.json','emg_joint_oracle_checks.json','emg_summary.csv'):
            shutil.copyfile(prior/name,out/name)
        frame=pd.read_csv(out/'emg_summary.csv')
        emgflat=frame.astype(object).where(pd.notna(frame),None).to_dict('records')
    else:emgflat=emg_analysis(out,metrics,values)
    plots(out,flat,tables,models,emgflat)
    comparison=dict(reused_angle_stage=ar,angles_reused_only_when_source_and_window_equal=True,
                    checked=len(mr_checks),passed=True)
    report(out,flat,cohorts,emgflat,metrics,pairs,flags,comparison)
    note=(f'本輪依研究者指定0327工作簿，以分頁名稱對應All_Score受試者。Cortex試次採{policy}政策；'
          'GridShot採分期表的唯一任務Trial。capture_trial、staging_trial、score_trial與原cells全部保留。'
          '未按列序移位或補分數；分期表的非研究對象分頁不納入。')
    for name in ('REPORT.md','REPORT.html'):
        p=out/name;text=p.read_text(encoding='utf-8')
        text=('# Cortex分期對照更新\n\n'+note+'\n\n'+text) if name.endswith('.md') else text.replace('<h1>','<p>'+note+'</p><h1>',1)
        p.write_text(text,encoding='utf-8')
    save(out/'inputs_before.json',inputs);save(out/'inputs_after.json',unchanged(root,inputs))
    verify_archive(angle,ar['seal_sha256']);verify_archive(prior,pr['seal_sha256'])
    save(out/'run.json',dict(status='EXPLORATORY_WITH_AUTHORITATIVE_CORTEX_WORKSHEET_MAPPING',
        definition='M-R',task_seconds=TASK_SECONDS,filter=FILTER,trial_policy=policy,
        staging_workbook=state['staging_workbook'],staging_sheet_identity='Researcher explicitly confirmed',
        prior_archives=[ar,pr],emg_models_reused=bool(reuse),emg_input_invariance=bool(reuse),
        source_invariance=True,provenance=provenance(),method_judge='PROVISIONAL',causal_claim='NOT_SUPPORTED'))


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('action',choices=('angles','analyse'))
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--staging',type=Path);p.add_argument('--previous',type=Path)
    p.add_argument('--angles',type=Path);p.add_argument('--previous-report',type=Path)
    p.add_argument('--prior-attempt',type=Path)
    p.add_argument('--trial-policy',choices=('capture','staging'));a=p.parse_args(argv);root=a.data_root.absolute()
    try:validate_destination(root,a.output);out=new_archive(root,a.output)
    except Exception:print('STAGING_UPDATE_REJECTED_BEFORE_START');return 2
    try:
        if a.prior_attempt:
            old=source(root,str(a.prior_attempt.absolute().relative_to(root)))
            save(out/'prior_attempt.json',dict(path=old.relative_to(root).as_posix(),
                files={x.relative_to(old).as_posix():sha(x) for x in old.rglob('*') if x.is_file()}))
        shutil.copyfile(UNIT/'verification/asymmetry_exploration/CORTEX_STAGING_SPEC.md',out/'SPEC.md')
        for name in ('cortex_staging_exploration.py','cortex_staging_exploration_run.py'):
            shutil.copyfile(UNIT/'tools'/name,out/name)
        if a.action=='angles':source_stage(root,out,a.staging,a.previous)
        else:
            if a.trial_policy is None:raise ReproductionError('EXPLICIT_TRIAL_POLICY_REQUIRED')
            analysis_stage(root,out,a.angles,a.previous_report,a.trial_policy)
        seal(out);print('STAGING_UPDATE_STAGE_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_STAGING_UPDATE');return 1


if __name__=='__main__':raise SystemExit(main())
