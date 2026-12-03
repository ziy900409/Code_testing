"""Append-only preflight and exploratory accuracy/hittcount analysis."""
from __future__ import annotations

import argparse
from datetime import datetime
import html
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import traceback
import warnings
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import openpyxl
from angle_emg_score import TASKS, condition_aggregate, between_description
from angle_emg_score_run import save, csv, add_emg_ratio
from asymmetry_exploration import numeric_cell, canonical_task
from asymmetry_exploration_run import sheet_rows, resources
from reproduction_io import UNIT, load, source, sha, snapshot, verify_archive, new_archive, seal, provenance
from repro_audit import validate_destination
from accuracy_hittcount import ENDPOINTS, endpoint_subset, endpoint_fit, scale_effect, attach_endpoints, within_rank

SPEC = UNIT/'verification/accuracy_hittcount/SPEC.md'
FIXED = dict(analysis='angle_emg_score_20261203_04', report='angle_emg_score_report_20261203_02',
             validation='angle_emg_score_validation_20261203_02')


def fixed_sources(root, out):
    stages = {k: source(root, '6.Reproducibility/'+v) for k, v in FIXED.items()}
    records = []
    for role, p in stages.items():
        verify_archive(p)
        records.append(dict(role=role, path=p.relative_to(root).as_posix(), seal_sha256=sha(p/'FINAL_HASHES.json'),
                            run=load(p/'run.json')))
        print('VERIFIED_FIXED_STAGE '+role, flush=True)
    analysis = stages['analysis']; digest = sha(analysis/'FINAL_HASHES.json')
    ar, rr, vr = [load(stages[k]/'run.json') for k in ('analysis','report','validation')]
    if (ar['status'] != 'EXPLORATORY_INTEGRATION_COMPLETE_WITH_MVC_AND_TIMING_LIMITS' or
        not ar['output_acceptance'] or not ar['source_invariance'] or
        rr['analysis_seal_sha256'] != digest or rr['analysis_archive'] != analysis.relative_to(root).as_posix() or
        vr['status'] != 'PASS' or vr['report_seal_sha256'] != digest or
        vr['report'] != analysis.relative_to(root).as_posix() or
        not all(c['passed'] for c in load(stages['validation']/'checks.json'))):
        raise ValueError('FIXED_STAGE_STATUS_OR_CROSS_REFERENCE_FAILURE')
    refs = load(analysis/'input_archives.json')
    for ref in refs:
        p = source(root, ref['path']); verify_archive(p, ref['seal_sha256'])
        records.append(dict(ref, role='upstream_'+ref['role'], run=load(p/'run.json')))
        print('VERIFIED_UPSTREAM_STAGE '+ref['role'], flush=True)
    # Published report must preserve scientific tables exactly.
    for name in ('integrated_recordings.json','integrated_trial_channels.json','models.json','model_summary.csv',
                 'selected_muscles.csv','score_cells.json'):
        if sha(analysis/name) != sha(stages['report']/name): raise ValueError('PUBLICATION_NUMERIC_COPY_MISMATCH')
    code = load(analysis/'code_version.json')
    comparison = []
    for name in ('angle_emg_score.py','reproduction_io.py','asymmetry_exploration.py','cortex_staging_exploration.py'):
        old = sha(analysis/'code'/name); current = sha(UNIT/'tools'/name)
        comparison.append(dict(file=name, archived_sha256=old, current_sha256=current, equal=old==current))
    if not all(r['equal'] for r in comparison): raise ValueError('REUSED_CALCULATION_VERSION_CHANGED')
    save(out/'source_chain.json', records)
    save(out/'upstream_code_audit.json', dict(archived_version=code, comparisons=comparison,
                                            validation_version=load(stages['validation']/'code_version.json')))
    return stages, records


def fresh_hashes(root, out, analysis):
    expected = load(analysis/'inputs_after.json')
    before = {}; revisions = []
    original_cells = load(analysis/'score_cells.json')
    fresh_cells = sheet_rows(root/'All_Score.xlsx')
    for i, (name, old) in enumerate(expected.items(), 1):
        now = snapshot(source(root, name)); before[name] = now
        if now['sha256'] != old['sha256']:
            allowed = name == 'All_Score.xlsx' and fresh_cells == original_cells
            revisions.append(dict(path=name, old=old, current=now, allowed=allowed,
                                  reason='EXACT_SOURCE_CELL_EQUIVALENCE_ONLY' if allowed else 'SOURCE_CHANGED'))
            if not allowed:
                save(out/'source_conflicts.json', revisions)
                raise ValueError('INPUT_SOURCE_HASH_GATE_FAILURE')
        if i % 100 == 0: print('SOURCE_HASH_CHECKPOINT '+str(i), flush=True)
    save(out/'inputs_before.json', before)
    save(out/'source_revision_audit.json', dict(revisions=revisions, rows=len(fresh_cells),
        exact_cells_equal=fresh_cells==original_cells,
        all_score_current_sha256=sha(root/'All_Score.xlsx'),
        previous_sha256=expected['All_Score.xlsx']['sha256'],
        previous_exception=load(analysis/'source_revision_audit.json')))
    if fresh_cells != original_cells: raise ValueError('ORIGINAL_SCORE_CELL_CHANGE_REQUIRES_NEW_PAIRING')
    save(out/'score_cells.json', fresh_cells)
    return before, fresh_cells


def close_hashes(root, out, before, refs):
    after = {}
    for i, name in enumerate(before,1):
        after[name] = snapshot(source(root,name))
        if after[name] != before[name]: raise ValueError('INPUT_CHANGED_DURING_RUN')
        if i % 100 == 0: print('FINAL_HASH_CHECKPOINT '+str(i), flush=True)
    save(out/'inputs_after.json',after)
    for ref in refs: verify_archive(source(root,ref['path']),ref['seal_sha256'])


def document_recon(root, out):
    """Local text extraction with exact XML locators; no Office automation or uploads."""
    evidence = []; inventory=[]; doc_inputs={}
    docs = sorted([p for p in root.iterdir() if p.suffix.lower() in ('.pptx','.docx','.pdf') and not p.name.startswith('~$')])
    folder = root/'0.Document'
    if folder.exists(): docs += sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ('.pptx','.docx','.pdf','.txt','.md'))
    pattern = re.compile(r'accuracy|hitt?count|命中|準確|正確|射擊|擊中|計分|分母|秒|second|duration|shots|targets|kills|score|KovaaK', re.I)
    for p in docs:
        name=p.relative_to(root).as_posix(); doc_inputs[name]=snapshot(p); parts=[]; error=None
        try:
            if p.suffix.lower() in ('.pptx','.docx'):
                with zipfile.ZipFile(p) as z:
                    for member in sorted(z.namelist()):
                        if re.match(r'ppt/(slides/slide\d+|notesSlides/notesSlide\d+)\.xml$',member) or member=='word/document.xml':
                            tree=ET.fromstring(z.read(member))
                            text=' '.join(e.text or '' for e in tree.iter() if e.tag.endswith('}t'))
                            parts.append((member,text))
            elif p.suffix.lower()=='.pdf':
                if importlib.util.find_spec('pymupdf'):
                    import pymupdf
                    with pymupdf.open(p) as d:
                        parts=[('page '+str(i+1), page.get_text()) for i,page in enumerate(d)]
                else:
                    error='PDF_TEXT_READER_UNAVAILABLE; NOT_OCR_INSPECTED'
            else: parts=[('text',p.read_text(encoding='utf-8-sig'))]
            for locator, text in parts:
                if pattern.search(text): evidence.append(dict(path=name,sha256=doc_inputs[name]['sha256'],locator=locator,text=text))
        except Exception as e: error=type(e).__name__
        inventory.append(dict(path=name,sha256=doc_inputs[name]['sha256'],text_parts=len(parts),limitation=error))
    # Search names for original telemetry without treating unrelated EMG CSVs as game denominators.
    telemetry=[]
    for foldername in ('0.Document','4. Statistics','4.ProcessData','5. 後續'):
        folder=root/foldername
        if folder.exists():
            telemetry += [p.relative_to(root).as_posix() for p in folder.rglob('*') if p.is_file() and
                          (p.suffix.lower()=='.perf' or re.search(r'(stats|kills|challenge|shoot|target|score)',p.name,re.I))]
    save(out/'document_search.json',dict(documents=inventory,extracted_evidence=evidence,
        possible_game_export_paths=telemetry,scope='Top-level Office/PDF and 0.Document texts; named exports in documented derived folders; video not transcribed',
        status='AI_EXTRACTED_NOT_HUMAN_VERIFIED',video_definition_status='NOT_TRANSCRIBED'))
    return doc_inputs


def dictionary_and_coverage(root,out,cells):
    wb=openpyxl.load_workbook(root/'All_Score.xlsx',read_only=False,data_only=False)
    rows=[]; formats=[]; definitions=[]
    for task in TASKS:
        selected=[r for r in cells if canonical_task(r['sheet'])==task]
        for endpoint in ENDPOINTS:
            values=[]; coordinate=[]; fs=[]
            for r in selected:
                c=r['cells'].get(endpoint); v=numeric_cell(c)
                if c:
                    ws=wb[r['sheet']]; actual=ws[c['cell']]
                    fs.append(actual.number_format)
                    coordinate.append(dict(task=task,endpoint=endpoint,sheet=r['sheet'],excel_row=r['excel_row'],
                        cell=c['cell'],raw_value=c['value'],cache=c['cache'],data_type=c['type'],
                        number_format=actual.number_format,comment=actual.comment.text if actual.comment else None))
                if v is not None: values.append(v)
            a=np.asarray(values,float)
            rows.append(dict(task=task,endpoint=endpoint,source_rows=len(selected),column_present=bool(fs),
                numeric_rows=len(a),missing_or_nonnumeric=len(selected)-len(a),
                minimum=float(a.min()) if len(a) else None,maximum=float(a.max()) if len(a) else None,
                mean=float(a.mean()) if len(a) else None,variance=float(a.var(ddof=1)) if len(a)>1 else None,
                variance_mean_ratio=float(a.var(ddof=1)/a.mean()) if len(a)>1 and a.mean()!=0 else None,
                zeros=int((a==0).sum()),at_1=int((a==1).sum()),at_100=int((a==100).sum()),
                all_nonnegative_integer=bool(len(a) and np.all(a>=0) and np.all(a==np.floor(a))),
                number_formats='|'.join(sorted(set(fs)))))
            formats.extend(coordinate)
            definitions.append(dict(task=task,endpoint=endpoint,raw_column=endpoint,analysis_column=endpoint,
                definition='UNCONFIRMED',direction='UNCONFIRMED',denominator='UNCONFIRMED_NOT_RECONSTRUCTED',
                scoring_duration_seconds=None,scoring_time_status='UNCONFIRMED',
                unit='工作簿原值單位（尺度與計分定義未確認）',accuracy_scale=None,
                display_formats=sorted(set(fs)),source='All_Score.xlsx',column_present=bool(fs),
                allowed_estimand='原欄位數值的人內線性關聯；非命中率、非計數比、不解讀表現較佳',
                evidence_status='Workbook header/format does not establish scoring semantics'))
    wb.close()
    save(out/'endpoint_dictionary.json',definitions); csv(out,'source_coverage.csv',pd.DataFrame(rows))
    save(out/'endpoint_cell_evidence.json',formats)
    save(out/'model_choice.json',dict(frozen_before_associations=True,
        formula_A='y = subject_FE + condition_B_reference + angle_W',
        formula_C='y = subject_FE + condition_B_reference + angle_W + single_muscle_log2_RMS_over_B_W',
        families=dict(A=6,C=18),method='original-numeric-scale linear projection; CR1/t(G-1)',
        reasons=['No verified success/failure denominators; no binomial likelihood',
                 'hittcount semantics unconfirmed; integer values alone do not identify a count process',
                 'No verified scoring exposure; no offset',
                 'Condition/subject-adjusted numeric associations remain possible; substantive direction unresolved'],
        fallback_policy='No p-value based selection; future definition changes require new stage'))


def preflight(root,out):
    stages,refs=fixed_sources(root,out)
    before,cells=fresh_hashes(root,out,stages['analysis'])
    docs=document_recon(root,out);before.update(docs)
    # Complete snapshot includes documents inspected for definitions.
    (out/'inputs_before.json').unlink();save(out/'inputs_before.json',before)
    dictionary_and_coverage(root,out,cells)
    close_hashes(root,out,before,refs)
    save(out/'run.json',dict(status='PASS_PREFLIGHT_DEFINITIONS_UNRESOLVED',
        completed_at=datetime.now().astimezone().isoformat(),source_gate=True,
        fixed_archives_valid=True,associations_not_evaluated=True,model_choice_frozen=True))


def synthetic_acceptance(out):
    import unittest
    import tempfile
    from angle_emg_score_run import synthetic_validation
    synthetic_validation(out)
    module_name='accuracy_hittcount';original=sys.modules[module_name]
    text=(UNIT/'tools/accuracy_hittcount.py').read_text(encoding='utf-8')
    mutations={
        'M0':None,
        'filter_other_endpoint':("required = ['angle', endpoint]", "required = ['angle', endpoint, 'Score']"),
        'wrong_percent_scale':("factor = 5. if analysis == 'A' else math.log2(1.1)", "factor = 500. if analysis == 'A' else math.log2(1.1)"),
        'wrong_RMS_increment':("math.log2(1.1)", "math.log2(2.)"),
        'omit_outcome_variation_gate':("np.linalg.norm(within_y.to_numpy()) <= 1e-10", "np.linalg.norm(within_y.to_numpy()) < 0"),
        'rank_between_people':("f.groupby('subject')[endpoint].rank(method='average')", "f[endpoint].rank(method='average')"),
    }
    rows=[]
    for label,change in mutations.items():
        with tempfile.TemporaryDirectory(prefix='endpoint-synthetic-') as tmp:
            code=text
            if change:
                if change[0] not in code:raise ValueError('ENDPOINT_MUTATION_ANCHOR_ABSENT')
                code=code.replace(*change,1)
            path=Path(tmp)/'accuracy_hittcount.py';path.write_text(code,encoding='utf-8')
            try:
                spec=importlib.util.spec_from_file_location(module_name,path);module=importlib.util.module_from_spec(spec)
                sys.modules[module_name]=module;spec.loader.exec_module(module)
                sys.path.insert(0,str(UNIT/'tests'))
                spec=importlib.util.spec_from_file_location('endpoint_tests_'+label,UNIT/'tests/test_accuracy_hittcount.py')
                tests=importlib.util.module_from_spec(spec);spec.loader.exec_module(tests)
                buffer=io.StringIO()
                result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
                rows.append(dict(case=label,tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                    exit_code=0 if result.wasSuccessful() else 1,killed_by_assertion=bool(change and result.failures),output=buffer.getvalue()))
            finally:sys.modules[module_name]=original
    save(out/'endpoint_synthetic_checks_and_mutations.json',rows)
    if rows[0]['exit_code'] or any(not r['killed_by_assertion'] or r['errors'] for r in rows[1:]):
        raise ValueError('ENDPOINT_SYNTHETIC_ACCEPTANCE_FAILURE')
    for name in ('test_accuracy_hittcount.py','test_angle_emg_score.py'):
        shutil.copyfile(UNIT/'tests'/name,out/'code'/name)


def model_tables(out,base,frame,muscles):
    from accuracy_hittcount_count import poisson_sensitivity
    models={};summary=[];diagnostics=[];loo=[];sens=[];exclusions=[];flows=[];between=[];person=[]
    (out/'subsets').mkdir()
    for task in TASKS:
        for endpoint in ENDPOINTS:
            if endpoint=='hittcount' and task not in ('LargeFlick','SmallFlick'):continue
            candidates=[('A','ALL',base[base.task==task],['angle'],6)]
            candidates += [('C',m,frame[(frame.task==task)&(frame.muscle==m)],['angle','emg'],18) for m in muscles]
            for label,muscle,raw,predictors,family in candidates:
                sub,rejected=endpoint_subset(raw,endpoint,label=='C');exclusions.extend(rejected)
                name=f'{task}__{endpoint}__{label}__{muscles.index(muscle)+1 if label=="C" else 0}'
                csv(out,'subsets/'+name+'.csv',pd.json_normalize(sub.to_dict('records')))
                flows.append(dict(task=task,endpoint=endpoint,analysis=label,muscle=muscle,
                    recording_universe=len(raw),source_endpoint_valid=int(raw[endpoint].notna().sum()),
                    valid_angles=int(raw.angle.notna().sum()),valid_EMG=int(raw.emg.notna().sum()) if label=='C' else None,
                    n_subjects=int(sub.subject.nunique()),n_observations=len(sub),excluded=len(raw)-len(sub)))
                model,d=endpoint_fit(sub,endpoint,predictors,family);models[name]=model
                focus='angle' if label=='A' else 'emg';c=model.get('coefficients',{}).get(focus+'_W',{})
                record=dict(model_key=name,task=task,endpoint=endpoint,analysis=label,muscle=muscle,family=family,
                    status=model['status'],reason=model.get('reason'),n_subjects=model['n_subjects'],n_observations=model['n_observations'],
                    unit='百分點' if endpoint=='accuracy' else '擊殺數',**c)
                if c:record.update(scale_effect(c,label,'percent_confirmed' if endpoint=='accuracy' else None))
                summary.append(record)
                if len(d):diagnostics.extend(d.assign(model_key=name,endpoint=endpoint,analysis=label).to_dict('records'))
                desc,means=between_description(sub,endpoint,focus)
                between.append(dict(task=task,endpoint=endpoint,analysis=label,muscle=muscle,**desc))
                person.extend(means.assign(task=task,endpoint=endpoint,analysis=label,muscle=muscle).to_dict('records'))
                if label=='C':
                    baseline,_=endpoint_fit(sub,endpoint,['angle'],family);models[name+'/same_sample_without_EMG']=baseline
                    if c and baseline['status']=='EXPLORATORY_CR1_T':
                        model['in_sample_SSE_reduction']=baseline['residual_sse']-model['residual_sse']
                        model['SSE_interpretation']='Descriptive same-sample fit only; not causal or out-of-sample validation'
                for subject in sorted(sub.subject.unique()):
                    r,_=endpoint_fit(sub[sub.subject!=subject],endpoint,predictors,family)
                    cc=r.get('coefficients',{}).get(focus+'_W',{})
                    loo.append(dict(model_key=name,task=task,endpoint=endpoint,analysis=label,muscle=muscle,omitted_subject=subject,
                        status=r['status'],n_subjects=r['n_subjects'],n_observations=r['n_observations'],reason=r.get('reason'),**cc,
                        direction_reversed=bool(c and cc and c['estimate']*cc['estimate']<0)))
                variants={'condition_cell_mean':condition_aggregate(sub,[endpoint,*predictors]),
                          'instrument_Vicon':sub[sub.system=='Vicon'], 'instrument_Cortex':sub[sub.system=='Cortex'],
                          'within_person_midrank':within_rank(sub,endpoint)}
                if label=='C':
                    for metric in ('historic_notch_rms','edge_trim_rms'):
                        candidate=add_emg_ratio(raw,metric);variants[metric]=endpoint_subset(candidate,endpoint,True)[0]
                    variants['exclude_existing_flatline']=sub[sub.possible_flatline!=True]
                for variant,v in variants.items():
                    r,_=endpoint_fit(v,endpoint,predictors,family);cc=r.get('coefficients',{}).get(focus+'_W',{})
                    sens.append(dict(model_key=name,task=task,endpoint=endpoint,analysis=label,muscle=muscle,variant=variant,
                        status=r['status'],n_subjects=r['n_subjects'],n_observations=r['n_observations'],reason=r.get('reason'),**cc,
                        direction_reversed=bool(c and cc and c['estimate']*cc['estimate']<0),
                        effect_scale='within-person midrank per predictor unit' if variant=='within_person_midrank' else 'original outcome units',
                        same_recordings={t for value in v.trial for t in value.split('|')}==set(sub.trial)))
                if endpoint=='hittcount':
                    r=poisson_sensitivity(sub,endpoint,predictors,family);models[name+'/poisson_sensitivity']=r
                    cc=r.get('coefficients',{}).get(focus+'_W',{})
                    factor=5 if label=='A' else np.log2(1.1)
                    sens.append(dict(model_key=name,task=task,endpoint=endpoint,analysis=label,muscle=muscle,variant='Poisson_log_mean_no_offset',
                        status=r['status'],n_subjects=r['n_subjects'],n_observations=r['n_observations'],reason=r.get('reason'),**cc,
                        direction_reversed=bool(c and cc and c['estimate']*cc['estimate']<0),
                        count_ratio_scaled=float(np.exp(cc['estimate']*factor)) if cc else None,
                        count_ratio_ci_low=float(np.exp(cc['ci_low']*factor)) if cc else None,
                        count_ratio_ci_high=float(np.exp(cc['ci_high']*factor)) if cc else None,
                        effect_scale='log recorded kill-count mean; not a rate',same_recordings=True))
            print('ENDPOINT_MODELS_COMPLETE '+task+' '+endpoint,flush=True)
    tables={k:pd.DataFrame(v) for k,v in dict(model_summary=summary,model_diagnostics=diagnostics,leave_one_subject_out=loo,
        sensitivity=sens,exclusions=exclusions,flow_counts=flows,between_person_descriptive=between,person_means=person).items()}
    for name,f in tables.items():csv(out,name+'.csv',pd.json_normalize(f.to_dict('records')))
    save(out/'models.json',models)
    return tables,models


def independent_acceptance(root,out,base,frame,tables,models):
    import math
    import statsmodels.api as sm
    from scipy import stats
    checks=[];replay=[]
    def check(name,passed,**details):checks.append(dict(check=name,passed=bool(passed),**details))
    wb=openpyxl.load_workbook(root/'All_Score.xlsx',read_only=True,data_only=True)
    cell_errors=[]
    for r in base.to_dict('records'):
        s=r['score_source']
        for endpoint in ENDPOINTS:
            c=s['cells'].get(endpoint) if s else None
            value=wb[s['sheet']][c['cell']].value if c else None
            expected=float(value) if isinstance(value,(int,float)) and not isinstance(value,bool) and np.isfinite(value) else None
            actual=r[endpoint]
            if not ((expected is None and pd.isna(actual)) or expected==actual):cell_errors.append(dict(trial=r['trial'],endpoint=endpoint))
    wb.close();check('independent_original_endpoint_cells',not cell_errors,errors=cell_errors)
    check('master_key_unique',not base.duplicated(['subject','task','condition','capture_trial']).any())
    check('channel_key_unique',not frame.duplicated(['subject','task','condition','capture_trial','muscle']).any())
    check('no_join_expansion',len(frame)==3*len(base),master=len(base),channels=len(frame))
    check('fixed_families_A6_C18',dict(tables['model_summary'].groupby('analysis').size())==dict(A=6,C=18))
    diag=tables['model_diagnostics'];members=[];center_errors=[]
    for key,m in models.items():
        if '/' in key:continue
        task,endpoint,label,index=key.split('__');muscle='ALL' if label=='A' else load(out/'source_selection.json')['selected_muscles'][int(index)-1]
        raw=base[base.task==task] if label=='A' else frame[(frame.task==task)&(frame.muscle==muscle)]
        columns=['angle',endpoint]+(['emg'] if label=='C' else [])
        rows=[r for r in raw.to_dict('records') if all(r[c] is not None and pd.notna(r[c]) and np.isfinite(r[c]) for c in columns)]
        from collections import Counter
        counts=Counter(r['subject'] for r in rows);expected={r['trial'] for r in rows if counts[r['subject']]>=2}
        saved=pd.read_csv(out/'subsets'/(key+'.csv'))
        members.append(dict(model_key=key,passed=expected==set(saved.trial),observations=len(expected)))
        if m['status']!='EXPLORATORY_CR1_T':continue
        f=diag[diag.model_key==key].reset_index(drop=True);people=sorted(f.subject.unique())
        arrays=[np.ones(len(f)),*[(f.subject==p).to_numpy(float) for p in people[1:]],
                *[(f.condition==c).to_numpy(float) for c in ('I','DA','HS') if c in set(f.condition)]]
        for p in m['predictors']:
            means={s:math.fsum(f[f.subject==s][p])/sum(f.subject==s) for s in people}
            within=np.array([v-means[s] for s,v in zip(f.subject,f[p])]);arrays.append(within)
            center_errors.append(float(np.max(np.abs(within-f[p+'_W']))))
        X=np.column_stack(arrays)
        fit=sm.OLS(f[endpoint],X).fit(cov_type='cluster',cov_kwds={'groups':f.subject,'use_correction':True},use_t=True)
        errors=[]
        for p in m['predictors']:
            idx=m['design_columns'].index(p+'_W');c=m['coefficients'][p+'_W']
            errors.extend([abs(fit.params.iloc[idx]-c['estimate']),abs(fit.bse.iloc[idx]-c['se']),
                           abs(fit.conf_int().iloc[idx,0]-c['ci_low']),abs(fit.pvalues.iloc[idx]-c['p'])])
        replay.append(dict(model_key=key,method='independent_OLS_design_CR1_t',max_error=max(errors),passed=max(errors)<1e-6))
        if endpoint=='hittcount':
            count=models[key+'/poisson_sensitivity']
            if count['status']=='EXPLORATORY_PPML_CR1_T':
                glm=sm.GLM(f[endpoint],X,family=sm.families.Poisson()).fit(maxiter=200,tol=1e-10,cov_type='cluster',
                    cov_kwds={'groups':f.subject,'use_correction':True},use_t=True)
                cc=count['coefficients'];errors=[]
                for p in m['predictors']:
                    idx=m['design_columns'].index(p+'_W')
                    errors.extend([abs(glm.params.iloc[idx]-cc[p+'_W']['estimate']),abs(glm.bse.iloc[idx]-cc[p+'_W']['se'])])
                replay.append(dict(model_key=key,method='GLM_library_cluster_covariance',max_error=max(errors),passed=max(errors)<1e-6))
    save(out/'independent_model_replay.json',replay);save(out/'independent_subset_membership.json',members)
    check('independent_endpoint_specific_memberships',all(r['passed'] for r in members),sets=len(members))
    check('independent_main_and_count_model_replay',all(r['passed'] for r in replay),models=len(replay),max_error=max((r['max_error'] for r in replay),default=0))
    check('independent_within_centering',max(center_errors,default=0)<1e-8,max_error=max(center_errors,default=0))
    for endpoint in ENDPOINTS:
        for task in TASKS:
            vals=base.loc[base.task==task,endpoint].dropna()
            passed=bool(((vals>=0)&(vals<=100)).all()) if endpoint=='accuracy' else bool(((vals>=0)&(vals==np.floor(vals))).all())
            check('physical_endpoint_range_'+task+'_'+endpoint,passed,observations=len(vals))
    return checks


def analyse(root,out,preflight_name):
    if not preflight_name:raise ValueError('SEALED_PREFLIGHT_REQUIRED')
    pre=source(root,preflight_name);verify_archive(pre)
    if load(pre/'run.json')['status']!='PASS_PREFLIGHT_DEFINITIONS_UNRESOLVED':raise ValueError('PREFLIGHT_STATUS_FAILURE')
    save(out/'preflight_reference.json',dict(path=preflight_name,seal_sha256=sha(pre/'FINAL_HASHES.json'),
        supplement='Definitions updated by researcher after preflight, before associations; see researcher_supplement.json and SPEC.md'))
    supplement=dict(source='Researcher messages in current session, before endpoint associations',
        accuracy_formula='100 * kills / shots_fired',accuracy_scale='percent_confirmed_all_four_tasks',
        hittcount_definition='kills',hittcount_raw_column='hittcount',scoring_duration_seconds=None,
        actual_shots_fired_not_available=True,denominator_not_reconstructed=True,
        higher_accuracy='higher kills/shots ratio',higher_hittcount='more recorded kills; no duration-adjusted rate')
    save(out/'researcher_supplement.json',supplement)
    stages,refs=fixed_sources(root,out);before,cells=fresh_hashes(root,out,stages['analysis'])
    for name,old in load(pre/'inputs_after.json').items():
        current=before[name] if name in before else snapshot(source(root,name))
        if current!=old:raise ValueError('PREFLIGHT_SOURCE_CHANGED')
        before[name]=current
    (out/'inputs_before.json').unlink();save(out/'inputs_before.json',before)
    for name in ('source_coverage.csv','document_search.json','endpoint_cell_evidence.json'):
        shutil.copyfile(pre/name,out/name)
    definitions=load(pre/'endpoint_dictionary.json')
    for row in definitions:
        accuracy=row['endpoint']=='accuracy'
        row.update(definition='100 × 擊殺數／開槍數' if accuracy else '擊殺數',
            direction='數值較高＝擊殺／開槍比例較高' if accuracy else '數值較高＝錄製擊殺數較多；非單位時間率',
            denominator='開槍數；實際逐筆數值未取得，禁止由四捨五入比例反推' if accuracy else '不適用於原始擊殺數；exposure未確認',
            unit='百分比（效果為百分點）' if accuracy else '擊殺數（效果為原始計數差）',
            accuracy_scale='percent_confirmed' if accuracy else None,evidence_status='RESEARCHER_CONFIRMED_IN_SESSION',
            allowed_estimand='人內原單位條件平均關聯；無因果、無時長校正')
    save(out/'endpoint_dictionary.json',definitions)
    save(out/'config.json',dict(model='subject_FE_condition_B_CR1_t_Gminus1',families=dict(A=6,C=18),
        accuracy_scale='percent_confirmed',hittcount='kills',scoring_duration_seconds=None,
        count_sensitivity='Poisson_log_mean_FE_CR1_no_offset',methods_status='PROVISIONAL_SECONDARY_EXPLORATORY_AFTER_SCORE',
        model_choice_frozen_before_results=True,min_people=6,VIF_max=20,score_reused=True,angle_EMG_reused=True))
    synthetic_acceptance(out)
    analysis=stages['analysis'];base,frame,audit=attach_endpoints(load(analysis/'integrated_recordings.json'),
        load(analysis/'integrated_trial_channels.json'),cells)
    # Current byte identity is explicit even when an exact-cell exception was needed.
    for f in (base,frame):
        f['score_workbook_current_full_path']=str(root/'All_Score.xlsx')
        f['score_workbook_current_sha256']=sha(root/'All_Score.xlsx')
        for endpoint in ENDPOINTS:f[endpoint+'_scoring_duration_seconds']=np.nan
        for pathcol in ('motion_path','emg_source_path'):
            if pathcol in f:f[pathcol+'_full']=f[pathcol].map(lambda v:str(source(root,v)) if isinstance(v,str) else None)
    selected=load(analysis/'source_selection.json')['selected_muscles']
    ranking=pd.read_csv(analysis/'selected_muscles.csv').sort_values('rank')
    if selected!=ranking.muscle.tolist():raise ValueError('PRESPECIFIED_CANDIDATE_RANKING_CONFLICT')
    condition_path=source(root,next(r['path'] for r in refs if r['role']=='upstream_condition'))
    candidates=pd.read_csv(condition_path/'candidate_ranking.csv').sort_values('rank')
    if candidates[candidates.candidate].head(3).muscle.tolist()!=selected:
        raise ValueError('ACTUAL_SOURCE_CANDIDATE_RANKING_CONFLICT')
    save(out/'source_selection.json',dict(selected_muscles=selected,definition='Uniform twelve-person raw RMS/B reference; exactly reused',
        selection='Same-data B-comparison ranking; no endpoint-driven reselection',formal_percent_MVC=False))
    save(out/'endpoint_join_audit.json',audit)
    for name,f in (('integrated_recordings',base),('integrated_trial_channels',frame)):
        save(out/(name+'.json'),f.to_dict('records'));csv(out,name+'.csv',pd.json_normalize(f.to_dict('records')))
    descriptions=[]
    for (task,condition),g in base.groupby(['task','condition']):
        for endpoint in ENDPOINTS:
            valid=g[g[endpoint].notna()];v=valid[endpoint]
            descriptions.append(dict(task=task,condition=condition,endpoint=endpoint,n_subjects=valid.subject.nunique(),
                n_observations=len(valid),missing=len(g)-len(valid),mean=v.mean(),sd=v.std(),median=v.median(),
                minimum=v.min(),maximum=v.max(),zeros=int((v==0).sum()),at_100=int((v==100).sum()) if endpoint=='accuracy' else None))
    csv(out,'endpoint_by_condition.csv',pd.DataFrame(descriptions))
    for name in ('selected_muscles.csv','score_pair_failures.json','unmatched_score_recordings.json','identity_mapping.json',
                 'instrument_participant_batch.csv','sensor_mapping.csv','staging_cells.json'):
        shutil.copyfile(analysis/name,out/name)
    # Preserve the endpoint-independent angle--EMG and Score results without refitting.
    reused=out/'reused_score_B';reused.mkdir();copies={}
    for name in ('models.json','model_summary.csv','flow_counts.csv','leave_one_subject_out.csv','sensitivity.csv'):
        shutil.copyfile(analysis/name,reused/name);copies[name]=sha(analysis/name)
    (reused/'figures').mkdir()
    for p in (stages['report']/'figures').iterdir():
        if '_B_within_' in p.name or p.stem=='coefficients_B':
            shutil.copyfile(p,reused/'figures'/p.name);copies['figures/'+p.name]=sha(p)
    save(out/'reuse_audit.json',dict(analysis=analysis.relative_to(root).as_posix(),report=stages['report'].relative_to(root).as_posix(),
        copied_sha256=copies,recording_set_and_features_unchanged=True,refit_score_or_angle_EMG=False))
    tables,models=model_tables(out,base,frame,selected)
    checks=independent_acceptance(root,out,base,frame,tables,models)
    from accuracy_hittcount_report import make_report, validate_artifacts
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always');pictures=make_report(out,base,frame,selected,tables,models,stages)
    save(out/'render_warnings.json',[dict(category=w.category.__name__,message=str(w.message)) for w in captured])
    missing=[str(w.message) for w in captured if 'Glyph' in str(w.message) and 'missing' in str(w.message)]
    checks.append(dict(check='no_missing_glyphs',passed=not missing,count=len(missing)))
    checks.extend(validate_artifacts(out,pictures))
    save(out/'output_acceptance.json',checks)
    if not all(c['passed'] for c in checks):raise ValueError('ENDPOINT_OUTPUT_ACCEPTANCE_FAILED')
    close_hashes(root,out,before,refs);verify_archive(pre,load(out/'preflight_reference.json')['seal_sha256'])
    save(out/'run.json',dict(status='PASS_SECONDARY_EXPLORATORY_ACCURACY_HITTCOUNT',
        completed_at=datetime.now().astimezone().isoformat(),analysis_date='2026-12-03',
        definitions_confirmed=True,percent_scale_confirmed=True,scoring_time_confirmed=False,
        models=len(tables['model_summary']),estimable=int((tables['model_summary'].status=='EXPLORATORY_CR1_T').sum()),
        independent_validation_pass=True,source_invariance=True,old_archives_invariance=True,
        figure_pairs=len(pictures),methods='PROVISIONAL',causal_claim=False,mediation=False))


def publish_candidate(root,out,candidate_name):
    """Revalidate completed numeric artifacts from an incomplete presentation attempt.

    The incomplete directory is never an accepted upstream archive. Every copied
    scientific artifact is hashed, endpoint cells/subsets/models are independently
    replayed, and all original source gates run again before acceptance.
    """
    if not candidate_name:raise ValueError('NUMERIC_CANDIDATE_REQUIRED')
    candidate=source(root,candidate_name)
    if not (candidate/'INCOMPLETE').exists():raise ValueError('USE_NORMAL_SEALED_PUBLICATION_FOR_SEALED_INPUT')
    required=('models.json','model_summary.csv','independent_model_replay.json','endpoint_synthetic_checks_and_mutations.json',
              'synthetic_checks_and_mutations.json','figures','inputs_before.json')
    if not all((candidate/p).exists() for p in required):raise ValueError('CANDIDATE_NUMERIC_EVIDENCE_INCOMPLETE')
    if not all(r['passed'] for r in load(candidate/'independent_model_replay.json')):raise ValueError('CANDIDATE_MODEL_REPLAY_FAILED')
    for name in ('synthetic_checks_and_mutations.json','endpoint_synthetic_checks_and_mutations.json'):
        rows=load(candidate/name)
        if rows[0]['exit_code'] or any(not r['killed_by_assertion'] or r['errors'] for r in rows[1:]):
            raise ValueError('CANDIDATE_SYNTHETIC_GATE_FAILURE')
    before_candidate={p.relative_to(candidate).as_posix():sha(p) for p in candidate.rglob('*') if p.is_file()}
    stages,refs=fixed_sources(root,out);before,cells=fresh_hashes(root,out,stages['analysis'])
    for name,old in load(candidate/'inputs_before.json').items():
        now=before[name] if name in before else snapshot(source(root,name))
        if now!=old:raise ValueError('CANDIDATE_ORIGINAL_INPUT_CHANGED')
        before[name]=now
    (out/'inputs_before.json').unlink();save(out/'inputs_before.json',before)
    excluded={'code','code_version.json','resources.json','SPEC.md','INCOMPLETE','FINAL_HASHES.json','failure.txt','run.json','RUN.ps1',
              'prior_attempt.json','REPORT.html','REPORT.md','Score_comparison_descriptive.csv','diagnostic_summary.csv',
              'output_acceptance.json','inputs_after.json','render_warnings.json','independent_model_replay.json',
              'independent_subset_membership.json'}
    copied={}
    for p in candidate.rglob('*'):
        relative=p.relative_to(candidate)
        if not p.is_file() or relative.parts[0] in excluded:continue
        target=out/relative
        if target.exists():
            if sha(target)!=sha(p):raise ValueError('CANDIDATE_SOURCE_METADATA_CONFLICT')
        else:
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        copied[relative.as_posix()]=sha(p)
    shutil.copytree(candidate/'code',out/'numeric_code')
    shutil.copyfile(candidate/'code_version.json',out/'numeric_code_version.json')
    base=pd.DataFrame(load(out/'integrated_recordings.json'));frame=pd.DataFrame(load(out/'integrated_trial_channels.json'))
    names=('model_summary','model_diagnostics','leave_one_subject_out','sensitivity','exclusions','flow_counts','between_person_descriptive','person_means')
    tables={n:pd.read_csv(out/(n+'.csv'),float_precision='round_trip') for n in names}
    models=load(out/'models.json');selected=load(out/'source_selection.json')['selected_muscles']
    checks=independent_acceptance(root,out,base,frame,tables,models)
    from accuracy_hittcount_report import make_report,validate_artifacts
    pictures=sorted(p.stem for p in (out/'figures').glob('*.png'))
    if len(pictures)!=53:raise ValueError('CANDIDATE_FIGURE_SET_INCOMPLETE')
    make_report(out,base,frame,selected,tables,models,stages,pictures=pictures)
    checks.extend(validate_artifacts(out,pictures))
    checks.append(dict(check='numeric_and_figure_copies_unchanged',passed=all(sha(out/p)==s for p,s in copied.items()),files=len(copied)))
    checks.append(dict(check='candidate_synthetic_M0_and_assertion_mutations_pass',passed=True))
    save(out/'publication_provenance.json',dict(candidate=candidate_name,candidate_was_incomplete=True,
        candidate_is_not_accepted_upstream=True,original_candidate_files=before_candidate,copied_sha256=copied,
        numeric_code='numeric_code/',numeric_version='numeric_code_version.json',
        change='Correct existing Score scaled_beta presentation mapping; no endpoint model, sensitivity, or figure recalculation',
        independent_numeric_revalidation=True,source_gate_rerun=True,render_warning_log_from_candidate_available=False,
        font_acceptance='Independent SVG text glyph-coverage, PNG nonblank and manual visual checks; candidate warning capture interrupted'))
    save(out/'output_acceptance.json',checks)
    if not all(c['passed'] for c in checks):raise ValueError('REVALIDATED_PUBLICATION_ACCEPTANCE_FAILED')
    close_hashes(root,out,before,refs)
    if before_candidate!={p.relative_to(candidate).as_posix():sha(p) for p in candidate.rglob('*') if p.is_file()}:
        raise ValueError('NUMERIC_CANDIDATE_CHANGED_DURING_REVALIDATION')
    save(out/'run.json',dict(status='PASS_SECONDARY_EXPLORATORY_REPORT',completed_at=datetime.now().astimezone().isoformat(),
        analysis_date='2026-12-03',models=len(tables['model_summary']),
        estimable=int((tables['model_summary'].status=='EXPLORATORY_CR1_T').sum()),figure_pairs=len(pictures),
        independent_validation_pass=True,source_invariance=True,old_archives_invariance=True,
        definitions_confirmed=True,percent_scale_confirmed=True,scoring_time_confirmed=False,
        numeric_revalidated_from_incomplete_candidate=candidate_name,methods='PROVISIONAL',causal_claim=False,mediation=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','analyse','publish-candidate'])
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preflight');p.add_argument('--prior-attempt');a=p.parse_args();root=a.data_root.absolute()
    validate_destination(root,a.output);out=new_archive(root,a.output)
    try:
        if a.prior_attempt:
            prior=source(root,a.prior_attempt)
            if not (prior/'INCOMPLETE').exists():raise ValueError('PRIOR_ATTEMPT_MUST_BE_INCOMPLETE')
            save(out/'prior_attempt.json',dict(path=a.prior_attempt,
                files={p.relative_to(prior).as_posix():sha(p) for p in prior.rglob('*') if p.is_file()},
                policy='Preserved verbatim; new stage reruns all gates; see archived source and failure.txt for original failure'))
        shutil.copyfile(SPEC,out/'SPEC.md');save(out/'code_version.json',provenance())
        save(out/'resources.json',resources(root))
        code=out/'code';code.mkdir()
        for file in (UNIT/'tools').glob('*.py'):shutil.copyfile(file,code/file.name)
        if a.mode=='preflight': preflight(root,out)
        elif a.mode=='analyse': analyse(root,out,a.preflight)
        else: publish_candidate(root,out,a.prior_attempt)
        for file in code.glob('*.py'):
            if sha(file)!=sha(UNIT/'tools'/file.name):raise ValueError('CODE_CHANGED_DURING_RUN')
        (out/'RUN.ps1').write_text(f"& '{sys.executable}' -B '{Path(__file__).absolute()}' {a.mode} --data-root '{root}' --output (Join-Path '{root}' '6.Reproducibility/accuracy_hittcount_{a.mode}_REPLAY_NEW_NAME')"+
            (f" --preflight '{a.preflight}'" if a.preflight else '')+
            (f" --prior-attempt '{a.prior_attempt}'" if a.mode=='publish-candidate' else '')+'\n',encoding='utf-8-sig')
        seal(out);print('SEALED_ENDPOINT_'+a.mode.upper()+'_COMPLETE',flush=True);return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_ENDPOINT_STAGE_SEE_RESEARCH_FAILURE_LOG',flush=True);return 1


if __name__=='__main__':raise SystemExit(main())
