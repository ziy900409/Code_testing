"""Read-only source analysis; participant-bearing outputs only in a new study stage."""
import argparse
from collections import Counter, defaultdict
import ctypes
from datetime import datetime
import gc
import html
import importlib.util
import io
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import sys
import traceback

import ezc3d
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from scipy import stats

from asymmetry_exploration import (TASK_SECONDS, canonical_task, match_trials, numeric_cell,
    duration_angles, angle_oracle, endpoint_cells, joint_score_model)
from finger_mr_angle import locate_four, ROLES, FILTER
from finger_angle_statistics import fit_association, secondary_conditions
from reproduction_io import (UNIT, REPO, load, new_archive, provenance, seal, sha,
    snapshot, source, verify_archive, ReproductionError)
from reproduction_synthetic import jsonable
from repro_audit import validate_destination, parse_trial

BOOKS = dict(SmallFlick='1. SmallFlick/All_SmallFlick.xlsx',
             SmallTrack='2. SmallTrack/All_SmallTrack.xlsx',
             LargeFlick='3. SpiderShot/All_LargeFlick.xlsx', GridShot='4. GridShot/All_GridShot.xlsx')
SHEETS = dict(iMVC_cal=('mean', 'max', 'min'), MedFreq=('median_frequency_slope',), iMVCslope=('amplitude_slope',))
MUSCLES = ('Extensor Carpi Radialis', 'Flexor Carpi Radialis', 'Triceps Brachii',
           'Extensor Carpi Ulnaris', '1st Dorsal Interosseous', 'Abductor Digiti Quinti',
           'Extensor Indicis', 'Biceps Brachii')


def save(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(jsonable(value), f, ensure_ascii=True, indent=2, allow_nan=False)
        f.write('\n')


def sheet_rows(path, sheets=None):
    raw = path.read_bytes()
    f = load_workbook(io.BytesIO(raw), read_only=True, data_only=False, keep_links=False)
    c = load_workbook(io.BytesIO(raw), read_only=True, data_only=True, keep_links=False)
    rows = []
    try:
        for sn in sheets or f.sheetnames:
            fi, ci = f[sn].iter_rows(), c[sn].iter_rows()
            header = [cell.value for cell in next(fi)]
            next(ci)
            if len([h for h in header if h is not None]) != len(set(h for h in header if h is not None)):
                raise ReproductionError('DUPLICATE_COLUMN_HEADER')
            for number, (fr, cr) in enumerate(zip(fi, ci, strict=True), 2):
                if not any(x.value is not None for x in fr): continue
                cells = {h:dict(cell=f'{get_column_letter(i)}{number}', value=x.value,
                                cache=y.value, type=x.data_type)
                         for i,(h,x,y) in enumerate(zip(header,fr,cr,strict=True),1) if h is not None}
                rows.append(dict(sheet=sn, excel_row=number, cells=cells))
    finally:
        f.close(); c.close()
    return rows


def fields(row): return {k:v['value'] for k,v in row['cells'].items()}


def resources(root):
    class Memory(ctypes.Structure):
        _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong),
                    *[(k,ctypes.c_ulonglong) for k in ('total','available','page_total',
                      'page_available','virtual_total','virtual_available','extended')]]
    m=Memory();m.length=ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return dict(logical_cpus=os.cpu_count(), memory_total_bytes=m.total,
                memory_available_bytes=m.available, disk_free_bytes=shutil.disk_usage(root).free,
                strategy='Sequential per-recording processing; no GPU or dependency changes.')


def archive_ref(root, name):
    p=source(root, '6.Reproducibility/'+name)
    verify_archive(p)
    return dict(path=p.relative_to(root).as_posix(), seal_sha256=sha(p/'FINAL_HASHES.json'))


def record_input(root, inputs, name, expected=None):
    current=snapshot(source(root, name))
    if expected is not None and current['sha256']!=expected:
        raise ReproductionError('INPUT_DIFFERS_FROM_FIXED_SOURCE')
    if name in inputs and inputs[name]!=current:
        raise ReproductionError('INPUT_CHANGED_DURING_RUN')
    inputs[name]=current
    return current


def prepare(root, out, inputs):
    arc=root/'6.Reproducibility'
    prior_pairs=load(arc/'finger_mr_score_preflight_20261202_01/pairs.json')
    mapping={}
    for pair in prior_pairs:
        s=pair['score'];key=s['score_subject']
        if key in mapping and mapping[key]!=s['subject']:
            raise ReproductionError('AMBIGUOUS_EXISTING_IDENTITY_MAPPING')
        mapping[key]=s['subject']
    cohort_name='6.Reproducibility/integration_20261201_01/cohort_manifest.json'
    record_input(root,inputs,cohort_name)
    cohort=load(source(root,cohort_name));jobs=[]
    for j in cohort['jobs']:
        if j['system']!='Vicon' and not j['staging_links']: continue
        motions=[s for s in j['sources'] if s['role']=='motion']
        if len(motions)!=1: raise ReproductionError('AMBIGUOUS_MANIFEST_MOTION')
        links=j['staging_links']
        start=1 if j['system']=='Vicon' else (
            int(float(links[0]['start_frame'])) if len(links)==1 and links[0]['start_valid']=='True' else None)
        jobs.append(dict(job_id=j['job_id'],subject=j['source_identity'],system=j['system'],
            task=j['task'],condition=j['condition'],capture_trial=j['capture_trial'],
            staging_trial=j['staging_trial'],path=motions[0]['path'],sha256=motions[0]['sha256'],
            start_1based=start,staging_links=links))
    score_name='All_Score.xlsx';record_input(root,inputs,score_name)
    raw_rows=sheet_rows(source(root,score_name));save(out/'score_cells.json',raw_rows)
    scores=[]
    for r in raw_rows:
        f=fields(r);task=canonical_task(r['sheet'])
        if canonical_task(f['task'])!=task or f['subject'] not in mapping:
            raise ReproductionError('SCORE_TASK_OR_IDENTITY_UNRESOLVED')
        scores.append(dict(subject=mapping[f['subject']],task=task,condition=f['mouse'],
            score_trial=f['trial'],Score=numeric_cell(r['cells'].get('Score')),
            accuracy=numeric_cell(r['cells'].get('accuracy')),
            hitcount=numeric_cell(r['cells'].get('hittcount')),
            score_source=dict(workbook=score_name,sha256=inputs[score_name]['sha256'],**r)))
    pairs,failures,unmatched=match_trials(scores,jobs)
    save(out/'pair_failures.json',failures);save(out/'unmatched_motion.json',unmatched)
    save(out/'pairs.json',pairs);save(out/'identity_mapping.json',mapping)
    return pairs,jobs,scores


def calculate_angles(root, out, pairs, inputs):
    metrics=[];failures=[];checks=[];quality=[]
    target=out/'signals';target.mkdir()
    for n,pair in enumerate(pairs,1):
        j,s=pair['motion'],pair['score']
        qc=dict(trial=j['job_id'],task=j['task'],subject=j['subject'],condition=j['condition'])
        try:
            record_input(root,inputs,j['path'],j['sha256'])
            if j['start_1based'] is None: raise ReproductionError('MISSING_UNIQUE_START')
            c=ezc3d.c3d(str(source(root,j['path'])))
            labels=list(c['parameters']['POINT']['LABELS']['value']);ids=locate_four(labels,j['system'])
            fs=float(c['header']['points']['frame_rate']);unit=list(c['parameters']['POINT']['UNITS']['value'])
            if fs!=float(c['parameters']['POINT']['RATE']['value'][0]) or len(unit)!=1 or not unit[0].strip():
                raise ReproductionError('CLOCK_OR_UNIT_UNRESOLVED')
            points=c['data']['points'][:3,ids,:].transpose(2,1,0)
            residuals=c['data']['meta_points']['residuals'][0,ids,:].T
            lo=j['start_1based']-1;hi=lo+int(TASK_SECONDS[j['task']]*fs)
            bad=(~np.isfinite(points[lo:hi]).all(axis=2)|~np.isfinite(residuals[lo:hi])|(residuals[lo:hi]<0))
            qc.update(raw_indices=[lo,hi],roles=[dict(role=role,label=labels[i],index=i,
                invalid_indices=(np.flatnonzero(bad[:,k])+lo).tolist()) for k,(role,i) in enumerate(zip(ROLES,ids))])
            result=duration_angles(points,residuals,fs,j['start_1based'],TASK_SECONDS[j['task']])
            check=angle_oracle(c,ids,j['start_1based'],TASK_SECONDS[j['task']],result)
            checks.append(dict(trial=j['job_id'],**check));del c
            np.savez_compressed(target/(j['job_id']+'.npz'),angles=result['angles'],
                                raw_indices=result['raw_indices'],filtered=result['filtered'])
            metrics.append(dict(subject=j['subject'],task=j['task'],condition=j['condition'],
                trial=j['job_id'],system=j['system'],capture_trial=j['capture_trial'],
                staging_trial=j['staging_trial'],seconds=TASK_SECONDS[j['task']],
                mean_angle=result['mean_angle'],sd_angle=result['sd_angle'],
                Score=s['Score'],accuracy=s['accuracy'],hitcount=s['hitcount'],
                motion_source=dict(path=j['path'],sha256=j['sha256'],fs=fs,unit=unit[0],
                    labels=[labels[i] for i in ids],indices=ids,raw_indices=result['raw_indices']),
                score_source=s['score_source']))
            qc['status']='SUCCESS'
        except Exception as exc:
            qc.update(status='REJECTED',reason=getattr(exc,'code','ANGLE_EXCEPTION'))
            failures.append(dict(pair=pair,reason=qc['reason'],detail=traceback.format_exc()))
        quality.append(qc);gc.collect()
        if n%24==0:print('ANGLE_CHECKPOINT',flush=True)
    save(out/'angle_failures.json',failures);save(out/'angle_oracle_checks.json',checks)
    save(out/'marker_quality.json',quality);save(out/'trial_metrics.json',metrics)
    pd.json_normalize(metrics).to_csv(out/'trial_metrics.csv',encoding='utf-8-sig',index=False)
    return metrics


def fit_endpoint(table, adjusted=False):
    return fit_association([dict(r,Score=r['endpoint_value']) for r in table],'Score',adjusted)


def coefficient(result,name='theta_W'):
    return result.get('coefficients',{}).get(name,{}) if result['status'] in ('SUCCESS','BOUNDARY') else {}


def flat_model(task,endpoint,model,result,family):
    c=coefficient(result)
    return dict(task=task,endpoint=endpoint,model=model,status=result['status'],
        reason=result.get('reason'),n_subjects=result.get('n_subjects'),beta=c.get('estimate'),
        ci_low=c.get('ci95',[None,None])[0],ci_high=c.get('ci95',[None,None])[1],
        p=c.get('p'),p_bonferroni=min(1.,family*c['p']) if c else None,
        family=family,unit='outcome units per degree',between=coefficient(result,'theta_B').get('estimate'))


def performance_analysis(out,metrics,scores):
    models={};flat=[];tables={};cohorts={};conditions={};leave_one=[]
    for task in TASK_SECONDS:
        rows=[r for r in metrics if r['task']==task]
        for endpoint in ('Score','accuracy','hitcount'):
            if endpoint=='hitcount' and task not in ('SmallFlick','LargeFlick'):continue
            table,cohort=endpoint_cells(rows,endpoint)
            cohort['selected_subjects']=sorted({r['subject'] for r in scores if r['task']==task})
            cohort['excluded_subjects']=sorted(set(cohort['selected_subjects'])-set(cohort['included_subjects']))
            key=task+'/'+endpoint;tables[key]=table;cohorts[key]=cohort
            for adjusted in (False,True):
                name='condition_adjusted' if adjusted else 'unadjusted'
                model=fit_endpoint(table,adjusted);models[key+'/'+name]=model
                flat.append(flat_model(task,endpoint,name,model,4 if endpoint=='Score' else 6))
            if endpoint=='Score' and len(cohort['included_subjects'])>=3:
                try:conditions[task]=secondary_conditions(table)
                except Exception as exc:conditions[task]=dict(status='FAILED',reason=str(type(exc).__name__))
                for subject in cohort['included_subjects']:
                    reduced=[r for r in table if r['subject']!=subject]
                    fitted=fit_endpoint(reduced,True)
                    leave_one.append(dict(task=task,left_out=subject,status=fitted['status'],
                                          beta=coefficient(fitted).get('estimate')))
        print('PERFORMANCE_TASK_CHECKPOINT',flush=True)
    save(out/'performance_models.json',models);save(out/'performance_tables.json',tables)
    save(out/'cohorts.json',cohorts);save(out/'angle_conditions.json',conditions)
    save(out/'leave_one_subject_out.json',leave_one)
    pd.DataFrame(flat).to_csv(out/'performance_summary.csv',encoding='utf-8-sig',index=False)
    return flat,tables,models,cohorts


def legacy_emg(root,out,jobs,inputs):
    by_stem=defaultdict(list)
    for j in jobs:by_stem[PureWindowsPath(j['path']).stem.casefold()].append(j)
    values=defaultdict(dict);evidence=[];rejected=[];flags=[]
    for task,name in BOOKS.items():
        relative='4. Statistics/'+name;record_input(root,inputs,relative)
        rows=sheet_rows(source(root,relative),SHEETS)
        for row in rows:
            record=dict(workbook=relative,workbook_sha256=inputs[relative]['sha256'],**row)
            f=fields(row);candidates=by_stem.get(PureWindowsPath(str(f.get('data_name',''))).stem.casefold(),[])
            try:
                if len(candidates)!=1: raise ReproductionError('LEGACY_FILENAME_NOT_UNIQUE_SELECTED_MOTION')
                j=candidates[0];parsed=parse_trial(f['data_name'])
                if (j['task']!=task or canonical_task(f['task'])!=task or f['mouse']!=j['condition']
                    or int(f['trial'])!=int(j['capture_trial']) or not parsed
                    or parsed['trial']!=int(j['capture_trial'])):
                    raise ReproductionError('LEGACY_ROW_SOURCE_KEY_CONFLICT')
                method=f['method'] if row['sheet']=='iMVC_cal' else SHEETS[row['sheet']][0]
                if method not in SHEETS[row['sheet']]:raise ReproductionError('UNKNOWN_LEGACY_METHOD')
                record.update(trial=j['job_id'],subject=j['subject'],system=j['system'],
                    motion_sha256=j['sha256'],window_match='NOT_ESTABLISHED_FOR_LEGACY_PROCESSING',
                    unit='LEGACY_VALUE_UNVERIFIED',method=method,status='SOURCE_KEY_MATCHED')
                for muscle in MUSCLES:
                    key=task+'/'+method+'/'+muscle
                    if j['job_id'] in values[key]:raise ReproductionError('DUPLICATE_LEGACY_METRIC_SOURCE')
                    value=numeric_cell(row['cells'].get(muscle))
                    values[key][j['job_id']]=value
                    if value is not None and ((method in ('mean','max','min') and value<0) or abs(value)>1e12):
                        flags.append(dict(key=key,trial=j['job_id'],value=value,reason='SIGN_OR_EXTREME_STORAGE_FLAG_NOT_AUTOMATIC_EXCLUSION'))
                evidence.append(record)
            except Exception as exc:
                rejected.append(dict(source=record,reason=getattr(exc,'code','LEGACY_ROW_EXCEPTION')))
    save(out/'legacy_emg_cells.json',evidence);save(out/'legacy_emg_rejections.json',rejected)
    save(out/'legacy_emg_quality_flags.json',flags)
    save(out/'legacy_emg_trial_values.json',values)
    return values,flags


def load_oracle():
    p=UNIT/'verification/finger_angle_statistics/oracle.py'
    spec=importlib.util.spec_from_file_location('block_oracle',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def emg_analysis(out,metrics,values):
    flat=[];models={};cohorts={};checks=[];oracle=load_oracle()
    for n,(key,emg) in enumerate(sorted(values.items()),1):
        task,metric,muscle=key.split('/')
        table,cohort=endpoint_cells([r for r in metrics if r['task']==task],'unused',emg)
        cohorts[key]=cohort
        cell_sd=float(np.std([r['endpoint_value'] for r in table],ddof=1)) if len(table)>1 else 0.
        # A standardized EMG outcome retains the slope in SD/degree without changing p.
        if cell_sd>np.finfo(float).eps:
            standardized=[dict(r,endpoint_value=r['endpoint_value']/cell_sd) for r in table]
            association=fit_endpoint(standardized,True)
        else:association=dict(status='FAILED',reason='CONSTANT_OR_MISSING_EMG',coefficients={})
        baseline=fit_association(table,'Score',True)
        joint=joint_score_model(table)
        if joint['status'] in ('SUCCESS','BOUNDARY'):
            truth=oracle.block_reml(joint['design'],joint['response'],joint['groups'])
            estimated=np.array([joint['coefficients'][c]['estimate'] for c in joint['design_columns']])
            error=float(np.max(abs(estimated-truth['beta'])))
            ok=bool(np.allclose(estimated,truth['beta'],rtol=2e-4,atol=2e-3))
            checks.append(dict(key=key,passed=ok,max_beta_error=error))
            if not ok:joint.update(status='ORACLE_MISMATCH',reason='INDEPENDENT_REML_DISAGREEMENT')
        a,b,j=coefficient(association),coefficient(baseline),coefficient(joint)
        e=coefficient(joint,'emg_W')
        flat.append(dict(task=task,metric=metric,muscle=muscle,n_subjects=len(cohort['included_subjects']),
            n_trials=len(cohort['included_trials']),angle_emg_status=association['status'],
            angle_emg_beta_sd_per_degree=a.get('estimate'),angle_emg_p=a.get('p'),
            angle_emg_p_bonf160=min(1.,160*a['p']) if a else None,
            baseline_status=baseline['status'],baseline_angle_beta=b.get('estimate'),
            joint_status=joint['status'],joint_angle_beta=j.get('estimate'),
            joint_angle_ci_low=j.get('ci95',[None,None])[0],joint_angle_ci_high=j.get('ci95',[None,None])[1],
            angle_beta_change=j['estimate']-b['estimate'] if j and b else None,
            joint_emg_beta=e.get('estimate'),joint_emg_p=e.get('p'),
            joint_emg_p_bonf160=min(1.,160*e['p']) if e else None,
            unit='legacy metric; standardization is statistical, not MVC normalization'))
        models[key]=dict(angle_emg=association,score_baseline=baseline,score_joint=joint)
        if n%8==0:print('LEGACY_EMG_CHECKPOINT',flush=True)
    save(out/'emg_models.json',models);save(out/'emg_cohorts.json',cohorts)
    save(out/'emg_joint_oracle_checks.json',checks)
    pd.DataFrame(flat).to_csv(out/'emg_summary.csv',encoding='utf-8-sig',index=False)
    return flat


def plots(out,flat,tables,models,emgflat):
    matplotlib.rcParams.update({'font.family':'Microsoft JhengHei','axes.unicode_minus':False,'pdf.fonttype':42})
    fig=Figure(figsize=(14,9),layout='constrained');axes=fig.subplots(2,2)
    for ax,task in zip(axes.flat,TASK_SECONDS):
        table=tables[task+'/Score'];frame=pd.DataFrame(table)
        if frame.empty:ax.set_title(task+'：無完整配對');continue
        xm=frame.groupby('subject').mean_angle.transform('mean');ym=frame.groupby('subject').Score.transform('mean')
        for c,color in zip(('I','B','HS','DA'),('#0072B2','#E69F00','#009E73','#CC79A7')):
            k=frame.condition==c;ax.scatter(frame.loc[k,'mean_angle']-xm[k],frame.loc[k,'Score']-ym[k],label=c,c=color,s=32)
        model=models[task+'/Score/unadjusted'];co=coefficient(model)
        if co:
            x=np.linspace(float((frame.mean_angle-xm).min()),float((frame.mean_angle-xm).max()),100)
            ax.plot(x,co['estimate']*x,c='black',lw=1.5)
            a,b=co['ci95'];ax.fill_between(x,np.minimum(a*x,b*x),np.maximum(a*x,b*x),color='black',alpha=.1)
        ax.axhline(0,color='#cccccc',lw=.6);ax.axvline(0,color='#cccccc',lw=.6)
        ax.set(title=f'{task}：{frame.subject.nunique()} 人，{TASK_SECONDS[task]} 秒',
               xlabel='角度相對於個人平均 (°)',ylabel='分數相對於個人平均')
        ax.legend(ncol=4,fontsize=8)
    fig.suptitle('中指–無名指三維夾角與表現｜同一人四產品條件之探索',fontsize=17)
    fig.savefig(out/'within_subject.png',dpi=180);fig.savefig(out/'within_subject.pdf');fig.clear()
    fig=Figure(figsize=(14,9),layout='constrained');axes=fig.subplots(2,2)
    for ax,task in zip(axes.flat,TASK_SECONDS):
        frame=pd.DataFrame(tables[task+'/Score'])
        if frame.empty:continue
        for _,g in frame.groupby('subject'):
            g=g.set_index('condition').reindex(['I','B','HS','DA'])
            ax.plot(range(4),g.mean_angle,c='#999999',alpha=.55,marker='o',ms=3)
        means=frame.groupby('condition').mean_angle.mean().reindex(['I','B','HS','DA'])
        ax.plot(range(4),means,c='#0072B2',marker='o',lw=3)
        ax.set(xticks=range(4),xticklabels=['I','B','HS','DA'],ylabel='M–R角度 (°)',title=task)
    fig.suptitle('每人每條件平均角度｜灰線為個人、藍線為平均；無推論誤差棒')
    fig.savefig(out/'paired_angles.png',dpi=180);fig.savefig(out/'paired_angles.pdf');fig.clear()
    frame=pd.DataFrame(emgflat)
    if not frame.empty:
        fig=Figure(figsize=(16,8),layout='constrained');axes=fig.subplots(1,2)
        names=[m.replace('Extensor ','Ext. ').replace('Flexor ','Flex. ') for m in MUSCLES]
        for ax,method,title in zip(axes,('mean','median_frequency_slope'),('舊表平均振幅','舊表中位頻率趨勢斜率')):
            matrix=np.full((8,4),np.nan)
            for i,muscle in enumerate(MUSCLES):
                for j,task in enumerate(TASK_SECONDS):
                    r=frame[(frame.muscle==muscle)&(frame.task==task)&(frame.metric==method)]
                    if len(r):matrix[i,j]=r.iloc[0].angle_emg_beta_sd_per_degree
            lim=max(.05,float(np.nanmax(abs(matrix))) if np.isfinite(matrix).any() else .05)
            im=ax.imshow(matrix,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
            ax.set(xticks=range(4),xticklabels=list(TASK_SECONDS),yticks=range(8),yticklabels=names,title=title)
            ax.tick_params(axis='x',rotation=30)
            for i in range(8):
                for j in range(4):
                    ax.text(j,i,f'{matrix[i,j]:.2f}' if np.isfinite(matrix[i,j]) else '未估',ha='center',va='center',fontsize=9)
            fig.colorbar(im,ax=ax,label='EMG cell SD / 角度1°；已調整產品')
        fig.suptitle('EMG探索：舊處理／同步／MVC未驗證；顏色與數值不代表顯著或因果',fontsize=15)
        fig.savefig(out/'emg_heatmap.png',dpi=180);fig.savefig(out/'emg_heatmap.pdf');fig.clear()


def report(out,flat,cohorts,emgflat,metrics,pairs,flags,prior_comparison):
    perf=pd.DataFrame(flat);emg=pd.DataFrame(emgflat)
    primary=perf[(perf.endpoint=='Score') & (perf.model=='unadjusted')]
    adjusted=perf[(perf.endpoint=='Score') & (perf.model=='condition_adjusted')]
    counts=[]
    for task in TASK_SECONDS:
        original=[p for p in pairs if p['motion']['task']==task]
        ok=[r for r in metrics if r['task']==task];co=cohorts[task+'/Score']
        counts.append(dict(task=task,seconds=TASK_SECONDS[task],selected_trials=len(original),angle_valid=len(ok),
                           paired_trials=len(co['included_trials']),subjects=len(co['included_subjects'])))
    cols=['task','n_subjects','status','beta','ci_low','ci_high','p','p_bonferroni']
    lead=[]
    for r in primary.to_dict('records'):
        if pd.notna(r['beta']):lead.append(f"{r['task']}：每增加1°，人內分數差 {r['beta']:.2f}，95% CI [{r['ci_low']:.2f}, {r['ci_high']:.2f}]；p={r['p']:.4g}，四任務校正p={r['p_bonferroni']:.4g}。")
        else:lead.append(f"{r['task']}：模型{r['status']}，不可解讀斜率。")
    paragraphs=[
      '本報告回答同一人不同產品條件的平均三維指節段角是否伴隨表現差異；不代表把手指張開會改善表現。時間SD另列描述，未將幾千個樣本當獨立受試者。',
      '資料為同一批12名來源受試者的探索再分析。GridShot 150秒，其他任務20秒；Vicon第一樣本、Cortex唯一分期start−1。逐來源MR四標記重新檢核，無補值。',
      '各任務獨立建模，避免混合任務分數尺度。每人每產品用完全相同有效角度–表現試次等權平均；四產品完整才納入。EMG子分析使用自身完整四產品集合，模型加入EMG前後集合完全一致。',
      'REML/BFGS隨機截距、角度人內／人間分解；主模型與產品調整敏感度分開。CI為單項normal Wald95%，不是多重比較同時CI；12個以下群組的小樣本近似可能偏樂觀。四任務Score斜率Bonferroni×4；accuracy四項＋hitcount兩項×6。',
      '角度、產品與EMG是同時觀察；產品可能同時改變握姿、EMG與表現。產品調整後估計的意義與未調整不同，兩者差異不能直接歸因於角度本身。',
      '成績工作簿缺乏獨立計分時間戳、duration與計分演算法。來源key支持同試次配對，不保證20／150秒與實際計分窗完全相同；accuracy/hitcount可能構成Score，不能算獨立重複證據。',
      'EMG固定使用無版本尾碼All_<task>.xlsx的iMVC_cal(mean/max/min)、MedFreq與iMVCslope。只連唯一原motion檔名及一致任務／產品／試次；沒有混用_ed平均表，也沒有補成12人。',
      'EMG保留舊欄名的肌群標籤，但貼點、同步、處理與MVC未驗證，舊表窗與本輪角度窗一致性亦未證實；不稱正式%MVC或已重算RMS。統計標準化只除以cell SD，不能使MVC校正有效。',
      'EMG模型：先估角度→EMG，再比較同一子樣本產品調整的Score~角度與Score~角度+EMG。EMG分解人內／人間；係數變小只能描述統計調整，不能證明中介。未做因果間接效果、未用REML似然比較不同固定效果。',
      'EMG角度關聯與joint EMG人內係數各有固定160比較家族（四任務×八肌群×五指標）。所有結果與失敗保留；原始p只作探索線索。負振幅與絕對值>1e12另外flag，不按結果刪值。',
      f'舊EMG儲存品質flags共 {len(flags)} 個；詳見legacy_emg_quality_flags.json。Flag表示需回查來源，不能當成特殊生理現象。',
      '舊開啟報告的I–M角度結果不適用此M–R問題。本輪SmallFlick與已更正MR封存逐試次對照見prior_mr_comparison.json；這是同資料的實作一致性，不是獨立研究驗證。']
    status_table=emg.groupby(['task','metric']).agg(subjects=('n_subjects','max'),
        models=('muscle','count'),angle_emg_success=('angle_emg_status',lambda x:sum(x=='SUCCESS')),
        joint_success=('joint_status',lambda x:sum(x=='SUCCESS'))).reset_index()
    signal=emg[(emg.angle_emg_p_bonf160<.05)|(emg.joint_emg_p_bonf160<.05)]
    body=['# 中指–無名指夾角、四任務表現與舊EMG：探索報告','\n'.join(lead),
          '## 範圍與可解讀性','\n\n'.join(paragraphs),'## 實際納入',pd.DataFrame(counts).to_html(index=False),
          '## 表現主模型',primary[cols].to_html(index=False,float_format=lambda x:f'{x:.5g}'),
          '## 產品調整敏感度',adjusted[cols].to_html(index=False,float_format=lambda x:f'{x:.5g}'),
          '## 全部表現指標',perf.to_html(index=False,float_format=lambda x:f'{x:.5g}'),
          '## EMG覆蓋與模型狀態',status_table.to_html(index=False),
          '## 通過EMG多重比較門檻的結果',('沒有通過固定160比較家族校正的結果。' if signal.empty else signal.to_html(index=False,float_format=lambda x:f'{x:.5g}')),
          '## 圖表','![人內角度與分數](within_subject.png)','![條件角度](paired_angles.png)',
          '![EMG探索](emg_heatmap.png)','## 全部EMG結果（含失敗）',emg.to_html(index=False,float_format=lambda x:f'{x:.5g}'),
          '## 可追溯輸出','[逐試次CSV](trial_metrics.csv) · [全部表現CSV](performance_summary.csv) · [全部EMG CSV](emg_summary.csv) · [完整模型](emg_models.json) · [納入集合](cohorts.json) · [EMG集合](emg_cohorts.json) · [原始cells](legacy_emg_cells.json) · [QC flags](legacy_emg_quality_flags.json) · [原始角度核對](angle_oracle_checks.json) · [EMG模型獨立核對](emg_joint_oracle_checks.json) · [失敗](angle_failures.json) · [輸入hash](inputs_before.json) · [方法規格](SPEC.md)']
    text='\n\n'.join(body)+'\n';(out/'REPORT.md').write_text(text,encoding='utf-8')
    # All local content is escaped except the explicitly generated pandas tables.
    pieces=[]
    for part in body:
        if part.startswith('<table'):pieces.append(part)
        elif part.startswith('!['):
            src=part.split('](')[1][:-1];pieces.append(f'<img src="{html.escape(src)}" alt="分析圖表">')
        elif part.startswith('# '):pieces.append('<h1>'+html.escape(part[2:])+'</h1>')
        elif part.startswith('## '):pieces.append('<h2>'+html.escape(part[3:])+'</h2>')
        else:pieces.append('<p>'+html.escape(part).replace('\n','<br>')+'</p>')
    document='<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>M–R探索分析</title><style>body{font-family:"Microsoft JhengHei",sans-serif;max-width:1450px;margin:32px auto;padding:0 24px;color:#213547;line-height:1.75}table{border-collapse:collapse;display:block;overflow:auto;font-size:12px}th,td{padding:7px;border:1px solid #d5dce1}th{background:#e8f0f7}img{max-width:100%}h1{color:#006a81}h2{margin-top:42px}p{white-space:normal}</style>'+''.join(pieces)+'</html>'
    (out/'REPORT.html').write_text(document,encoding='utf-8')
    save(out/'summary.json',dict(counts=counts,primary=primary.to_dict('records'),
        adjusted=adjusted.to_dict('records'),emg_signals=signal.to_dict('records'),
        emg_model_status=Counter(emg.joint_status),prior_mr_comparison=prior_comparison))


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prior-attempt',type=Path);a=parser.parse_args(argv)
    root=a.data_root.absolute()
    try:
        validate_destination(root,a.output)
        out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        if a.prior_attempt:
            prior=source(root,str(a.prior_attempt.absolute().relative_to(root)))
            save(out/'prior_attempt.json',dict(path=prior.relative_to(root).as_posix(),
                files={p.relative_to(prior).as_posix():sha(p) for p in prior.rglob('*') if p.is_file()}))
        inputs={};refs=[archive_ref(root,n) for n in ('finger_mr_score_analysis_20261202_01',
            'finger_mr_score_preflight_20261202_01','integration_20261201_01')]
        save(out/'resources.json',resources(root))
        shutil.copyfile(UNIT/'verification/asymmetry_exploration/SPEC.md',out/'SPEC.md')
        for name in ('asymmetry_exploration.py','asymmetry_exploration_run.py'):
            shutil.copyfile(UNIT/'tools'/name,out/name)
        pairs,jobs,scores=prepare(root,out,inputs)
        metrics=calculate_angles(root,out,pairs,inputs)
        old={r['trial']:r for r in load(root/'6.Reproducibility/finger_mr_score_analysis_20261202_01/trial_metrics.json')}
        comparison=[]
        for r in metrics:
            if r['task']=='SmallFlick' and r['trial'] in old:
                ok=bool(np.allclose([r['mean_angle'],r['sd_angle']],
                    [old[r['trial']]['mean_angle'],old[r['trial']]['sd_angle']],atol=1e-10,rtol=1e-10))
                comparison.append(dict(trial=r['trial'],passed=ok))
        save(out/'prior_mr_comparison.json',comparison)
        if not comparison or not all(r['passed'] for r in comparison):raise ReproductionError('PRIOR_MR_INCONSISTENT')
        flat,tables,models,cohorts=performance_analysis(out,metrics,scores)
        values,flags=legacy_emg(root,out,jobs,inputs)
        emgflat=emg_analysis(out,metrics,values)
        plots(out,flat,tables,models,emgflat)
        report(out,flat,cohorts,emgflat,metrics,pairs,flags,dict(checked=len(comparison),passed=all(r['passed'] for r in comparison)))
        save(out/'inputs_before.json',inputs)
        after={name:snapshot(source(root,name)) for name in inputs}
        save(out/'inputs_after.json',after)
        if inputs!=after:raise ReproductionError('INPUT_CHANGED')
        for ref in refs:verify_archive(root/ref['path'],ref['seal_sha256'])
        save(out/'run.json',dict(status='EXPLORATORY_WITH_EXPLICIT_LEGACY_EMG_LIMITS',definition='M-R',
            task_seconds=TASK_SECONDS,filter=FILTER,provenance=provenance(),prior_archives=refs,
            spec_sha256=sha(out/'SPEC.md'),source_invariance=True,method_judge='PROVISIONAL',
            causal_or_mediation_claim='NOT_SUPPORTED',legacy_emg_window_equivalence='NOT_ESTABLISHED'))
        seal(out);print('EXPLORATORY_STAGE_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_EXPLORATORY_STAGE');return 1


if __name__=='__main__':raise SystemExit(main())
