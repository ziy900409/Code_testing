"""Read-only twelve-person EMG/MVC/source-version audit; never computes new EMG."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
import html
import io
import json
import math
from pathlib import Path,PureWindowsPath
import shutil
import traceback

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from emg_source_completeness import MUSCLES,index_jobs,audit_row,compare_versions
from asymmetry_exploration_run import BOOKS
from reproduction_io import (UNIT,load,source,snapshot,sha,new_archive,verify_archive,seal,provenance)
from repro_audit import validate_destination

TASKS=('GridShot','LargeFlick','SmallFlick','SmallTrack')
SHEETS=('iMVC_cal','MedFreq','iMVCslope')


def clean(value):
    if isinstance(value,float) and not math.isfinite(value):return {'nonfinite':str(value)}
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [clean(v) for v in value]
    if isinstance(value,datetime):return value.isoformat()
    return value


def save(path,value):
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(clean(value),f,ensure_ascii=True,indent=2,allow_nan=False);f.write('\n')


def pin(root,path):
    p=source(root,path);verify_archive(p)
    return p,dict(path=path,seal_sha256=sha(p/'FINAL_HASHES.json'))


def coordinate_rows(path,sheet):
    raw=path.read_bytes()
    f=load_workbook(io.BytesIO(raw),read_only=True,data_only=False,keep_links=False)
    c=load_workbook(io.BytesIO(raw),read_only=True,data_only=True,keep_links=False)
    rows=[]
    try:
        fi=f[sheet].iter_rows();ci=c[sheet].iter_rows()
        headers=[cell.value for cell in next(fi)];next(ci);counts=Counter(headers)
        for number,(fr,cr) in enumerate(zip(fi,ci,strict=True),2):
            if not any(x.value is not None for x in fr):continue
            cells={}
            for col,(h,x,y) in enumerate(zip(headers,fr,cr,strict=True),1):
                letter=get_column_letter(col)
                key=h if isinstance(h,str) and counts[h]==1 else f'{h}@{letter}'
                cells[key]=dict(header=h,cell=f'{letter}{number}',value=x.value,cache=y.value,type=x.data_type)
            rows.append(dict(sheet=sheet,excel_row=number,cells=cells))
        duplicates=[dict(header=h,count=n) for h,n in counts.items() if h is not None and n>1]
        return rows,duplicates
    finally:f.close();c.close()


def run(root,out,previous=None):
    inputs={};missing_sources=[]
    def inspect(name,expected=None):
        try:
            path=source(root,name)
            if not path.is_file():
                result=dict(path=name,status='MISSING_FILE');missing_sources.append(result);return result
            current=snapshot(path)
            if name in inputs and inputs[name]!=current:raise RuntimeError('SOURCE_CHANGED_WITHIN_AUDIT')
            inputs[name]=current
            return dict(path=name,status='PRESENT',baseline_hash_equal=current['sha256']==expected if expected else None,**current)
        except Exception:
            result=dict(path=name,status='SOURCE_INSPECTION_ERROR',detail=traceback.format_exc());missing_sources.append(result);return result
    angles,angle_ref=pin(root,'6.Reproducibility/cortex_staging_mr_angles_20261202_02')
    prior,prior_ref=pin(root,'6.Reproducibility/asymmetry_mr_emg_report_20261202_02')
    original,original_ref=pin(root,'6.Reproducibility/integration_20261201_01')
    mvc_archive,mvc_ref=pin(root,'6.Reproducibility/finger_angle_score_report_20261202_01')
    storage_archive,storage_ref=pin(root,'6.Reproducibility/finger_angle_score_analysis_20261202_02')
    refs=[angle_ref,prior_ref,original_ref,mvc_ref,storage_ref]
    if previous:
        _,previous_ref=pin(root,previous.absolute().relative_to(root).as_posix());refs.append(previous_ref)
    jobs=load(angles/'jobs.json');index=index_jobs(jobs);byid={j['job_id']:j for j in jobs}
    mapping=load(angles/'identity_mapping.json');score_names={v:k for k,v in mapping.items()}
    cohort=load(original/'cohort_manifest.json');original_jobs={j['job_id']:j for j in cohort['jobs']}
    identities={s['canonical_id']:s for s in cohort['source_identities']}
    mvc_saved={r['source']['path']:r for r in load(mvc_archive/'mvc_workbooks.json')}
    storage={r['trial']:r for r in load(storage_archive/'emg_quality.json')}
    angle_metrics={r['trial']:r for r in load(angles/'trial_angles.json')}
    for path in ('1.Motion/2.Cortex/ZowieAsymmetry3run_StagingFile_0327.xlsx','All_Score.xlsx'):
        inspect(path)
    raw=[];references={}
    for j in jobs:
        old=original_jobs[j['job_id']]
        motion=inspect(j['path'],j['sha256'])
        emg_candidates=[s for s in old['sources'] if s['role']=='emg']
        mvc_candidates=[s for s in old['sources'] if s['role']=='mvc']
        row=dict(trial=j['job_id'],subject=j['subject'],score_subject=score_names[j['subject']],
                 task=j['task'],condition=j['condition'],system=j['system'],motion=motion,
                 capture_trial=j['capture_trial'],staging_trial=j['staging_trial'],start_1based=j['start_1based'])
        if len(emg_candidates)==1:
            e=emg_candidates[0];row['emg']=inspect(e['path'],e['sha256'])
            if j['system']=='Cortex':
                stage_name=j['staging_evidence']['cells']['EMG_File']['value']
                row['stage_emg_filename']=stage_name
                row['stage_emg_filename_matches_manifest']=PureWindowsPath(e['path']).name.casefold()==str(stage_name).casefold()
        else:row['emg']=dict(status='NONUNIQUE_EMG_SOURCE',candidates=emg_candidates)
        if len(mvc_candidates)==1:
            v=mvc_candidates[0];ref=inspect(v['path'],v['sha256']);row['mvc_reference']=ref
            saved=mvc_saved.get(v['path'])
            references[j['subject']]=dict(subject=j['subject'],reference=ref,
                archived_saved_status=saved.get('status') if saved else 'NO_PRIOR_SAVED_AUDIT',
                archived_source_hash_equal=bool(saved and saved['source_before']['sha256']==ref.get('sha256')),
                formal_usable=False,gate=saved.get('gate') if saved else 'FORMAL_REFERENCE_NOT_ESTABLISHED')
        else:row['mvc_reference']=dict(status='NONUNIQUE_MVC_REFERENCE',candidates=mvc_candidates)
        q=storage.get(j['job_id'])
        qsource=q.get('source',{}) if q else {}
        valid_old_qc=bool(q and isinstance(qsource,dict) and qsource.get('sha256')==row['emg'].get('sha256'))
        row['archived_emg_storage_qc']=dict(status=q.get('storage_status') if valid_old_qc else 'NOT_REVALIDATED_PER_CHANNEL',
            source_hash_pinned=valid_old_qc,scope='Historical SmallFlick storage only, not formal synchronization')
        row['valid_mr_angle_available']=j['job_id'] in angle_metrics
        raw.append(row)
    save(out/'raw_trial_sources.json',raw);save(out/'mvc_references.json',list(references.values()))
    native_mvc=[]
    for subject,identity in identities.items():
        if subject not in score_names:continue
        folder=root/('1.Motion/1.Vicon' if identity['system']=='Vicon' else '3.EMG')/identity['directory_id']
        if not folder.is_dir():continue
        for path in sorted(folder.rglob('*')):
            if path.is_file() and path.suffix.lower() in ('.c3d','.csv','.hpf') and 'mvc' in str(path.relative_to(folder)).lower():
                native_mvc.append(dict(subject=subject,system=identity['system'],**inspect(path.relative_to(root).as_posix())))
    save(out/'raw_mvc_files.json',native_mvc)
    processed=[]
    for subject,identity in identities.items():
        if subject not in score_names:continue
        folder=root/'4.ProcessData'/identity['directory_id']
        files=[p for p in folder.rglob('*') if p.is_file()] if folder.is_dir() else []
        processed.append(dict(subject=subject,folder=folder.relative_to(root).as_posix(),
            extension_counts=dict(Counter(p.suffix.lower() for p in files)),
            non_mvc_tables=[p.relative_to(root).as_posix() for p in files if p.suffix.lower() in ('.csv','.xlsx','.xls') and 'mvc' not in p.relative_to(folder).as_posix().lower()]))
    save(out/'processed_artifact_inventory.json',processed)
    books=sorted(p for p in (root/'4. Statistics').rglob('*.xlsx') if not p.name.startswith('~$'))
    other_books=[]
    for path in sorted(root.rglob('*.xlsx')):
        rel=path.relative_to(root)
        if path.name.startswith('~$') or rel.parts[0] in ('4. Statistics','4.ProcessData','6.Reproducibility'):continue
        entry=dict(source=inspect(rel.as_posix()))
        try:
            w=load_workbook(path,read_only=True,data_only=False,keep_links=False);entry['sheets']=w.sheetnames;w.close()
            entry['has_target_emg_sheets']=bool(set(entry['sheets'])&set(SHEETS))
            if entry['has_target_emg_sheets']:books.append(path)
        except Exception:entry['status']='SCHEMA_READ_ERROR';entry['detail']=traceback.format_exc()
        other_books.append(entry)
    save(out/'other_workbook_inventory.json',other_books)
    book_set=sorted(p.relative_to(root).as_posix() for p in books)
    rows=[];book_audit=[]
    for n,path in enumerate(books,1):
        name=path.relative_to(root).as_posix();entry=dict(source=inspect(name),sheets=[])
        try:
            w=load_workbook(path,read_only=True,data_only=False,keep_links=False)
            available=set(w.sheetnames);w.close()
            for sheet in SHEETS:
                if sheet not in available:entry['sheets'].append(dict(sheet=sheet,status='ABSENT'));continue
                try:
                    saved_rows,duplicates=coordinate_rows(path,sheet)
                    parsed=[audit_row(r,index,name) for r in saved_rows]
                    rows.extend(parsed)
                    entry['sheets'].append(dict(sheet=sheet,status='READ',rows=len(parsed),duplicate_headers=duplicates,
                        row_status_counts=dict(Counter(r['status'] for r in parsed))))
                except Exception:
                    entry['sheets'].append(dict(sheet=sheet,status='READ_OR_SCHEMA_ERROR',detail=traceback.format_exc()))
        except Exception:entry['status']='WORKBOOK_READ_ERROR';entry['detail']=traceback.format_exc()
        book_audit.append(entry)
        if n%8==0:print('WORKBOOK_AUDIT_CHECKPOINT',flush=True)
    save(out/'workbook_audit.json',book_audit);save(out/'summary_row_lineage.json',rows)
    versions=compare_versions(rows,include_metadata_conflicts=True);save(out/'version_comparisons.json',versions)
    pd.DataFrame([{k:v for k,v in r.items() if k!='sources'} for r in versions]).to_csv(out/'version_comparisons.csv',index=False,encoding='utf-8-sig')
    selected_paths={'4. Statistics/'+s for s in BOOKS.values()}
    mean_rows=[r for r in rows if r.get('numeric_source_candidate') and r.get('metric')=='mean']
    compatible_mean=[r for r in mean_rows if r['complete_numeric_trial_candidate']]
    current={r['trial'] for r in compatible_mean if r['workbook'] in selected_paths}
    any_summary={r['trial'] for r in mean_rows}
    compatible_summary={r['trial'] for r in compatible_mean}
    same_vectors=defaultdict(list)
    for r in mean_rows:same_vectors[(r['task'],tuple(r['vector']))].append(r)
    fingerprint_flags=[]
    for (task,_),group in same_vectors.items():
        trials={r['trial'] for r in group}
        if len(trials)>1:fingerprint_flags.append(dict(task=task,distinct_trials=len(trials),
            trials=sorted(trials),reason='IDENTICAL_EIGHT_SAVED_MEAN_VALUES_DIFFERENT_RECORDINGS_NOT_PROOF_OF_COPYING',
            sources=[dict(workbook=r['workbook'],sheet=r['sheet'],excel_row=r['excel_row']) for r in group]))
    save(out/'cross_recording_fingerprints.json',fingerprint_flags)
    changing_mean={r['trial'] for r in versions if r['metric']=='mean' and r['status']=='SAVED_VALUE_DIFFERENCE'}
    task_table=[];subject_table=[]
    for subject in sorted(score_names,key=lambda s:int(score_names[s][1:])):
        own=[r for r in raw if r['subject']==subject];native=[r for r in native_mvc if r['subject']==subject]
        record=dict(subject=subject,score_subject=score_names[subject],system=own[0]['system'],expected_trials=len(own),
            raw_emg_files_present=sum(r['emg']['status']=='PRESENT' for r in own),
            raw_emg_baseline_hash_matches=sum(r['emg'].get('baseline_hash_equal') is True for r in own),
            mvc_reference_status=references.get(subject,{}).get('reference',{}).get('status','MISSING'),
            raw_mvc_file_count=len(native),raw_mvc_extensions=dict(Counter(PureWindowsPath(r['path']).suffix.lower() for r in native)),
            current_summary_trials=sum(r['trial'] in current for r in own),
            all_candidate_summary_trials=sum(r['trial'] in any_summary for r in own),
            metadata_compatible_summary_trials=sum(r['trial'] in compatible_summary for r in own),
            mean_trials_with_version_differences=sum(r['trial'] in changing_mean for r in own),
            archived_storage_qc_pinned_trials=sum(r['archived_emg_storage_qc']['source_hash_pinned'] for r in own),
            formal_emg_mvc_usable='NOT_ESTABLISHED')
        subject_table.append(record)
        for task in TASKS:
            group=[r for r in own if r['task']==task];ids={r['trial'] for r in group}
            task_table.append(dict(subject=subject,score_subject=score_names[subject],system=record['system'],task=task,
                expected_trials=len(group),raw_emg_present=sum(r['emg']['status']=='PRESENT' for r in group),
                current_summary_trials=len(ids&current),all_candidate_summary_trials=len(ids&any_summary),
                metadata_compatible_summary_trials=len(ids&compatible_summary),
                mean_version_difference_trials=len(ids&changing_mean),
                valid_mr_angle_trials=sum(r['valid_mr_angle_available'] for r in group),
                candidate_mean_and_angle_trials=sum(r['trial'] in any_summary and r['valid_mr_angle_available'] for r in group)))
    pd.DataFrame(subject_table).to_csv(out/'subjects.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(task_table).to_csv(out/'subject_tasks.csv',index=False,encoding='utf-8-sig')
    save(out/'subjects.json',subject_table);save(out/'subject_tasks.json',task_table)
    coverage=[]
    for task in TASKS:
        selected=[r for r in task_table if r['task']==task]
        coverage.append(dict(task=task,people=len(selected),raw_complete=sum(r['raw_emg_present']==r['expected_trials'] for r in selected),
            current_summary_complete=sum(r['current_summary_trials']==r['expected_trials'] for r in selected),
            any_candidate_summary_complete=sum(r['all_candidate_summary_trials']==r['expected_trials'] for r in selected),
            metadata_compatible_summary_complete=sum(r['metadata_compatible_summary_trials']==r['expected_trials'] for r in selected),
            mean_version_difference_trials=sum(r['mean_version_difference_trials'] for r in selected)))
    warnings=[x for b in book_audit for x in b['sheets'] if x['status']=='READ_OR_SCHEMA_ERROR']
    selected_status=Counter(r['status'] for r in rows)
    summary=dict(coverage=coverage,subjects=len(subject_table),selected_trials=len(jobs),workbooks=len(books),
        worksheet_read_errors=len(warnings),row_status_counts=dict(selected_status),
        cross_recording_fingerprint_flags=len(fingerprint_flags),
        version_status_counts=dict(Counter(v['status'] for v in versions)),
        current_summary_subjects=[r['score_subject'] for r in subject_table if r['current_summary_trials']==r['expected_trials']],
        all_candidate_summary_subjects=[r['score_subject'] for r in subject_table if r['all_candidate_summary_trials']==r['expected_trials']],
        missing_source_count=len(missing_sources),formal_usable=False,new_emg_computed=False)
    save(out/'summary.json',summary);save(out/'missing_or_inspection_errors.json',missing_sources)
    report(out,subject_table,task_table,coverage,summary,rows,versions)
    save(out/'inputs_before.json',inputs)
    after={name:snapshot(source(root,name)) for name in inputs}
    if after!=inputs:raise RuntimeError('SOURCE_BYTES_CHANGED_DURING_AUDIT')
    current_set=sorted([p.relative_to(root).as_posix() for p in (root/'4. Statistics').rglob('*.xlsx') if not p.name.startswith('~$')]+
        [e['source']['path'] for e in other_books if e.get('has_target_emg_sheets')])
    if current_set!=book_set:raise RuntimeError('WORKBOOK_INVENTORY_CHANGED_DURING_AUDIT')
    save(out/'inputs_after.json',after)
    for ref in refs:verify_archive(root/ref['path'],ref['seal_sha256'])
    save(out/'run.json',dict(status='READ_ONLY_EMG_SOURCE_COMPLETENESS_AUDIT',prior_archives=refs,
        provenance=provenance(),source_invariance=True,workbook_inventory_invariance=True,
        methods_recomputed=False,formal_emg_usable=False,scope='Source coverage and saved numeric agreement only'))


def report(out,subjects,tasks,coverage,summary,rows,versions):
    frame=pd.DataFrame(subjects);bytask=pd.DataFrame(tasks);cov=pd.DataFrame(coverage)
    fields=['score_subject','system','expected_trials','raw_emg_files_present','mvc_reference_status',
            'raw_mvc_file_count','current_summary_trials','all_candidate_summary_trials','metadata_compatible_summary_trials','mean_trials_with_version_differences']
    missing_before={s['subject'] for s in subjects if s['current_summary_trials']<s['expected_trials']}
    files=defaultdict(set)
    for r in rows:
        if r.get('subject') in missing_before and r.get('numeric_source_candidate') and r.get('metric')=='mean':
            files[(r['task'],r['workbook'])].add(r['trial'])
    recovered=[dict(task=t,workbook=w,unique_trials=len(ids)) for (t,w),ids in sorted(files.items())]
    sections=[('十二人EMG來源完整性查核',1),
        ('本輪只檢查來源與已儲存摘要，沒有重算EMG或執行產品／夾角檢定。B主對照與肌群模式的圖表應在來源版本決定後建立。',0),
        ('來源覆蓋與正式可用分開',2),
        ('原始檔與MVC工作簿存在、摘要可唯一連回錄製、數值有限、不同版本一致、處理與同步可用，是不同層次。下列完整性不等於正式RMS/%MVC或生理機制驗證。',0),
        (cov.to_html(index=False),3),('十二人逐項清單',2),(frame[fields].to_html(index=False),3),
        ('先前缺少受試者的候選摘要位置',2),
        (pd.DataFrame(recovered).to_html(index=False) if recovered else '本次掃描未找到能唯一連回這四名受試者的逐試次八肌群平均振幅摘要。',3 if recovered else 0),
        ('部分舊表把完整錄製檔名放在subject欄，而非data_name。此查核按完整stem在已確認的錄製全集唯一解析；不把subject欄的單獨代號當成全域身分，也不以檔名含vicon或日期較新判定正確版本。',0),
        ('每人每任務完整性',2),(bytask.to_html(index=False),3),
        ('版本一致性',2),
        ('同一來源＋同指標的八個具名肌群儲存值做精確比較。包含可唯一連回檔名但metadata有矛盾的候選，metadata_compatible_rows另列。EXACT_NUMERIC_AGREEMENT表示儲存數值一致；SAVED_VALUE_DIFFERENCE表示存在差異，本輪未選用任何一版來消除差異，也沒有設定事後容差。即使數值一致，也不能證明歷史處理流程正確。',0),
        (pd.DataFrame([dict(status=k,groups=v) for k,v in summary['version_status_counts'].items()]).to_html(index=False),3),
        ('MVC與原始儲存證據',2),
        ('raw_mvc_file_count是候選檔案數，不是獨立MVC試次數；CSV/HPF可能是同一錄製的不同格式。MVC參考工作簿的formal_usable維持未建立。SmallFlick的既有逐通道儲存QC只在來源hash相同時引用，沒有擴大為其他任務或完整同步證明。',0),
        ('夾角與EMG的完整性不混為一談',2),
        ('EMG檔或摘要完整，仍可能因手指標記缺失而無法做同試次夾角關聯；valid_mr_angle_trials與candidate_mean_and_angle_trials分欄記錄。遊戲成績缺失不會排除本輪EMG來源。',0),
        ('後續處理原則',2),
        ('先按逐試次來源、同指標與版本差異紀錄選定可追溯摘要。若版本或處理無法統一，再以十二人相同流程重算；不能只把缺的四人以另一套未確認流程補入。正式EMG分析仍需通道貼點、同步、前處理與MVC分母依據。',0),
        ('可追溯產物',2),
        ('subjects.csv | subject_tasks.csv | raw_trial_sources.json | raw_mvc_files.json | mvc_references.json | processed_artifact_inventory.json | other_workbook_inventory.json | workbook_audit.json | summary_row_lineage.json | version_comparisons.csv | version_comparisons.json | cross_recording_fingerprints.json | inputs_before.json | inputs_after.json | summary.json | SPEC.md',4)]
    md=[];ht=[]
    for text,kind in sections:
        if kind in (1,2):md.append('#'*kind+' '+text);ht.append(f'<h{kind}>{html.escape(text)}</h{kind}>')
        elif kind==3:md.append(text);ht.append(text)
        elif kind==4:
            names=text.split(' | ');md.append(' · '.join(f'[{n}]({n})' for n in names));ht.append('<p>'+' · '.join(f'<a href="{n}">{n}</a>' for n in names)+'</p>')
        else:md.append(text);ht.append('<p>'+html.escape(text)+'</p>')
    (out/'REPORT.md').write_text('\n\n'.join(md)+'\n',encoding='utf-8')
    document='<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>十二人EMG來源完整性</title><style>body{font-family:"Microsoft JhengHei",sans-serif;max-width:1450px;margin:32px auto;padding:24px;line-height:1.75;color:#22374a}table{border-collapse:collapse;display:block;overflow:auto;font-size:12px}th,td{border:1px solid #ccd7df;padding:7px}th{background:#e8f1f5}h1{color:#00677c}h2{margin-top:32px}</style>'+''.join(ht)+'</html>'
    (out/'REPORT.html').write_text(document,encoding='utf-8')


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prior-audit',type=Path)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:validate_destination(root,a.output);out=new_archive(root,a.output)
    except Exception:print('EMG_AUDIT_REJECTED_BEFORE_START');return 2
    try:
        shutil.copyfile(UNIT/'verification/emg_source_completeness/SPEC.md',out/'SPEC.md')
        for name in ('emg_source_completeness.py','emg_source_completeness_run.py'):
            shutil.copyfile(UNIT/'tools'/name,out/name)
        run(root,out,a.prior_audit);seal(out);print('EMG_SOURCE_AUDIT_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_EMG_SOURCE_AUDIT');return 1


if __name__=='__main__':raise SystemExit(main())
