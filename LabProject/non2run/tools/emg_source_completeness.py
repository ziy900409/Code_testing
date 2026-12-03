"""Pure row lineage checks for EMG source completeness; no study data or IO."""
from collections import defaultdict
from pathlib import PureWindowsPath
import math

FIELDS=('data_name','subject','filename','file_name','檔名','Motion_File_C3D')
MUSCLES=('Extensor Carpi Radialis','Flexor Carpi Radialis','Triceps Brachii',
         'Extensor Carpi Ulnaris','1st Dorsal Interosseous','Abductor Digiti Quinti',
         'Extensor Indicis','Biceps Brachii')
METHODS={'MedFreq':'median_frequency_slope','iMVCslope':'amplitude_slope'}


def index_jobs(jobs):
    result=defaultdict(list)
    for j in jobs:result[PureWindowsPath(j['path']).stem.casefold()].append(j)
    return result


def audit_row(row,index,workbook):
    cells=row['cells']
    def named(name):return [(key,c) for key,c in cells.items() if c.get('header',key)==name]
    found={};evidence=[]
    for name,cell in cells.items():
        if cell.get('header',name) not in FIELDS:continue
        value=cell['value']
        if not isinstance(value,str):continue
        hits=index.get(PureWindowsPath(value).stem.casefold(),[])
        for j in hits:found[j['job_id']]=j
        if hits:evidence.append(dict(column=name,cell=cell['cell'],value=value,
                                    candidate_jobs=[j['job_id'] for j in hits]))
    result=dict(sheet=row['sheet'],excel_row=row['excel_row'],workbook=workbook,
                source_fields=evidence,original_cells=cells,
                grain='CONDITION_AVERAGE_CANDIDATE' if PureWindowsPath(workbook).stem.lower().endswith('_ed') else 'TRIAL_CANDIDATE',
                status='UNMATCHED_SOURCE',metadata_missing=[],metadata_conflicts=[])
    if len(found)>1:result['status']='AMBIGUOUS_SOURCE';return result
    if not found:return result
    job=next(iter(found.values()))
    result.update(trial=job['job_id'],subject=job['subject'],system=job['system'],task=job['task'],
        condition=job['condition'],capture_trial=job['capture_trial'],motion_sha256=job['sha256'])
    for col,expected in [('task',job['task']),('mouse',job['condition']),('trial',job['capture_trial'])]:
        existing=[(key,c) for key,c in named(col) if c['value'] not in (None,'')]
        if not existing:result['metadata_missing'].append(col)
        for key,c in existing:
            actual=c['value']
            if col=='trial':
                try:equal=not isinstance(actual,bool) and float(actual)==float(expected)
                except (TypeError,ValueError):equal=False
            else:equal=actual==expected
            if not equal:result['metadata_conflicts'].append(dict(column=col,cell=c['cell'],value=actual,expected=expected))
    methods={c['value'] for _,c in named('method') if c['value'] not in (None,'')}
    method=next(iter(methods)) if row['sheet']=='iMVC_cal' and len(methods)==1 else METHODS.get(row['sheet'])
    result['metric']=method
    if method not in ('mean','max','min','median_frequency_slope','amplitude_slope'):
        result['status']='UNKNOWN_METRIC';return result
    vector=[];invalid=[]
    for muscle in MUSCLES:
        candidates=named(muscle);c=candidates[0][1] if len(candidates)==1 else None;v=None if c is None else c['value']
        if c is None or c['type']=='f' or type(v) not in (int,float) or not math.isfinite(v):
            invalid.append(muscle);vector.append(None)
        else:vector.append(float(v))
    result.update(vector=vector,invalid_channels=invalid)
    result['status']='METADATA_CONFLICT' if result['metadata_conflicts'] else 'SOURCE_LINKED'
    result['numeric_source_candidate']=not invalid and result['grain']=='TRIAL_CANDIDATE'
    result['complete_numeric_trial_candidate']=(result['status']=='SOURCE_LINKED' and not invalid and result['grain']=='TRIAL_CANDIDATE')
    return result


def compare_versions(records,include_metadata_conflicts=False):
    grouped=defaultdict(list)
    for r in records:
        if r.get('numeric_source_candidate') if include_metadata_conflicts else r.get('complete_numeric_trial_candidate'):
            grouped[(r['trial'],r['metric'])].append(r)
    result=[]
    for (trial,metric),rows in sorted(grouped.items()):
        vectors={tuple(r['vector']) for r in rows}
        if len(rows)<2:status='ONE_SAVED_ROW'
        elif len(vectors)==1:status='EXACT_NUMERIC_AGREEMENT'
        else:status='SAVED_VALUE_DIFFERENCE'
        spread=max(max(v[k] for v in vectors)-min(v[k] for v in vectors) for k in range(len(MUSCLES)))
        result.append(dict(trial=trial,subject=rows[0]['subject'],task=rows[0]['task'],metric=metric,
            saved_rows=len(rows),workbooks=len({r['workbook'] for r in rows}),distinct_vectors=len(vectors),
            metadata_compatible_rows=sum(r['status']=='SOURCE_LINKED' for r in rows),
            status=status,max_absolute_channel_difference=spread,
            sources=[dict(workbook=r['workbook'],sheet=r['sheet'],excel_row=r['excel_row']) for r in rows]))
    return result
