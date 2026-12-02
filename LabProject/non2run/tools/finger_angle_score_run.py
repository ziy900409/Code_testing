"""Append-free pairing, representative acceptance, cohort, statistics and report."""
import argparse
from collections import Counter, defaultdict
import csv
import gc
import html
import io
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import traceback

import ezc3d
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.cell import coordinate_from_string, column_index_from_string
from scipy import stats
from scipy.signal import butter, filtfilt

from finger_angle_score import ROLES, FILTER, locate_four, window_four, analyse_four, pair_records
from finger_angle_statistics import aggregate_pairs, decompose, fit_association, secondary_conditions, CONDITIONS
from reproduction_io import UNIT, ReproductionError, dump, load, new_archive, provenance, seal, sha, snapshot, source, verify_archive
from reproduction_synthetic import jsonable
from timing import SampleAxis, interval


def workbook_rows(path):
    raw=path.read_bytes()
    f=load_workbook(io.BytesIO(raw),read_only=True,data_only=False,keep_links=False)
    c=load_workbook(io.BytesIO(raw),read_only=True,data_only=True,keep_links=False)
    books=[]
    try:
        for name in f.sheetnames:
            rows=[]
            for fr,cr in zip(f[name].iter_rows(),c[name].iter_rows(),strict=True):
                for fc,cc in zip(fr,cr,strict=True):
                    if fc.value is not None or cc.value is not None:
                        rows.append(dict(cell=fc.coordinate,value=fc.value,cache=cc.value,type=fc.data_type))
            books.append(dict(sheet=name,cells=rows))
    finally:
        f.close();c.close()
    return books


def cells_to_rows(book):
    rows=defaultdict(dict)
    for cell in book['cells']:
        col,row=coordinate_from_string(cell['cell'])
        rows[row][column_index_from_string(col)]=cell
    names={col:cell['value'] for col,cell in rows[1].items()}
    return [dict(excel_row=row,fields={names[col]:cell['value'] for col,cell in cells.items() if col in names},
                 cell_evidence={names[col]:cell for col,cell in cells.items() if col in names})
            for row,cells in sorted(rows.items()) if row!=1]


def archive_reference(root,path):
    verify_archive(path)
    return dict(path=path.relative_to(root).as_posix(),seal_sha256=sha(path/'FINAL_HASHES.json'))


def score_endpoints(evidence):
    values={};reasons=[]
    for raw,alias in (('Score','Score'),('accuracy','accuracy'),('hittcount','hitcount')):
        cell=evidence.get(raw)
        value=None if cell is None else cell['value']
        if cell is None or value is None:
            reasons.append(raw+':MISSING')
        elif cell['type']=='f' or isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):
            reasons.append(raw+':FORMULA_OR_NONNUMERIC')
        values[alias]=value if cell is not None and cell['type']!='f' and type(value) in (float,int) and np.isfinite(value) else None
    return dict(values=values,status='VALID' if values['Score'] is not None else 'MISSING_OR_INVALID',reasons=reasons)


def dump_channel_metadata(path,value):
    # C3D strings may contain decoder-surrogate code points. JSON escapes retain
    # these exactly while the file remains valid UTF-8; never replace or drop.
    with Path(path).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=True,allow_nan=False,indent=2)
        stream.write('\n')


def preflight(root,out):
    previous=root/'6.Reproducibility'
    review=load(UNIT/'verification/finger_angle_score/REVIEW.json')
    prior_refs=[]
    for suffix in ('01','02','03','04','06'):
        p=previous/('finger_angle_score_preflight_20261202_'+suffix)
        verify_archive(p,review['study_seals'][suffix])
        prior_refs.append(archive_reference(root,p))
    failed=previous/'finger_angle_score_preflight_20261202_05'
    recorded=load(previous/'finger_angle_score_preflight_20261202_06/run.json')['prior_attempt']
    if {p.relative_to(failed).as_posix():sha(p) for p in failed.rglob('*') if p.is_file()} != recorded['files']:
        raise ReproductionError('PREVIOUS_INCOMPLETE_CHANGED')
    original=load(previous/'finger_angle_score_preflight_20261202_01/run.json')
    book_path=source(root,original['source_relative_path'])
    inputs={original['source_relative_path']:snapshot(book_path)}
    if inputs[original['source_relative_path']] != original['source_before']:
        raise ReproductionError('SCORE_SOURCE_HASH_CHANGED')
    current=workbook_rows(book_path)
    old=load(previous/'finger_angle_score_preflight_20261202_01/workbook_cells.json')
    if any(a['sheet']!=b['sheet'] or a['cells']!=b['cells'] for a,b in zip(current,old,strict=True)):
        raise ReproductionError('SCORE_RAW_FORMULA_CACHE_CHANGED')
    score_rows=cells_to_rows(next(b for b in current if b['sheet']=='SamllFlick'))
    if score_rows != load(previous/'finger_angle_score_preflight_20261202_03/score_rows.json'):
        raise ReproductionError('SCORE_ROW_EVIDENCE_CHANGED')
    mapping=previous/'finger_angle_score_preflight_20261202_04'
    ledgers=[]
    for item in load(mapping/'index.json'):
        child=mapping/item['child'];verify_archive(child,item['seal_sha256'])
        path=source(root,item['path']);inputs[item['path']]=snapshot(path)
        run=load(child/'run.json')
        if inputs[item['path']] != run['source_before']:
            raise ReproductionError('MOTION_MAPPING_SOURCE_CHANGED')
        books=workbook_rows(path)
        before=load(child/'workbook_cells.json')
        if any(a['cells']!=b['cells'] or a['sheet']!=b['sheet'] for a,b in zip(books,before,strict=True)):
            raise ReproductionError('MOTION_MAPPING_CELLS_CHANGED')
        for b in books:
            rows=cells_to_rows(b)
            for row in rows:
                if 'Motion_File_C3D' in row['fields']:
                    ledgers.append(dict(row,workbook=item['path'],sheet=b['sheet'],workbook_sha256=sha(path)))
    baseline=previous/'dispersion_preflight_20261201_02'
    prior_refs.append(archive_reference(root,baseline))
    manifest=load(baseline/'manifest.json')
    candidate=load(previous/'finger_angle_score_preflight_20261202_06/candidate_pairs.json')
    candidate_by_row={r['excel_row']:r for r in candidate}
    motions=[c for c in manifest['cases'] if c['selected'] and c['task']=='SmallFlick']
    jobs={c['job_id']:c for c in motions}
    normal=[];pair_failures=[]
    for row in score_rows:
        try:
            cand=candidate_by_row[row['excel_row']]
            fields=row['fields']
            number=int(str(fields['subject'])[1:])
            system='Vicon' if 1<=number<=8 else 'Cortex' if 9<=number<=12 else None
            if system != cand['researcher_selected_system'] or len(cand['identity_candidates'])!=1 or len(cand['capture_candidates'])!=1:
                raise ReproductionError('NONUNIQUE_CANDIDATE_IDENTITY_OR_CAPTURE')
            job=jobs[cand['capture_candidates'][0]]
            if cand['staging_candidates'] and cand['staging_candidates']!=cand['capture_candidates']:
                raise ReproductionError('STAGING_CAPTURE_CANDIDATE_CONFLICT')
            evidence=row['cell_evidence']
            endpoints=score_endpoints(evidence)
            normal.append(dict(subject=cand['identity_candidates'][0],system=system,task='SmallFlick',raw_task=fields['task'],
                condition=fields['mouse'],score_trial=fields['trial'],score_subject=fields['subject'],excel_row=row['excel_row'],
                sheet='SamllFlick',workbook=original['source_relative_path'],workbook_sha256=inputs[original['source_relative_path']]['sha256'],
                **endpoints['values'],score_status=endpoints['status'],score_failure_reasons=endpoints['reasons'],
                hitcount_raw_column='hittcount',cell_evidence=evidence))
        except Exception as exc:
            pair_failures.append(dict(score=row,reason=getattr(exc,'code','PAIR_PREFLIGHT_EXCEPTION'),detail=traceback.format_exc()))
    pairs=[]
    try:
        pairs=pair_records(normal,motions)
    except Exception as exc:
        pair_failures.append(dict(reason=getattr(exc,'code','PAIR_SET_EXCEPTION'),detail=traceback.format_exc()))
        # Retain independent work without permitting ambiguous keys to succeed.
        counts=Counter((s['subject'],s['condition'],str(s['score_trial'])) for s in normal)
        for s in normal:
            relevant=[m for m in motions if m['subject']==s['subject'] and m['condition']==s['condition'] and str(m['capture_trial'])==str(s['score_trial'])]
            if counts[(s['subject'],s['condition'],str(s['score_trial']))]==1 and len(relevant)==1:
                try:pairs.extend(pair_records([s],relevant))
                except Exception as exc:
                    pair_failures.append(dict(score=s,reason=getattr(exc,'code','PARTIAL_PAIR_REJECTED'),detail=traceback.format_exc()))
    accepted=[];marker_qc=[]
    for pair_number,pair in enumerate(pairs,1):
        job,s=pair['motion'],pair['score']
        record=dict(pair,status='PREFLIGHT_FAILED')
        try:
            path=source(root,job['path']);inputs[job['path']]=snapshot(path)
            if inputs[job['path']]['sha256']!=job['sha256']:
                raise ReproductionError('MOTION_HASH_CHANGED')
            c=ezc3d.c3d(str(path))
            labels=list(c['parameters']['POINT']['LABELS']['value'])
            ids=locate_four(labels,job['system'])
            fs=float(c['header']['points']['frame_rate'])
            units=list(c['parameters']['POINT']['UNITS']['value'])
            count=c['data']['points'].shape[2]
            if fs!=job['fs'] or fs!=float(c['parameters']['POINT']['RATE']['value'][0]) or units!=[job['unit']] or count!=job['count']:
                raise ReproductionError('MOTION_HEADER_CLOCK_OR_UNIT_CHANGED')
            lo,hi=interval(SampleAxis(fs,count),(job['start_1based']-1)/fs,(job['start_1based']-1)/fs+20)
            if [lo,hi]!=job['raw_indices']:
                raise ReproductionError('OFFICIAL_WINDOW_CHANGED')
            matches=[r for r in ledgers if PureWindowsPath(str(r['fields'].get('Motion_File_C3D',''))).stem==PureWindowsPath(job['path']).stem]
            if matches:
                if len(matches)!=1:
                    raise ReproductionError('DUPLICATE_MOTION_LEDGER_REFERENCE')
                fields=matches[0]['fields']
                if (fields['Task']!='SmallFlick' or fields['Mouse']!=job['condition'] or
                    int(fields['Trial'])!=int(job['staging_trial']) or int(fields['start'])!=job['start_1based']):
                    raise ReproductionError('MOTION_LEDGER_KEY_OR_START_MISMATCH')
            if job['system']=='Cortex' and not matches:
                raise ReproductionError('CORTEX_MOTION_LEDGER_ABSENT')
            points=c['data']['points'][:3,ids,:].transpose(2,1,0)
            residuals=c['data']['meta_points']['residuals'][0,ids,:].T
            bad=~np.isfinite(points[lo:hi]).all(axis=2)|~np.isfinite(residuals[lo:hi])|(residuals[lo:hi]<0)
            marker_qc.append(dict(trial=job['job_id'],source=job['path'],source_sha256=job['sha256'],
                raw_indices=[lo,hi],roles=[dict(role=role,label=labels[i],marker_index=i,
                invalid_raw_indices=(np.flatnonzero(bad[:,k])+lo).tolist()) for k,(role,i) in enumerate(zip(ROLES,ids))]))
            window_four(points,residuals,fs,job['start_1based'],ROLES,[job['sha256']]*4,job['sha256'],
                        np.repeat(np.arange(count)[:,None],4,axis=1))
            record.update(status='READY',finger_indices=ids,finger_labels=[labels[i] for i in ids],
                source_snapshot=inputs[job['path']],motion_ledger=matches,
                Motion_File=matches[0]['fields']['Motion_File'] if matches else None,
                original_recording_filename=PureWindowsPath(job['path']).name,
                window_basis='Vicon first data sample; Cortex 1.Motion staging start-1; fixed 20 seconds by researcher.',
                score_window_evidence='Same task identity key; score workbook has no timestamps/duration. No independent task-log proof.',
                pair_basis='Unique researcher instrument policy + exact subject alias + task alias + condition + capture trial; staging corroboration where present.')
            del c
        except Exception as exc:
            record.update(reason=getattr(exc,'code','MARKER_SOURCE_PREFLIGHT_EXCEPTION'),detail=traceback.format_exc())
        accepted.append(record);gc.collect()
        if pair_number%24==0:print('FOUR_MARKER_PREFLIGHT_CHECKPOINT',flush=True)
    matched={p['motion']['job_id'] for p in accepted}
    dump(out/'pairs.json',jsonable(accepted));dump(out/'pair_failures.json',jsonable(pair_failures))
    dump(out/'unmatched_motion.json',[c for c in motions if c['job_id'] not in matched])
    dump(out/'four_marker_qc.json',marker_qc)
    dump(out/'score_rows.json',jsonable(score_rows))
    after={name:snapshot(source(root,name)) for name in inputs}
    if inputs!=after:
        raise ReproductionError('PREFLIGHT_SOURCE_CHANGED')
    summary=dict(status='READY_WITH_EXPLICIT_INVALID_TRIALS' if not pair_failures and len(accepted)==len(motions) else 'PAIRING_INCOMPLETE',
        score_rows=len(score_rows),selected_motion=len(motions),paired=len(accepted),ready=sum(p['status']=='READY' for p in accepted),
        pair_failures=len(pair_failures),four_marker_failures=sum(p['status']!='READY' for p in accepted),
        source_snapshots=inputs,source_snapshots_after=after,prior_archives=prior_refs,
        prior_incomplete=dict(path=failed.relative_to(root).as_posix(),files=recorded['files']),
        source_manifest_sha256=sha(baseline/'manifest.json'),provenance=provenance(),scientific_angles_computed=False)
    dump(out/'run.json',summary)


def trial(root,pair,out):
    job=pair['motion'];path=source(root,job['path'])
    if sha(path)!=job['sha256']:
        raise ReproductionError('MOTION_INPUT_CHANGED')
    c=ezc3d.c3d(str(path))
    labels=list(c['parameters']['POINT']['LABELS']['value'])
    ids=locate_four(labels,job['system'])
    if ids!=pair['finger_indices'] or [labels[i] for i in ids]!=pair['finger_labels']:
        raise ReproductionError('FINGER_SOURCE_ROLE_CHANGED')
    points=c['data']['points'][:3,ids,:].transpose(2,1,0).copy()
    residuals=c['data']['meta_points']['residuals'][0,ids,:].T.copy()
    count=len(points);del c
    w=window_four(points,residuals,job['fs'],job['start_1based'],ROLES,[job['sha256']]*4,job['sha256'],np.repeat(np.arange(count)[:,None],4,axis=1))
    r=analyse_four(w,FILTER)
    folder=out/job['job_id'];folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'signal.npz',raw=w['raw'],residuals=w['residuals'],filtered=r['filtered'],
                        u=r['u'],v=r['v'],angles=r['angles'],sos=r['sos'],times=w['times'])
    s=pair['score']
    metric=dict(subject=job['subject'],system=job['system'],condition=job['condition'],task='SmallFlick',trial=job['job_id'],
        score_trial=s['score_trial'],capture_trial=job['capture_trial'],staging_trial=job['staging_trial'],
        Motion_File=pair['Motion_File'],original_recording_filename=pair['original_recording_filename'],
        mean_angle=r['mean_angle'],sd_angle=r['sd_angle'],Score=s['Score'],accuracy=s['accuracy'],hitcount=s['hitcount'],
        n_samples=len(r['angles']),raw_indices=w['raw_indices'],angle_unit='degree',
        source=dict(path=job['path'],sha256=job['sha256'],labels=pair['finger_labels'],marker_indices=ids,fs=job['fs'],unit=job['unit']),
        score_source=s,score_status=s['score_status'],window_basis=pair['window_basis'],score_window_evidence=pair['score_window_evidence'])
    dump(folder/'metric.json',metric)
    return metric


def independent_trial(root,pair,folder):
    """Independent C3D reload, explicit scalar angle, BA filter (no angle adapter)."""
    job=pair['motion'];p=source(root,job['path'])
    if sha(p)!=job['sha256']:
        raise ReproductionError('ORACLE_SOURCE_CHANGED')
    c=ezc3d.c3d(str(p));fs=float(c['parameters']['POINT']['RATE']['value'][0])
    labels=list(c['parameters']['POINT']['LABELS']['value'])
    allowed=[{r,n} if job['system']=='Vicon' else {r} for r,n in zip(ROLES,('RID1','RID2','RMD1','RMD2'))]
    ids=[]
    for names in allowed:
        hits=[i for i,l in enumerate(labels) if l.split(':')[-1] in names]
        if len(hits)!=1:raise ReproductionError('ORACLE_MARKER_AMBIGUOUS')
        ids.append(hits[0])
    lo=int(job['start_1based'])-1;hi=lo+int(20*fs)
    if hi>c['data']['points'].shape[2] or [lo,hi]!=job['raw_indices']:
        raise ReproductionError('ORACLE_WINDOW_MISMATCH')
    raw=np.stack([c['data']['points'][:3,i,lo:hi].T for i in ids],axis=1)
    residual=np.stack([c['data']['meta_points']['residuals'][0,i,lo:hi] for i in ids],axis=1)
    if not np.isfinite(raw).all() or not np.isfinite(residual).all() or (residual<0).any():
        raise ReproductionError('ORACLE_FINGER_INVALID')
    b,a=butter(2,10/.802,fs=fs,btype='lowpass')
    filtered=filtfilt(b,a,raw,axis=0,padtype='odd',padlen=9)
    angles=[]
    import math
    for frame in filtered:
        u=frame[1]-frame[0];v=frame[3]-frame[2]
        cross=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
        angles.append(math.degrees(math.atan2(math.sqrt(sum(z*z for z in cross)),sum(x*y for x,y in zip(u,v)))))
    angles=np.asarray(angles)
    with np.load(folder/'signal.npz') as archived:
        np.testing.assert_array_equal(raw,archived['raw'])
        np.testing.assert_array_equal(residual,archived['residuals'])
        np.testing.assert_allclose(filtered,archived['filtered'],atol=1e-8,rtol=1e-9)
        np.testing.assert_allclose(angles,archived['angles'],atol=1e-6,rtol=1e-9)
        error=float(np.max(abs(angles-archived['angles'])))
    metric=load(folder/'metric.json')
    np.testing.assert_allclose([angles.mean(),angles.std(ddof=0)],[metric['mean_angle'],metric['sd_angle']],atol=1e-6)
    return dict(trial=job['job_id'],passed=True,max_angle_absolute_error=error,oracle='BA filtfilt + scalar cross/dot atan2',
                source_sha256=sha(p),raw_indices=[lo,hi],marker_indices=ids)


def emg_quality(root,pairs,out):
    """Storage QC only; no physiological mapping or normalization inferred."""
    records=[];snapshots={}
    for pair in pairs:
        job=pair['motion'];record=dict(trial=job['job_id'],system=job['system'],formal_usable=False,
            unresolved=['electrode-to-muscle placement provenance','accepted channel naming','formal RMS preprocessing/window',
                        'MVC trial processing and usable denominator','hardware delay/drift assessment'],
            synchronization='start-1; analog relative index/fs; t_EMG=t_C3D-T; no first_frame subtraction',
            mean_RMS=None,percent_MVC=None)
        try:
            if job['system']=='Vicon':
                path=source(root,job['path']);c=ezc3d.c3d(str(path))
                labels=list(c['parameters']['ANALOG']['LABELS']['value'])
                units=list(c['parameters']['ANALOG']['UNITS']['value'])
                fs=float(c['parameters']['ANALOG']['RATE']['value'][0])
                analog=np.asarray(c['data']['analogs'])
                if analog.shape[0]!=1 or analog.shape[1]!=len(labels):
                    raise ReproductionError('UNSUPPORTED_ANALOG_STORAGE')
                lo=int(round((job['start_1based']-1)/job['fs']*fs));hi=lo+int(round(20*fs))
                if hi>analog.shape[2]:raise ReproductionError('ANALOG_WINDOW_INCOMPLETE')
                record['channels']=[dict(name=name,unit=units[i] if i<len(units) else None,fs=fs,raw_indices=[lo,hi],
                    finite_samples=int(np.isfinite(analog[0,i,lo:hi]).sum()),nonfinite_samples=int((~np.isfinite(analog[0,i,lo:hi])).sum()),
                    zero_samples=int((analog[0,i,lo:hi]==0).sum()),constant=bool(np.ptp(analog[0,i,lo:hi])==0)) for i,name in enumerate(labels)]
                record['storage_status']='READABLE_ANALOG_WINDOW';del c
            else:
                emg=[s for s in job['original']['sources'] if s['role']=='emg']
                if len(emg)!=1:raise ReproductionError('EMG_SOURCE_NOT_UNIQUE')
                item=emg[0];path=source(root,item['path']);snapshots[item['path']]=snapshot(path)
                if snapshots[item['path']]['sha256']!=item['sha256']:raise ReproductionError('EMG_SOURCE_HASH_CHANGED')
                raw=pd.read_csv(path)
                channels=[]
                columns=[i for i,name in enumerate(raw.columns) if 'EMG' in str(name)]
                if not columns or any(i==0 for i in columns):raise ReproductionError('EMG_TIMESTAMP_COLUMN_UNRESOLVED')
                for i in columns:
                    t=pd.to_numeric(raw.iloc[:,i-1],errors='raise').to_numpy(dtype=float)
                    y=pd.to_numeric(raw.iloc[:,i],errors='raise').to_numpy(dtype=float)
                    valid=np.isfinite(t)
                    indices=np.flatnonzero(valid)
                    channels.append(dict(name=str(raw.columns[i]),timestamp_column=str(raw.columns[i-1]),raw_rows=len(raw),
                        missing_timestamp_indices=np.flatnonzero(~valid).tolist(),nonfinite_signal_indices=np.flatnonzero(~np.isfinite(y)).tolist(),
                        duplicate_or_reversed_adjacent_indices=(np.flatnonzero(valid[1:]&valid[:-1]&(np.diff(t)<=0))+1).tolist(),
                        zero_samples=int((y==0).sum()),first_finite_row=int(indices[0]) if len(indices) else None,
                        last_finite_row=int(indices[-1]) if len(indices) else None))
                record.update(storage_status='READABLE_CSV_PAIRS_NOT_A_VALIDATED_CLOCK',source=item,channels=channels)
                record['unresolved'].append('per-channel observed clock full extent and trigger mapping for this trial')
            record['gate_status']='BLOCKED_FORMAL_EMG_METHOD_AND_REFERENCE'
        except Exception as exc:
            record.update(storage_status='QC_FAILED',reason=getattr(exc,'code','EMG_QC_EXCEPTION'),detail=traceback.format_exc())
        records.append(record)
    dump_channel_metadata(out/'emg_quality.json',jsonable(records))
    dump(out/'emg_interface.json',dict(required=['trial source SHA256','exact channel name and electrode provenance',
         'source clock with finite observed timestamps','trigger source/index/fs and physical window',
         'accepted preprocessing recipe with hash','RMS moving width/overlap and equal-time aggregation',
         'MVC source/workbook hash/sheet/cell and finite positive formal_usable denominator'],
         join_keys=['subject','condition','capture_trial','motion_sha256','raw_indices'],
         methods_available='Existing mvc_preprocess.moving_stats + window_summary; no new numerical EMG algorithm.',
         formal_percent_MVC_computed=False,formal_mean_RMS_computed=False))
    return records,snapshots


def save_tables(out,metrics,table):
    dump(out/'trial_metrics.json',metrics)
    pd.json_normalize(metrics).to_csv(out/'trial_metrics.csv',index=False,encoding='utf-8-sig')
    dump(out/'subject_condition.json',table)
    pd.DataFrame(table).to_csv(out/'subject_condition.csv',index=False,encoding='utf-8-sig')


def figures(out,table,models):
    frame=decompose(table)
    fig=Figure(figsize=(8,5),layout='constrained');ax=fig.subplots()
    for s,g in frame.groupby('subject'):
        vals=g.set_index('condition').loc[list(CONDITIONS)]
        ax.plot(range(4),vals.mean_angle,marker='o',alpha=.6,label=s)
    ax.set_xticks(range(4),CONDITIONS);ax.set_ylabel('I–M segment angle (degree)');ax.set_title('Paired subject × condition means')
    ax.legend(fontsize=6,ncol=3);fig.savefig(out/'paired_conditions.png',dpi=180);fig.savefig(out/'paired_conditions.pdf');fig.clear()
    people=sorted(frame.subject.unique())
    fig=Figure(figsize=(13,3.2*((len(people)+3)//4)),layout='constrained');axes=fig.subplots((len(people)+3)//4,4,squeeze=False).flat
    colors=dict(zip(CONDITIONS,('#0072B2','#D55E00','#009E73','#CC79A7')))
    for ax,s in zip(axes,people):
        g=frame[frame.subject==s]
        for _,r in g.iterrows():ax.scatter(r.mean_angle,r.Score,color=colors[r.condition]);ax.annotate(r.condition,(r.mean_angle,r.Score),fontsize=8)
        ax.set_title(s,fontsize=9);ax.set_xlabel('I–M angle (degree)');ax.set_ylabel('Score')
    fig.savefig(out/'individual_angle_score.png',dpi=180);fig.savefig(out/'individual_angle_score.pdf');fig.clear()
    centered=frame.Score-frame.groupby('subject').Score.transform('mean')
    fig=Figure(figsize=(8,5),layout='constrained');ax=fig.subplots()
    for s,g in frame.groupby('subject'):ax.scatter(g.theta_W,centered[g.index],label=s,alpha=.8)
    primary=models['primary']
    if primary['status'] in ('SUCCESS','BOUNDARY'):
        x=np.array([frame.theta_W.min(),frame.theta_W.max()]);ax.plot(x,x*primary['coefficients']['theta_W']['estimate'],color='black',label='Mixed-model within slope')
    ax.axhline(0,color='gray',lw=.6);ax.axvline(0,color='gray',lw=.6)
    ax.set_xlabel('Angle − subject mean (degree)');ax.set_ylabel('Score − subject mean');ax.set_title('Within-subject association; four cells per subject')
    ax.legend(fontsize=6,ncol=3);fig.savefig(out/'within_subject.png',dpi=180);fig.savefig(out/'within_subject.pdf');fig.clear()
    for name,r in models.items():
        if r['status'] not in ('SUCCESS','BOUNDARY'):continue
        fig=Figure(figsize=(10,4),layout='constrained');axes=fig.subplots(1,2)
        axes[0].scatter(r['fitted'],r['residuals']);axes[0].axhline(0,color='gray');axes[0].set(xlabel='Conditional fitted',ylabel='Conditional residual',title=name)
        stats.probplot(r['residuals'],plot=axes[1]);fig.savefig(out/(name+'_diagnostics.png'),dpi=160);fig.clear()


def report(out,run,metrics,table,models,conditions,emg,failures):
    lines=['# I–M 四點夾角與 SmallFlick 表現',
        '本輪為可追溯再分析；先前產品測試與本資料的獨立性未證明，不稱獨立研究驗證。',
        '四點採食指–中指命名；保留先前口述「中指–無名指」差異。3D節段夾角不能直接稱純外展角；手指R.M.Finger2不是滑鼠M2。',
        '正式任務20秒，start−1，不重扣first_frame；截窗後四點座標二階Butterworth 10/.802 Hz、SOS雙向odd pad9，再計兩向量3D夾角、時間mean及SD(ddof=0)。',
        '主模型：Score ~ angle_W + angle_B + (1|subject)，REML/BFGS；雙側normal Wald95%CI。人內主斜率為每增加1度的分數差；人間斜率為另一estimand。',
        '## 完整性與來源',f'狀態：{run["status"]}；成功試次：{len(metrics)}；subject×condition：{len(table)}；失敗：{len(failures)}。',
        '配對依儀器政策、精確別名、task alias、產品與capture trial；score trial/capture/staging/Motion_File/原檔名分欄，沒有按列位置配對。原SamllFlick與hittcount標籤保留。',
        '來源預檢已見缺Score及手指無效，尚未計算角度/模型前明列有效配對規則：每人每條件至少1個有效試次；兩方完全同集合等權平均。缺條件的人不進主推論，所有拒絕與原選定全集保留。缺失可能非隨機，可能影響推論。',
        '分數表無時間戳／duration；同次任務依key與1.Motion/staging檔案鏈，20秒依研究者任務定義。沒有獨立task log證明Score計分起訖；這是檔案依據充分性與研究解讀的限制。',
        '完整source/cell/公式/cache、原標記/index/hash在pairs、four_marker_qc、trial_metrics及run。無dropna、補零、插值、裁短或補手指。',
        '## 主要、敏感度與次要模型']
    summaries=[]
    for name,r in models.items():
        c=r.get('coefficients',{}).get('theta_W',{})
        summaries.append(dict(model=name,status=r['status'],beta_within=c.get('estimate'),SE=c.get('se'),
            CI95=c.get('ci95'),p=c.get('p'),p_bonf3=r.get('p_bonf3'),CI_family3=r.get('ci_family3'),reason=r.get('reason')))
    lines.append(pd.DataFrame(summaries).to_html(index=False))
    for name,r in models.items():
        lines += [f'### {name}',f'模型狀態：{r["status"]}；未成功時不以另一模型替代。',
            '<pre>'+html.escape(json.dumps({k:v for k,v in r.items() if k not in ('design','response','fitted','residuals','detail')},ensure_ascii=False,indent=2))+'</pre>']
    lines += ['條件調整敏感度是同產品條件下額外角度關聯；未調整主模型包含條件相關變化，兩者不可互換。',
        'accuracy／hitcount為表現拆解；Score演算法未從本工作簿確認，可能是Score構成成分，不能視為獨立佐證。',
        '次要關聯固定三項、Bonferroni×3及同時CI；條件六對比較另為Bonferroni×6；SD只描述。沒有依p值選檢定、角度摘要、切點或刪高值。',
        '## 角度條件差異','<pre>'+html.escape(json.dumps(conditions,ensure_ascii=False,indent=2))+'</pre>',
        '## 每人每條件（同一配對試次等權平均）',pd.DataFrame(table).to_html(index=False),
        '## 圖表','![條件配對](paired_conditions.png)','![分人的角度與Score](individual_angle_score.png)','![人內關聯](within_subject.png)',
        '## Heading／EMG',
        'Heading僅以同試次、同motion hash與20秒窗連接既封存primary面積；保留滑鼠M2重建標記，不重建手指；詳heading_join.json。',
        'EMG儲存QC逐試次保存通道名、時間欄缺失/反序、訊號有限性/零值或analog窗完整性。實際貼點、可用MVC分母、正式RMS處理及Cortex逐試次同步仍未具備；正式mean RMS與%MVC未產生，缺件見emg_quality與emg_interface。',
        '## 判定與限制',
        '實作層：合成known-answer、獨立scalar/BA濾波、block GLS/profile REML、mutation與回歸另封存；代表試次通過後才全批，代表與批次逐位核對。',
        '檔案層：來源與舊封存前後hash，完整標記/分數/cell/原索引；不以候選數量作唯一依據。',
        '方法層：按研究者明示研究量與既有動作設定執行；KB judge未提升。角度貼點到生理意義、重建歷史環境與小樣本模型適切性仍有限。',
        '12個群組的normal Wald為漸近推論，可能低估不確定性；無小樣本df校正。Gaussian/同方差/隨機截距、無隨機斜率假設與殘差診斷一起解讀；失敗/邊界狀態不得視為穩健支持。',
        '產品、握持、學習與順序等可能共同影響角度及表現；未取得可驗證的順序欄，不加猜測順序covariate。手指貼點／軟組織及系統可比性仍有限。',
        '角度、heading、EMG及Score關聯不能直接宣稱因果、外展改善或中介機制。',
        '官方方法參照：[MixedLM.fit](https://www.statsmodels.org/stable/generated/statsmodels.regression.mixed_linear_model.MixedLM.fit.html)、[normal/t CI行為](https://www.statsmodels.org/stable/generated/statsmodels.regression.mixed_linear_model.MixedLMResults.conf_int.html)、[sosfiltfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)。']
    text='\n\n'.join(lines)+'\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8',newline='\n')
    # Markdown source retained; HTML adds directly readable tables and figures without another dependency.
    body=''.join('<p>'+l+'</p>' if not l.startswith(('<','!','#')) else
        ('<h2>'+html.escape(l.lstrip('# '))+'</h2>' if l.startswith('#') else
         '<img style="max-width:100%" src="'+l.split('](')[1][:-1]+'">' if l.startswith('!') else l) for l in lines)
    (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font-family:Arial;max-width:1300px;margin:30px auto;line-height:1.6}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #bbb;padding:5px}pre{white-space:pre-wrap}</style>'+body,encoding='utf-8')


def execute(root,preflight_path,out):
    prior=archive_reference(root,preflight_path)
    state=load(preflight_path/'run.json');pairs=load(preflight_path/'pairs.json')
    for name,expected in state['source_snapshots'].items():
        if snapshot(source(root,name))!=expected:raise ReproductionError('PREFLIGHT_SOURCE_DRIFT')
    evidence=load(UNIT/'verification/finger_angle_score_execution/ACCEPTANCE_COMBINED.json')
    if not evidence['all_discriminated']:raise ReproductionError('NEW_ACCEPTANCE_GATE_NOT_PASSED')
    for name,digest in evidence['sources'].items():
        if sha(UNIT/name)!=digest:raise ReproductionError('ACCEPTANCE_SOURCE_DRIFT')
    ready=[p for p in pairs if p['status']=='READY']
    selected=[]
    # Fixed provenance rule: lexical first paired source, then require ready (never quality-select another).
    for system in ('Vicon','Cortex'):
        available=sorted((p for p in pairs if p['motion']['system']==system),key=lambda p:p['motion']['path'])
        if not available or available[0]['status']!='READY':raise ReproductionError('REPRESENTATIVE_SOURCE_NOT_READY')
        selected.append(available[0])
    dump(out/'selection.json',dict(rule='Lexical first paired motion source per instrument; no outcome/quality replacement.',
         trials=[p['motion']['job_id'] for p in selected]))
    single=out/'single';single.mkdir();single_metrics=[];single_checks=[]
    for pair in selected:
        single_metrics.append(trial(root,pair,single));single_checks.append(independent_trial(root,pair,single/pair['motion']['job_id']))
    dump(out/'single_independent.json',single_checks)
    print('REPRESENTATIVE_TRIALS_ACCEPTED',flush=True)
    batch=out/'batch';batch.mkdir();metrics=[];failures=[p for p in pairs if p['status']!='READY'];checks=[];replay=[]
    heading_path=root/'6.Reproducibility/heading_analysis_20261201_01'
    heading_ref=archive_reference(root,heading_path)
    headings={r['trial']:r for r in load(heading_path/'trials.json') if r['task']=='SmallFlick'}
    heading_join=[]
    for number,pair in enumerate(ready,1):
        job=pair['motion']
        try:
            metric=trial(root,pair,batch)
            checks.append(independent_trial(root,pair,batch/job['job_id']))
            h=headings.get(job['job_id'])
            if h is None or h['lineage']['sha256']!=job['sha256'] or h['raw_indices']!=job['raw_indices']:
                metric['heading_area']=None
                heading_join.append(dict(trial=job['job_id'],status='UNMATCHED_OR_WRONG_SOURCE_WINDOW'))
            else:
                metric['heading_area']=h['heading_area']
                heading_join.append(dict(trial=job['job_id'],status='EXACT_SOURCE_WINDOW',filled=h['filled'],lineage=h['lineage'],
                    prior_trial=h,prior_archive=heading_ref))
            metrics.append(metric)
            if job['job_id'] in {p['motion']['job_id'] for p in selected}:
                a=single/job['job_id'];b=batch/job['job_id']
                if (a/'metric.json').read_bytes()!=(b/'metric.json').read_bytes():raise ReproductionError('SINGLE_BATCH_METRIC_MISMATCH')
                with np.load(a/'signal.npz') as x,np.load(b/'signal.npz') as y:
                    for key in x.files:np.testing.assert_array_equal(x[key],y[key])
                replay.append(dict(trial=job['job_id'],all_arrays_and_metric_bytes_equal=True))
        except Exception as exc:
            failures.append(dict(trial=job['job_id'],reason=getattr(exc,'code','TRIAL_EXCEPTION'),detail=traceback.format_exc()))
        gc.collect()
        if number%24==0:print('ANGLE_BATCH_CHECKPOINT',flush=True)
    dump(out/'failures.json',jsonable(failures));dump(out/'independent_trials.json',checks);dump(out/'single_batch_replay.json',replay)
    dump(out/'heading_join.json',heading_join)
    expected=[p['motion']['job_id'] for p in pairs]
    table=[];models={};condition_results={}
    valid=[m for m in metrics if m['score_status']=='VALID']
    rejected_scores=[dict(trial=m['trial'],reason='SCORE_MISSING_OR_INVALID',details=m['score_source']['score_failure_reasons'])
                     for m in metrics if m['score_status']!='VALID']
    all_cells=aggregate_pairs(valid,[m['trial'] for m in valid]) if valid else []
    subject_conditions=defaultdict(set)
    for cell in all_cells:subject_conditions[cell['subject']].add(cell['condition'])
    included={s for s,c in subject_conditions.items() if c==set(CONDITIONS)}
    excluded_subjects=[dict(subject=s,reason='MISSING_VALID_PAIRED_CONDITION',observed_conditions=sorted(c)) for s,c in subject_conditions.items() if s not in included]
    complete=state['status']=='READY_WITH_EXPLICIT_INVALID_TRIALS' and len(included)>=3
    dump(out/'score_rejections.json',rejected_scores)
    dump(out/'excluded_subjects.json',excluded_subjects)
    dump(out/'all_available_subject_condition.json',all_cells)
    if complete:
        table=[cell for cell in all_cells if cell['subject'] in included]
        models['primary']=fit_association(table,'Score')
        models['condition_adjusted']=fit_association(table,'Score',True)
        for endpoint in ('accuracy','hitcount','heading_area'):
            result=fit_association(table,endpoint)
            if result['status'] in ('SUCCESS','BOUNDARY'):
                c=result['coefficients']['theta_W'];z=stats.norm.ppf(1-.05/6)
                result.update(p_bonf3=min(1.,3*c['p']),ci_family3=[c['estimate']-z*c['se'],c['estimate']+z*c['se']])
            models[endpoint]=result
        condition_results=secondary_conditions(table)
        figures(out,table,models)
    else:
        # Partial table is explicit and cannot become the complete-set primary inference.
        table=all_cells
        models['primary']=dict(status='BLOCKED',reason='INCOMPLETE_PRESPECIFIED_SET',coefficients={})
    save_tables(out,metrics,table);dump(out/'models.json',jsonable(models));dump(out/'condition_statistics.json',jsonable(condition_results))
    print('STATISTICS_SAVED',flush=True)
    emg,emg_sources=emg_quality(root,pairs,out)
    after={name:snapshot(source(root,name)) for name in state['source_snapshots']}
    if after!=state['source_snapshots'] or any(snapshot(source(root,name))!=s for name,s in emg_sources.items()):
        raise ReproductionError('INPUT_CHANGED_DURING_ANALYSIS')
    verify_archive(preflight_path,prior['seal_sha256']);verify_archive(heading_path,heading_ref['seal_sha256'])
    run=dict(status='COMPLETE_ANGLE_SCORE_ANALYSIS_PROVISIONAL_METHOD' if complete else 'PARTIAL_ANALYSIS_PRIMARY_BLOCKED',
        preflight=prior,heading=heading_ref,source_snapshots=state['source_snapshots'],source_snapshots_after=after,emg_source_snapshots=emg_sources,
        selected_trials=expected,angle_success_trials=[m['trial'] for m in metrics],included_trials=[m['trial'] for m in valid if m['subject'] in included],
        included_subjects=sorted(included),score_rejected_trials=rejected_scores,excluded_subjects=excluded_subjects,
        models={name:r['status'] for name,r in models.items()},provenance=provenance(),acceptance_sha256=sha(UNIT/'verification/finger_angle_score_execution/ACCEPTANCE_COMBINED.json'),
        filter=FILTER,seconds=20,method_judge='PROVISIONAL_NOT_PROMOTED',formal_EMG=False,
        independent_trials_passed=len(checks),single_batch_replay_passed=len(replay))
    dump(out/'run.json',run)
    report(out,run,metrics,table,models,condition_results,emg,failures)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('preflight','run'))
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preflight',type=Path);p.add_argument('--prior-attempt',type=Path)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:
        if a.action=='run' and a.preflight is None:raise ValueError('Preflight required')
        out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        if a.prior_attempt:
            prior=source(root,str(a.prior_attempt.absolute().relative_to(root)))
            dump(out/'prior_attempt.json',dict(path=prior.relative_to(root).as_posix(),files={p.relative_to(prior).as_posix():sha(p) for p in prior.rglob('*') if p.is_file()}))
        if a.action=='preflight':preflight(root,out)
        else:execute(root,source(root,str(a.preflight.absolute().relative_to(root))),out)
        seal(out);print('FINGER_ANGLE_STAGE_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_FINGER_ANGLE_STAGE');return 1


if __name__=='__main__':raise SystemExit(main())
