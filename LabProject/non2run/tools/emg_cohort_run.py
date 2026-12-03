"""Append-only raw-cohort execution. All subject-bearing evidence stays under study root."""
import argparse
from collections import Counter
import gc
import ctypes
import os
import json
from pathlib import Path
import shutil
import sys
import traceback
import numpy as np
import pandas as pd
from emg_cohort import (FloatC3D, MUSCLES, PREFIXES, CSV_NAMES, TASK_SECONDS, PARAMETERS,
    segment_indices,task_emg_start,amplitude,mvc_reference,reference_ratio)
from cortex_timing import trigger_diagnostics,timestamp_window
from hpf_export import decode_hpf
from reproduction_io import load,source,sha,snapshot,provenance,new_archive,seal,verify_archive,UNIT


def save(path,obj):
    def convert(x):
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,np.ndarray): return x.tolist()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(obj,ensure_ascii=True,indent=2,allow_nan=False,default=convert),encoding='utf-8')


def selected_channel(c,prefix):
    found=[i for i,n in enumerate(c.labels) if n.startswith(prefix) and 'EMG' in n]
    if len(found)!=1: raise ValueError('MISSING_OR_AMBIGUOUS_NAMED_CHANNEL')
    return found[0]


class Inputs:
    def __init__(self,root): self.root=root; self.rows={}
    def add(self,name,expected=None):
        p=source(self.root,name); current=snapshot(p)
        if expected and expected!=current['sha256']: raise ValueError('SOURCE_HASH_DIFFERS')
        if name in self.rows and self.rows[name]!=current: raise ValueError('SOURCE_CHANGED_WITHIN_RUN')
        self.rows[name]=current; return p


def read_csv_channels(path,inputs):
    frame=pd.read_csv(path)
    hpf=path.with_suffix('.hpf'); native={}; arrays={}
    if hpf.is_file():
        inputs.add(hpf.relative_to(inputs.root).as_posix())
        info,arrays=decode_hpf(hpf.read_bytes()); native={r['Name']:r for r in info['channels']}
    result={}
    for name in CSV_NAMES:
        if name not in frame or list(frame.columns).count(name)!=1: continue
        idx=list(frame.columns).index(name)
        if idx<1 or not str(frame.columns[idx-1]).startswith('X[s]'): continue
        t=frame.iloc[:,idx-1].to_numpy(float); x=frame[name].to_numpy(float)
        meta=native.get(name,{}); arr=arrays.get(name)
        equal=bool(arr is not None and len(arr)<=len(x) and np.isfinite(x[:len(arr)]).all()
                   and np.allclose(arr,x[:len(arr)],rtol=6e-7,atol=1e-12))
        unit=meta.get('Unit') if equal else 'unknown'
        result[name]=dict(t=t,x=x,unit=unit or 'unknown',native=meta,
            native_values_csv_precision_equal=equal,timestamp_column=str(frame.columns[idx-1]))
    return result


def csv_extent(t,x):
    ids=np.flatnonzero(np.isfinite(t))
    if len(ids)<3 or ids[0]!=0: raise ValueError('MVC_NO_ZERO_OR_TIME_SUPPORT')
    end=int(ids[-1])+1
    if np.any(~np.isfinite(t[:end])): raise ValueError('MVC_INTERNAL_MISSING_TIMESTAMPS')
    fs=(end-1)/(t[end-1]-t[0])
    local=timestamp_window(t,x,float(t[0]),float(t[end-1]+1/fs))
    return local


def run(root,out,audit,angles):
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]]
    mem=Memory(); mem.length=ctypes.sizeof(mem)
    ok=ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    save(out/'resources.json',dict(logical_cpus=os.cpu_count(),memory_total_bytes=mem.total if ok else None,
        memory_available_bytes=mem.available if ok else None,disk_free_bytes=shutil.disk_usage(root).free,
        strategy='Sequential recordings; memory-mapped C3D; native-rate independent channels; no GPU or installs'))
    inp=Inputs(root); refs=[]
    for p in (audit,angles):
        verify_archive(p); refs.append(dict(path=p.relative_to(root).as_posix(),seal=sha(p/'FINAL_HASHES.json')))
    raw=load(inp.add((audit/'raw_trial_sources.json').relative_to(root).as_posix()))
    mvcs=load(inp.add((audit/'raw_mvc_files.json').relative_to(root).as_posix()))
    angle_rows=load(inp.add((angles/'trial_angles.json').relative_to(root).as_posix()))
    angle_by={x['trial']:x for x in angle_rows}
    for name in ('subjects.csv','subject_tasks.csv','version_comparisons.json','run.json','summary_row_lineage.json'):
        inp.add((audit/name).relative_to(root).as_posix())
    inp.add('1.Motion/2.Cortex/ZowieAsymmetry3run_StagingFile_0327.xlsx')
    save(out/'parameters.json',PARAMETERS); save(out/'code_version.json',provenance())
    for p in [UNIT/'tools/emg_cohort.py',Path(__file__),UNIT/'verification/emg_cohort/SPEC.md']:
        shutil.copyfile(p,out/p.name)
    save(out/'archive_inputs.json',refs)
    candidates=[]; denominator={}; reference_books=[]
    for j in raw:
        r=j['mvc_reference']; name=r['path']
        if any(x['path']==name for x in reference_books): continue
        inp.add(name,r['sha256']); w=pd.ExcelFile(source(root,name))
        # Preserve source cells, including formulas, without treating caches as denominators.
        from openpyxl import load_workbook
        book=load_workbook(source(root,name),read_only=True,data_only=False)
        cells=[dict(sheet=s.title,cell=c.coordinate,value=c.value,type=c.data_type)
            for s in book for row in s for c in row if c.value is not None]
        book.close(); w.close(); reference_books.append(dict(path=name,sha256=r['sha256'],cells=cells,
            formal_usable=False,reason='HISTORICAL_METHOD_AND_CONTRACTION_INTERVAL_NOT_CONFIRMED'))
    save(out/'historical_mvc_cells.json',reference_books)
    for n,r in enumerate([x for x in mvcs if Path(x['path']).suffix.lower() in ('.csv','.c3d')],1):
        path=inp.add(r['path'],r['sha256']); c=None
        try:
            if r['system']=='Vicon': c=FloatC3D(path); streams=None
            else: streams=read_csv_channels(path,inp)
            for muscle,prefix,name in zip(MUSCLES,PREFIXES,CSV_NAMES):
                row=dict(subject=r['subject'],system=r['system'],muscle=muscle,path=r['path'],source_sha256=r['sha256'])
                try:
                    if c:
                        idx=selected_channel(c,prefix); t=None; x=c.channel(idx); fs=c.fa; label=c.labels[idx]; unit=c.units[idx]
                        row.update(raw_channel=label,rate_hz=fs,unit=unit,raw_indices=[0,len(x)])
                    else:
                        v=streams[name]; local=csv_extent(v['t'],v['x']); lo,hi=local['emg_slice']
                        x=v['x'][lo:hi]; fs=local['rate_hz']; label=name; unit=v['unit']
                        row.update(raw_channel=label,rate_hz=fs,unit=unit,raw_indices=[lo,hi],clock=local,
                            native=v['native'],native_values_csv_precision_equal=v['native_values_csv_precision_equal'],
                            trailing_missing_time_rows=int(np.sum(~np.isfinite(v['t'][hi:]))))
                    metrics,y=amplitude(x,fs,r['system']); ref=mvc_reference(y,fs)
                    row.update(status='CANDIDATE_ONLY',metrics=metrics,reference=ref)
                    key=(r['subject'],muscle,unit)
                    if key not in denominator or denominator[key]['reference']['value']<ref['value']: denominator[key]=row
                except Exception as e: row.update(status='REJECTED',reason=str(e))
                candidates.append(row)
        except Exception:
            candidates.append(dict(subject=r['subject'],path=r['path'],status='SOURCE_ERROR',detail=traceback.format_exc()))
        finally:
            if c: c.close()
        if n%8==0: print('MVC_CHECKPOINT',n,flush=True)
    save(out/'mvc_candidates.json',candidates); save(out/'mvc_selected_candidates.json',list(denominator.values()))
    records=[]; lineage=[]; failures=[]
    for n,j in enumerate(raw,1):
        c=None
        base={k:j[k] for k in ('trial','subject','score_subject','system','task','condition','capture_trial','staging_trial','start_1based')}
        sync=dict(status='task_origin_provisional' if j['system']=='Vicon' else 'trigger_mapping_provisional',
            hardware_delay_drift_verified=False,task_origin_verified=False if j['system']=='Vicon' else True)
        trial=dict(**base,emg_source=j['emg'],motion_source=j['motion'],synchronization=sync)
        try:
            mp=inp.add(j['motion']['path'],j['motion']['sha256'])
            ep=inp.add(j['emg']['path'],j['emg']['sha256'])
            c=FloatC3D(mp); seconds=TASK_SECONDS[j['task']]
            if j['system']=='Vicon': start=0.; streams=None
            else:
                if j.get('stage_emg_filename_matches_manifest') is not True: raise ValueError('STAGING_EMG_MISMATCH')
                names=[i for i,x in enumerate(c.labels) if x.lower()=='trigger1']
                if len(names)!=1: raise ValueError('TRIGGER_CHANNEL_AMBIGUOUS')
                trigger=trigger_diagnostics(c.channel(names[0]),c.fa); sync['trigger']=trigger
                ti=trigger['selected_index']
                if ti is None: raise ValueError('UNRESOLVED_TRIGGER_'+trigger['status'])
                start=task_emg_start(j['start_1based'],c.fm,ti,c.fa)
                sync.update(trigger_seconds=ti/c.fa,motion_task_start_seconds=(j['start_1based']-1)/c.fm)
                streams=read_csv_channels(ep,inp)
            trial['emg_interval_seconds']=[start,start+seconds]
            ang=angle_by.get(j['trial'])
            if ang and (ang['motion_source']['sha256']!=j['motion']['sha256'] or ang['seconds']!=seconds or
                ang['motion_source']['raw_indices'][0]!=j['start_1based']-1): raise ValueError('ANGLE_WINDOW_OR_SOURCE_DIFFERS')
            trial['angle_source']=ang
            for muscle,prefix,name in zip(MUSCLES,PREFIXES,CSV_NAMES):
                row=dict(**base,muscle=muscle,source_path=j['emg']['path'],source_sha256=j['emg']['sha256'],
                    synchronization_status=sync['status'],normalization_status='NO_CONFIRMED_MVC',
                    angle_mean_degrees=ang['mean_angle'] if ang else None,angle_pairing_status='matched_task_window_provisional_sync' if ang else 'ANGLE_UNAVAILABLE')
                try:
                    if streams is None:
                        idx=selected_channel(c,prefix); label=c.labels[idx]; unit=c.units[idx]; fs=c.fa
                        full=c.channel(idx); lo,hi=segment_indices(fs,len(full),start,seconds); x=full[lo:hi]
                        row.update(raw_channel=label,rate_hz=fs,raw_start=lo,raw_stop=hi,unit=unit)
                    else:
                        if name not in streams: raise ValueError('MISSING_NAMED_CSV_CHANNEL')
                        v=streams[name]; row.update(raw_channel=name,unit=v['unit'],
                            native_rate_hz=float(v['native'].get('PerChannelSampleRate','nan')),
                            native_values_csv_precision_equal=v['native_values_csv_precision_equal'],
                            missing_timestamp_rows_total=int(np.sum(~np.isfinite(v['t']))),
                            missing_signal_rows_total=int(np.sum(~np.isfinite(v['x']))))
                        local=timestamp_window(v['t'],v['x'],start,start+seconds)
                        lo,hi=local['emg_slice']; fs=local['rate_hz']; x=v['x'][lo:hi]; unit=v['unit']
                        row.update(rate_hz=fs,raw_start=lo,raw_stop=hi,clock_support=local)
                    metrics,y=amplitude(x,fs,j['system']); row.update(metrics,status='VALID_RAW_AMPLITUDE',signal_quality='passed_strict_support_with_flags',
                        duration_seconds=seconds,emg_start_seconds=start,rms_microvolt=metrics['rms']*1e6 if unit=='V' else None)
                    d=denominator.get((j['subject'],muscle,unit))
                    if d:
                        ratio=reference_ratio(metrics['rms'],d['reference']['value'])
                        row.update(raw_MVC_reference_ratio_percent=ratio,reference_source=d['path'],
                            reference_sha256=d['source_sha256'],reference_value=d['reference']['value'],
                            high_reference_ratio_flag=ratio>100,normalization_status='RAW_REFERENCE_RATIO_PROVISIONAL_NOT_PERCENT_MVC')
                except Exception as e: row.update(status='REJECTED',reason=str(e),signal_quality='failed_or_unresolved_support')
                records.append(row)
        except Exception as e:
            trial.update(status='REJECTED',reason=str(e)); failures.append(dict(**base,reason=str(e),detail=traceback.format_exc()))
            for muscle in MUSCLES:
                records.append(dict(**base,muscle=muscle,status='REJECTED',reason=str(e),
                    synchronization_status='unresolved',normalization_status='NO_CONFIRMED_MVC',
                    source_path=j['emg']['path'],source_sha256=j['emg']['sha256']))
        finally:
            if c: c.close()
        lineage.append(trial)
        if n%20==0: print('TASK_CHECKPOINT',n,flush=True); gc.collect()
    save(out/'trial_channel_results.json',records); save(out/'trial_lineage.json',lineage); save(out/'failures.json',failures)
    frame=pd.DataFrame(records); frame.drop(columns=['clock_support'],errors='ignore').to_csv(out/'trial_channel_results.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(columns=['trial','subject','muscle','percent_MVC','reason']).to_csv(out/'confirmed_mvc_normalized.csv',index=False)
    valid=frame[frame.status=='VALID_RAW_AMPLITUDE']
    counts=frame.assign(valid=frame.status=='VALID_RAW_AMPLITUDE').groupby(['score_subject','system','task','condition','muscle'],dropna=False).agg(expected=('trial','size'),valid=('valid','sum')).reset_index()
    counts.to_csv(out/'valid_counts.csv',index=False,encoding='utf-8-sig')
    # Existing immutable sources and archives are verified again before sealing.
    save(out/'inputs_before.json',inp.rows)
    after={name:snapshot(source(root,name)) for name in inp.rows}
    save(out/'inputs_after.json',after)
    if inp.rows!=after: raise ValueError('INPUT_CHANGED')
    for ref in refs: verify_archive(source(root,ref['path']),ref['seal'])
    save(out/'run.json',dict(status='RAW_COHORT_EXPLORATORY_PROCESSING_COMPLETE',source_invariance=True,
        old_archives_invariance=True,formal_percent_MVC_available=False,
        trials=len(raw),channel_records=len(records),valid_channel_records=len(valid),
        status_counts=dict(Counter(frame.status)),reason_counts=dict(Counter(frame.get('reason',pd.Series(dtype=str)).dropna())),parameters=PARAMETERS))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',required=True); p.add_argument('--output',required=True)
    p.add_argument('--audit',default='6.Reproducibility/emg_source_completeness_20261203_02')
    p.add_argument('--angles',default='6.Reproducibility/cortex_staging_mr_angles_20261202_02'); a=p.parse_args()
    root=Path(a.data_root).resolve(); out=new_archive(root,Path(a.output))
    try:
        run(root,out,source(root,a.audit),source(root,a.angles)); seal(out); print('SEALED_RAW_COHORT_STAGE',flush=True)
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8'); print('INCOMPLETE_STAGE_SEE_FAILURE',flush=True); return 1
    return 0


if __name__=='__main__': sys.exit(main())
