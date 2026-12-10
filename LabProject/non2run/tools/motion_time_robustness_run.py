"""Existing-data-only motion robustness. No outcome fitting or threshold selection."""
import argparse
from collections import Counter
import gc
import itertools
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
from motion_time_structure import summarize,segment_speed,locate_mouse
from motion_time_robustness_masks import stage_masks,compare_masks,segment_overlap_graph
from motion_time_robustness_summaries import near_threshold,repeatability,compare_recordings,time_bins
from motion_time_robustness_signals import subset_speed,filter_branches
from performance_motion_sources import point_data
from motion_time_robustness_io import *


def simple_summary(s,mask,fs):
    n=len(s);moving=int(np.count_nonzero(mask))
    return dict(low_speed_fraction=float((n-moving)/n),moving_speed_median=float(np.median(s[mask])) if moving else None,
        low_speed_fraction_status='COMPUTED_PROVISIONAL',moving_speed_median_status='COMPUTED_PROVISIONAL' if moving else 'NOT_ESTIMABLE_NO_MOVING_INTERVALS',
        moving_intervals=moving,low_speed_intervals=n-moving,exposure_s=n/fs)


def context(r):
    return {k:r.get(k) for k in ('job_id','subject','task','condition','system','fs','raw_indices','interval_indices','source_unit','length_to_mm')}


def verify_baseline(report,r,c,s,fs,lo):
    stored=load(report/'trials'/r['job_id']/'segments.json');old={x['threshold_mm_s']:x for x in stored}
    if set(old)!=set(c['baseline']['thresholds_mm_s']):raise ValueError('BASELINE_THRESHOLD_CONFLICT')
    for t in c['baseline']['thresholds_mm_s']:
        result=summarize(s,fs,t,c['baseline'],lo)
        for key in (*METRICS,'exposure_s','moving_intervals','low_speed_intervals','segments'):
            if result[key]!=old[t][key]:raise ValueError('BASELINE_REPLAY_CONFLICT:'+key)


def check_engineering(path):
    verify_archive(path,sha(path/'FINAL_HASHES.json'))
    run=load(path/'run.json')
    if run['status']!='PASS_MOTION_TIME_ROBUSTNESS_ENGINEERING':raise ValueError('ENGINEERING_NOT_PASS')
    if not run.get('sources') or run.get('synthetic_gate_only'):raise ValueError('ENGINEERING_MANIFEST_NOT_FORMAL')
    for name,digest in run['sources'].items():
        if sha(source(UNIT,name))!=digest:raise ValueError('ENGINEERING_SOURCE_CHANGED:'+name)
    return run


def preflight(root,out,a,c):
    check_engineering(a.engineering)
    shutil.copytree(a.engineering,out/'engineering')
    verify_archive(out/'engineering',sha(a.engineering/'FINAL_HASHES.json'))
    paths=sources(root,c);report=paths['speed_report'];rows=recording_rows(report,c)
    before={};cache={};checks=[]
    for r in rows:
        capture(root,r['path'],before,cache,r['sha256'])
        if r['status']=='COMPUTED_PROVISIONAL':
            s,fs,lo=cached_trial(report,r,c);verify_baseline(report,r,c,s,fs,lo)
            for name in ('speed.npz','segments.json'):
                capture(root,(report/'trials'/r['job_id']/name).relative_to(root).as_posix(),before,cache)
            checks.append(dict(job_id=r['job_id'],status='PASS_CACHE_AXIS_AND_BASELINE_REPLAY',intervals=len(s),fs=fs))
        else:checks.append(dict(job_id=r['job_id'],status='ORIGINAL_NOT_AVAILABLE_PRESERVED',reason=r['reason']))
    save_table(out,'recordings',rows);dump(out/'checks.json',checks);dump(out/'references.json',c['input_policy']['source_roles'])
    dump(out/'inputs_before.json',before);dump(out/'inputs_after.json',unchanged(root,before));sources(root,c)
    return dict(status='PASS_MOTION_TIME_ROBUSTNESS_PREFLIGHT',recordings=len(rows),cache_computable=sum(r['status']=='COMPUTED_PROVISIONAL' for r in rows),
        config_sha256=sha(a.config),engineering=dict(original_path=str(a.engineering),frozen_path='engineering',run_sha256=sha(a.engineering/'run.json'),seal_sha256=sha(a.engineering/'FINAL_HASHES.json')),
        independent_reference_status='NOT_ESTABLISHED',method_status='PROVISIONAL',estimated_new_score_associations=False)


def preflight_input(root,a,c):
    p=source(root,a.preflight);verify_archive(p,a.preflight_seal);run=load(p/'run.json')
    if run['status']!='PASS_MOTION_TIME_ROBUSTNESS_PREFLIGHT' or run['config_sha256']!=sha(a.config):raise ValueError('PREFLIGHT_CONFIG_OR_STATUS_CONFLICT')
    rows=load(p/'recordings.json');paths=sources(root,c)
    if rows!=recording_rows(paths['speed_report'],c):raise ValueError('PREFLIGHT_MOTHER_SET_CONFLICT')
    return p,rows,paths['speed_report']


def primary(root,out,a,c,rows,report):
    b=c['baseline'];ts=b['thresholds_mm_s'];grid=c['phase_primary']['rule_grid']
    names=('baseline_summaries','mask_comparisons','rule_stages','rule_grid','rule_comparisons','near_threshold','segment_components_index','not_estimable_reasons')
    data={name:[] for name in names};before={};cache={}
    (out/'trials').mkdir()
    for i,r in enumerate(rows):
        base=context(r)
        if r['status']!='COMPUTED_PROVISIONAL':
            data['not_estimable_reasons'].append(dict(base,module='all_primary',status=r['status'],reason=r['reason']))
            for t in ts:data['baseline_summaries'].append(dict(base,threshold_mm_s=t,low_speed_fraction=None,moving_speed_median=None,status=r['status'],reason=r['reason']))
            continue
        s,fs,lo=cached_trial(report,r,c);verify_baseline(report,r,c,s,fs,lo)
        cache_path=report/'trials'/r['job_id']/'speed.npz';capture(root,cache_path.relative_to(root).as_posix(),before,cache)
        trial=out/'trials'/r['job_id'];trial.mkdir();shutil.copyfile(cache_path,trial/'speed.npz')
        masks={};baselines={};summary={}
        for t in ts:
            z=stage_masks(s,fs,t,b['minimum_move_s'],b['merge_low_gap_s'],lo,include_segments=False)
            baselines[t]=z['masks']['final'];summary[t]=z['stages'][-1]
            data['baseline_summaries'].append(dict(base,threshold_mm_s=t,**{k:v for k,v in summary[t].items() if k!='stage'},status='COMPUTED_PROVISIONAL',reason=None))
            for key,mask in z['masks'].items():masks[f'T{t:g}_{key}']=mask
            for key,mask in z['change_masks'].items():masks[f'T{t:g}_{key}']=mask
            for st in z['stages']:data['rule_stages'].append(dict(base,threshold_mm_s=t,**st,**z['counts']))
            for minimum,gap in itertools.product(grid['minimum_move_s'],grid['merge_low_gap_s']):
                isbase=minimum==b['minimum_move_s'] and gap==b['merge_low_gap_s']
                alt=z if isbase else stage_masks(s,fs,t,minimum,gap,lo,include_segments=False)
                params=dict(threshold_mm_s=t,minimum_move_s=minimum,merge_low_gap_s=gap)
                masks[f'T{t:g}_min{minimum:g}_gap{gap:g}']=alt['masks']['final']
                val=alt['stages'][-1];data['rule_grid'].append(dict(base,**params,**val,is_baseline=isbase))
                if not isbase:
                    ma,mb=summary[t]['moving_speed_median'],val['moving_speed_median']
                    data['rule_comparisons'].append(dict(base,**params,**compare_masks(baselines[t],alt['masks']['final'],fs,lo),
                        moving_speed_median_difference=None if ma is None or mb is None else mb-ma))
        components=[]
        for ta,tb in itertools.combinations(ts,2):
            d=compare_masks(baselines[ta],baselines[tb],fs,lo);g=segment_overlap_graph(baselines[ta],baselines[tb],fs,lo)
            ma,mb=summary[ta]['moving_speed_median'],summary[tb]['moving_speed_median']
            data['mask_comparisons'].append(dict(base,threshold_a_mm_s=ta,threshold_b_mm_s=tb,**d,component_counts=g['counts'],
                moving_speed_median_difference=None if ma is None or mb is None else mb-ma))
            components.append(dict(threshold_a_mm_s=ta,threshold_b_mm_s=tb,**g))
        dump(trial/'segment_components.json',components)
        data['segment_components_index'].append(dict(base,path=(trial/'segment_components.json').relative_to(out).as_posix(),component_count=sum(len(z['components']) for z in components)))
        packed_masks(trial/'masks.npz',masks,fs,lo)
        data['near_threshold'].extend(dict(base,**x) for x in near_threshold(s,fs,ts,c['phase_primary']['near_threshold']['relative_half_widths']))
        for t in ts:
            if summary[t]['moving_speed_median'] is None:data['not_estimable_reasons'].append(dict(base,module='moving_speed_median',threshold_mm_s=t,status='NOT_ESTIMABLE_NO_MOVING_INTERVALS',reason='NO_RETAINED_MOVING_INTERVALS'))
        if i%50==0:print('PRIMARY_RECORDINGS',i,flush=True)
    rep=repeatability(data['baseline_summaries'],ts)
    for key,values in rep.items():data['repeatability_'+key]=values
    data['recording_order_comparisons']=compare_recordings(data['baseline_summaries'],ts)
    for name,values in data.items():save_table(out,name,values)
    dump(out/'inputs_before.json',before);dump(out/'inputs_after.json',unchanged(root,before))
    return data


def secondary(root,out,a,c,rows,report):
    b=c['baseline'];ts=b['thresholds_mm_s'];data={name:[] for name in ('time_bins','marker_sensitivity','filter_sensitivity','not_estimable_reasons')}
    before={};cache={};(out/'trials').mkdir()
    for i,r in enumerate(rows):
        base=context(r)
        if r['status']!='COMPUTED_PROVISIONAL':
            data['not_estimable_reasons'].append(dict(base,module='all_secondary',status=r['status'],reason=r['reason']));continue
        capture(root,r['path'],before,cache,r['sha256'])
        cp=report/'trials'/r['job_id']/'speed.npz';capture(root,cp.relative_to(root).as_posix(),before,cache)
        s,fs,lo=cached_trial(report,r,c);masks={};trial=out/'trials'/r['job_id'];trial.mkdir();shutil.copyfile(cp,trial/'speed.npz')
        original_masks={t:segment_speed(s,fs,t,b['minimum_move_s'],b['merge_low_gap_s']) for t in ts}
        for t in ts:data['time_bins'].extend(dict(base,threshold_mm_s=t,**x) for x in time_bins(s,original_masks[t],fs,lo))
        points,residual,meta=point_data(source(root,r['path']));ix=locate_mouse(meta['labels'],r['system'])
        if meta['fs']!=fs or meta['length_to_mm']!=r['length_to_mm'] or meta['source_unit']!=r['source_unit']:raise ValueError('RAW_METADATA_CHANGED')
        p=points[:,ix];res=residual[:,ix];del points,residual
        rawbase=subset_speed(p,res,fs,*r['raw_indices'],r['length_to_mm'],b)
        np.testing.assert_allclose(rawbase['speed'],s,rtol=1e-8,atol=1e-8)
        rawbase_differences={str(t):int(np.count_nonzero(segment_speed(rawbase['speed'],fs,t,b['minimum_move_s'],b['merge_low_gap_s'])!=original_masks[t])) for t in ts}
        if any(rawbase_differences.values()):raise ValueError('RAW_BASELINE_THRESHOLD_ROUNDOFF_DISAGREEMENT')
        speed_arrays={}
        for pair in ((0,1),(0,2),(1,2)):
            z=subset_speed(p,res,fs,*r['raw_indices'],r['length_to_mm'],b,subset=pair)
            speed_arrays['marker_'+'_'.join(str(k+1) for k in pair)]=z['speed']
            for t in ts:
                mask=segment_speed(z['speed'],fs,t,b['minimum_move_s'],b['merge_low_gap_s']);key='markers_'+'_'.join(str(k+1) for k in pair)+f'_T{t:g}';masks[key]=mask
                original=simple_summary(s,original_masks[t],fs);current=simple_summary(z['speed'],mask,fs)
                data['marker_sensitivity'].append(dict(base,threshold_mm_s=t,marker_subset=[k+1 for k in pair],**simple_summary(z['speed'],mask,fs),
                    baseline_moving_speed_median=original['moving_speed_median'],baseline_low_speed_fraction=original['low_speed_fraction'],
                    moving_speed_median_difference=None if original['moving_speed_median'] is None or current['moving_speed_median'] is None else current['moving_speed_median']-original['moving_speed_median'],
                    comparison=compare_masks(original_masks[t],mask,fs,lo),baseline_roundoff_disagreement_intervals=rawbase_differences[str(t)],status='COMPUTED_PROVISIONAL'))
        branches=filter_branches(p,res,fs,*r['raw_indices'],r['length_to_mm'],c['phase_secondary']['filter_sensitivity']['branches'])
        for branch in branches:
            if branch['status']!='COMPUTED_PROVISIONAL':
                data['filter_sensitivity'].append(dict(base,filter_id=branch['id'],status=branch['status'],reason=branch['reason']))
                data['not_estimable_reasons'].append(dict(base,module='filter_sensitivity',filter_id=branch['id'],status=branch['status'],reason=branch['reason']));continue
            z=branch['result'];speed_arrays[branch['id']]=z['speed']
            for t in ts:
                mask=segment_speed(z['speed'],fs,t,b['minimum_move_s'],b['merge_low_gap_s']);masks[branch['id']+f'_T{t:g}']=mask
                original=simple_summary(s,original_masks[t],fs);current=simple_summary(z['speed'],mask,fs)
                data['filter_sensitivity'].append(dict(base,threshold_mm_s=t,filter_id=branch['id'],**simple_summary(z['speed'],mask,fs),
                    baseline_moving_speed_median=original['moving_speed_median'],baseline_low_speed_fraction=original['low_speed_fraction'],
                    moving_speed_median_difference=None if original['moving_speed_median'] is None or current['moving_speed_median'] is None else current['moving_speed_median']-original['moving_speed_median'],
                    filter_config=z['filter_config'],filter_sos=z['filter_sos'].tolist(),padlen_s=z['filter_config']['padlen']/fs,
                    comparison=compare_masks(original_masks[t],mask,fs,lo),status='COMPUTED_PROVISIONAL',reason=None))
        np.savez_compressed(trial/'filter_speeds.npz',**speed_arrays,fs=np.array(fs),offset=np.array(lo))
        packed_masks(trial/'masks.npz',masks,fs,lo)
        del p,res,rawbase,branches,speed_arrays;gc.collect()
        if i%25==0:print('SECONDARY_RECORDINGS',i,flush=True)
    for name,values in data.items():save_table(out,name,values)
    dump(out/'inputs_before.json',before);dump(out/'inputs_after.json',unchanged(root,before))
    return data


def analyze(root,out,a,c):
    pre,rows,report=preflight_input(root,a,c)
    save_table(out,'recordings',rows)
    data=primary(root,out,a,c,rows,report) if a.phase=='primary' else secondary(root,out,a,c,rows,report)
    from motion_time_robustness_report import build_report
    facts=build_report(out,data,rows,c,a.phase)
    dump(out/'references.json',[dict(role='preflight',path=a.preflight,seal_sha256=a.preflight_seal),*c['input_policy']['source_roles']])
    verify_archive(pre,a.preflight_seal);sources(root,c)
    return dict(status='MOTION_TIME_ROBUSTNESS_'+a.phase.upper()+'_COMPLETE',phase=a.phase,recordings=len(rows),
        method_status='PROVISIONAL',researcher_status_judge=None,independent_reference_status='NOT_ESTABLISHED',
        estimated_new_score_associations=False,score_association_status='NOT_ASSESSED_THRESHOLD_UNVALIDATED',
        ready_for_score_specification=False,counts={name:len(values) for name,values in data.items()},facts=facts)


def main(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['engineering','preflight','analyze','validate','delivery'])
    ap.add_argument('--data-root',type=Path);ap.add_argument('--config',type=Path,default=CONFIG);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--engineering',type=Path);ap.add_argument('--preflight');ap.add_argument('--preflight-seal')
    ap.add_argument('--engineering-smoke',type=Path,default=HERE/'io_engineering/smoke.json')
    ap.add_argument('--phase',choices=['primary','secondary']);ap.add_argument('--report');ap.add_argument('--report-seal')
    ap.add_argument('--primary');ap.add_argument('--primary-seal');ap.add_argument('--secondary');ap.add_argument('--secondary-seal')
    ap.add_argument('--primary-validation');ap.add_argument('--primary-validation-seal');ap.add_argument('--secondary-validation');ap.add_argument('--secondary-validation-seal')
    a=ap.parse_args(argv);c=configuration(a.config)
    if a.mode=='engineering':
        from motion_time_robustness_engineering import engineering
        return engineering(a.output,smoke_path=a.engineering_smoke)
    if a.data_root is None:ap.error('--data-root required')
    root=a.data_root.resolve()
    if a.mode=='preflight' and a.engineering is None:ap.error('--engineering required')
    if a.mode=='analyze' and not(a.preflight and a.preflight_seal and a.phase):ap.error('--preflight/--preflight-seal/--phase required')
    if a.mode=='validate' and not(a.report and a.report_seal):ap.error('--report/--report-seal required')
    out=archive_dir(root,a.output)
    try:
        if a.mode=='preflight':run=preflight(root,out,a,c);options=dict(engineering=out/'engineering')
        elif a.mode=='analyze':run=analyze(root,out,a,c);options=dict(preflight=a.preflight,preflight_seal=a.preflight_seal,phase=a.phase)
        elif a.mode=='validate':
            from motion_time_robustness_validate import validate
            run=validate(root,out,a,c);options=dict(report=a.report,report_seal=a.report_seal)
        else:
            from motion_time_robustness_validate import delivery
            run=delivery(root,out,a,c)
            options={k:getattr(a,k) for k in ('primary','primary_seal','secondary','secondary_seal','primary_validation','primary_validation_seal','secondary_validation','secondary_validation_seal')}
        digest=finish(out,c,run,a.mode,root,**options);print(run['status'],digest,flush=True)
    except Exception:
        write(out/'failure.txt',traceback.format_exc());print('INCOMPLETE_SEE_NEW_STAGE',flush=True);return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
