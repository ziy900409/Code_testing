"""Read-only explanation of archived high dispersion. All real output stays in study tree."""
import argparse
from decimal import Decimal
import html
from itertools import combinations
import json
from pathlib import Path
import traceback

import ezc3d
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from dispersion_diagnostics import covariance_partition,step_lengths,pair_distances,body_relative
from ellipse_metrics import ellipse_metrics
from reproduction_io import REPO,UNIT,dump,load,new_archive,provenance,seal,sha,snapshot,source,verify_archive
from reproduction_synthetic import jsonable
from task_dispersion import ellipse_geometry


def area(xy):
    try:return ellipse_metrics(xy,5.99,2.45,'axes')['area']
    except ValueError:return None


def extra_markers(c,lo,hi):
    labels=list(c['parameters']['POINT']['LABELS']['value'])
    result={}
    for role,native in [('M1','MOS1'),('M2','MOS2'),('M3','MOS3'),('M4','MOS4')]:
        found=[i for i,s in enumerate(labels) if s.split(':')[-1] in (role,native)]
        record=dict(status='UNAVAILABLE')
        if len(found)==1:
            i=found[0];points=c['data']['points'][:3,i,lo:hi].T.copy();res=c['data']['meta_points']['residuals'][0,i,lo:hi].copy()
            record.update(label=labels[i],index=i,invalid_count=int(np.count_nonzero(~np.isfinite(points).all(axis=1)|~np.isfinite(res)|(res<0))))
            if record['invalid_count']==0:record.update(status='AVAILABLE',points=points)
        result[role]=record
    return result


def analyze_trial(root,batch,metric,out,is_target):
    folder=batch/'trials'/metric['trial']
    with np.load(folder/'intermediates.npz') as saved:
        arrays={k:saved[k].copy() for k in saved.files}
    xy=arrays['xy'];n=len(xy);times=arrays['times'];elapsed=times-times[0]
    lo,hi=metric['raw_indices'];fs=metric['lineage']['fs']
    path=source(root,metric['lineage']['path']);assert sha(path)==metric['lineage']['sha256']
    c=ezc3d.c3d(str(path));indices=metric['lineage']['indices']
    raw=c['data']['points'][:3,indices,lo:hi].transpose(2,1,0)
    residual=c['data']['meta_points']['residuals'][0,indices,lo:hi].T
    np.testing.assert_array_equal(raw,arrays['raw']);np.testing.assert_array_equal(residual,arrays['residuals'])
    assert hi-lo==n and lo==0 and abs(n/fs-20)<1e-8
    geometry=ellipse_geometry(xy,2.45)
    np.testing.assert_allclose(area(xy),metric['value'],atol=1e-10,rtol=1e-9)
    raw_relative=raw[:,0]-raw[:,1]
    relative=arrays['relative_xyz']
    blocks=[]
    for seconds in (1,2,5):
        groups=np.floor(elapsed/seconds).astype(int).tolist()
        split=covariance_partition(xy,groups)
        np.testing.assert_allclose(split['within']+split['between'],split['total'],atol=1e-10,rtol=1e-9)
        centered=xy.copy()
        for g in split['groups']:
            mask=np.asarray(groups)==g;centered[mask]-=centered[mask].mean(axis=0)
        blocks.append(dict(seconds=seconds,between_trace_share=split['between_trace_share'],
            total_covariance=split['total'],within_covariance=split['within'],between_covariance=split['between'],
            block_center_removed_area_diagnostic=area(centered)))
    steps={}
    for name,p in [('mouse_raw',raw[:,0]),('finger_raw',raw[:,1]),('relative_raw',raw_relative),('relative_filtered',relative)]:
        d=step_lengths(p);j=int(np.argmax(d))
        steps[name]=dict(median=float(np.median(d)),q95=float(np.quantile(d,.95)),q99=float(np.quantile(d,.99)),
                        max=float(d[j]),max_raw_transition=[lo+j,lo+j+1],max_time_seconds=float(elapsed[j+1]))
    extra=extra_markers(c,lo,hi)
    available=[name for name,r in extra.items() if r['status']=='AVAILABLE']
    distance_info=[];distances=None
    if len(available)>=2:
        pairs=list(combinations(range(len(available)),2))
        distances=pair_distances(np.stack([extra[k]['points'] for k in available],axis=1),pairs)
        for j,(a,b) in enumerate(pairs):
            d=distances[:,j];median=float(np.median(d))
            distance_info.append(dict(pair=available[a]+'-'+available[b],median=median,min=float(d.min()),max=float(d.max()),
                std=float(np.std(d)),range_over_median=float(np.ptp(d)/median) if median>0 else None))
    body=dict(status='UNAVAILABLE');body_points=None
    if all(extra[k]['status']=='AVAILABLE' for k in ('M1','M2','M3')):
        try:
            body_points=body_relative(extra['M1']['points'],extra['M2']['points'],extra['M3']['points'],raw[:,1])
            global_trace=float(np.trace(np.cov(raw_relative,rowvar=False,ddof=1)))
            local_trace=float(np.trace(np.cov(body_points,rowvar=False,ddof=1)))
            np.testing.assert_allclose(np.linalg.norm(body_points,axis=1),np.linalg.norm(raw_relative,axis=1),atol=1e-8,rtol=1e-9)
            body=dict(status='AVAILABLE',global_3d_trace=global_trace,body_3d_trace=local_trace,
                body_over_global_trace=local_trace/global_trace if global_trace>0 else None,
                body_plane_area_diagnostic=area(body_points[:,[0,2]]),
                definition='MOS1 origin, MOS2 first axis, MOS3 plane; coordinates rows 0 and 2. Diagnostic only; no replacement statistic.')
        except ValueError as exc:body=dict(status='UNAVAILABLE',reason=str(exc))
    record=dict(subject=metric['subject'],condition=metric['condition'],trial=metric['trial'],capture_trial=metric['capture_trial'],
        formal_area=metric['value'],raw_unfiltered_area_diagnostic=area(raw_relative[:,:2]),
        raw_over_filtered_area=area(raw_relative[:,:2])/metric['value'] if area(raw_relative[:,:2]) is not None else None,
        eigenvalues=geometry['eigenvalues'],axis_ratio=geometry['axis_ratio'],std_xy=np.std(xy,axis=0,ddof=1),
        center=geometry['center'],range_xy=np.ptp(xy,axis=0),blocks=blocks,steps=steps,
        source=metric['lineage'],raw_indices=[lo,hi],n_samples=n,negative_residual_count=int(np.count_nonzero(residual<0)),
        nonfinite_primary_coordinate_count=int(np.count_nonzero(~np.isfinite(raw))),
        mouse_markers={k:{field:v for field,v in val.items() if field!='points'} for k,val in extra.items()},
        mouse_pair_distances=distance_info,body_frame=body,is_target=is_target)
    target=out/'trials'/metric['trial'];target.mkdir(parents=True,exist_ok=False)
    dump(target/'diagnosis.json',jsonable(record))
    np.savez_compressed(target/'diagnostic_signals.npz',times=elapsed,relative_raw=raw_relative,relative_filtered=relative,
                        body_relative=body_points if body_points is not None else np.empty((0,3)),
                        pair_distances=distances if distances is not None else np.empty((n,0)))
    if is_target:
        fig=Figure(figsize=(15,10),layout='constrained');axes=fig.subplots(3,2)
        ax=axes[0,0];sc=ax.scatter(xy[:,0],xy[:,1],c=elapsed,cmap='viridis',s=3,rasterized=True)
        ax.plot(geometry['vertices'][:,0],geometry['vertices'][:,1],color='#D55E00',lw=1)
        ax.set(title='Formal global XY, colour = seconds',xlabel='Relative X (mm)',ylabel='Relative Y (mm)');ax.set_aspect('equal',adjustable='box')
        fig.colorbar(sc,ax=ax,label='Seconds from task start')
        ax=axes[0,1]
        for j,label in enumerate(('X','Y','Z')):
            ax.plot(elapsed,raw_relative[:,j],alpha=.2,lw=.5)
            ax.plot(elapsed,relative[:,j],label=label,lw=.9)
        ax.set(title='Relative position: raw light, filtered solid',xlabel='Seconds',ylabel='mm');ax.legend()
        ax=axes[1,0]
        for j,label in enumerate(('X','Y','Z')):
            ax.plot(elapsed,raw[:,0,j],label='mouse '+label,lw=.8)
            ax.plot(elapsed,raw[:,1,j],label='finger '+label,lw=.6,ls='--')
        ax.set(title='Original marker XYZ',xlabel='Seconds',ylabel='mm');ax.legend(ncol=3,fontsize=7)
        ax=axes[1,1]
        ax.plot(elapsed,np.linalg.norm(raw_relative,axis=1),color='#0072B2')
        ax.set(title='Original mouse-to-finger 3D distance',xlabel='Seconds',ylabel='mm')
        ax=axes[2,0]
        if distances is not None:
            for j,r in enumerate(distance_info):ax.plot(elapsed,distances[:,j],label=r['pair'],lw=.8)
            ax.legend(fontsize=7,ncol=3)
        ax.set(title='Mouse-marker pair distances (raw)',xlabel='Seconds',ylabel='mm')
        ax=axes[2,1]
        if body_points is not None:
            ax.scatter(body_points[:,0],body_points[:,2],c=elapsed,cmap='viridis',s=3,rasterized=True)
            ax.set_aspect('equal',adjustable='box')
        else:ax.text(.1,.5,'Body-frame probe unavailable',transform=ax.transAxes)
        ax.set(title='Mouse-frame plane: diagnostic only',xlabel='Local first axis (mm)',ylabel='Local in-plane axis (mm)')
        fig.suptitle(f'{metric["subject"]} / {metric["condition"]} / capture {metric["capture_trial"]} / area={metric["value"]:.6g} mm²')
        fig.savefig(target/'diagnosis.png',dpi=150);fig.savefig(target/'diagnosis.pdf');fig.clear()
    return jsonable(record)


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True,type=Path);p.add_argument('--batch',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--targets-json',required=True)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:
        if root.resolve().is_relative_to(REPO) or REPO.is_relative_to(root.resolve()):raise ValueError('Separate research root required.')
        batch=source(root,str(a.batch.absolute().relative_to(root)));out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        verify_archive(batch);before=sha(batch/'FINAL_HASHES.json');code=provenance()
        requested=json.loads(a.targets_json)
        assert requested and len({(r['subject'],r['condition']) for r in requested})==len(requested)
        dump(out/'request.json',requested)
        records=[r for r in load(batch/'trial_metrics.json') if r['task']=='LargeFlick']
        subjects={r['subject'] for r in requested};keys={(r['subject'],r['condition']) for r in requested}
        scoped=[r for r in records if r['subject'] in subjects]
        assert all(any(m['subject']==r['subject'] and m['condition']==r['condition'] for m in records) for r in requested)
        input_names=sorted({r['lineage']['path'] for r in scoped});inputs={n:snapshot(source(root,n)) for n in input_names}
        table=load(batch/'LargeFlick/subject_condition.json');diagnostics=[]
        for m in scoped:
            diagnostics.append(analyze_trial(root,batch,m,out,(m['subject'],m['condition']) in keys))
        dump(out/'diagnostics.json',diagnostics)
        trial_rows=[];group_rows=[]
        for request in requested:
            ms=[r for r in records if r['subject']==request['subject'] and r['condition']==request['condition']]
            total=sum(Decimal(str(r['value'])) for r in ms);mean=float(total/len(ms))
            recorded=table['matrix'][table['subjects'].index(request['subject'])][table['conditions'].index(request['condition'])]
            np.testing.assert_allclose(mean,recorded,atol=1e-10,rtol=1e-12)
            group_rows.append(dict(subject=request['subject'],condition=request['condition'],n=len(ms),mean_area=mean,
                                   min_trial_area=min(r['value'] for r in ms),max_trial_area=max(r['value'] for r in ms)))
            for m in ms:
                d=next(x for x in diagnostics if x['trial']==m['trial'])
                trial_rows.append(dict(subject=m['subject'],condition=m['condition'],capture_trial=m['capture_trial'],trial=m['trial'],
                    area=m['value'],share_of_three_trial_sum=float(Decimal(str(m['value']))/total),
                    raw_over_filtered_area=d['raw_over_filtered_area'],between_1s_trace_share=d['blocks'][0]['between_trace_share'],
                    body_status=d['body_frame']['status'],body_over_global_3d_trace=d['body_frame'].get('body_over_global_trace'),
                    body_plane_area_diagnostic=d['body_frame'].get('body_plane_area_diagnostic'),
                    max_raw_relative_step=d['steps']['relative_raw']['max'],
                    mouse_pair_largest_relative_range=max((v['range_over_median'] for v in d['mouse_pair_distances'] if v['range_over_median'] is not None),default=None)))
        pd.DataFrame(group_rows).to_csv(out/'group_reproduction.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(trial_rows).to_csv(out/'target_trials.csv',index=False,encoding='utf-8-sig')
        summary=pd.DataFrame(trial_rows).drop(columns=['trial','body_status'])
        summary=summary.rename(columns={'share_of_three_trial_sum':'trial_sum_share','between_1s_trace_share':'1s_between_trace',
            'body_over_global_3d_trace':'body/global_trace','body_plane_area_diagnostic':'body_plane_area',
            'max_raw_relative_step':'max_step','mouse_pair_largest_relative_range':'max_pair_range/median',
            'raw_over_filtered_area':'raw/filtered_area'})
        display=summary.map(lambda v:f'{v:.4g}' if isinstance(v,(float,np.floating)) else str(v))
        fig=Figure(figsize=(21,5),layout='constrained');ax=fig.subplots();ax.axis('off')
        tab=ax.table(cellText=display.values,colLabels=display.columns,loc='center',cellLoc='center')
        tab.auto_set_font_size(False);tab.set_fontsize(8);tab.scale(1,1.8)
        ax.set_title('Diagnostic summary: area mm²; step mm/sample; trace shares are NOT area shares. Body frame is diagnostic only.')
        fig.savefig(out/'summary.png',dpi=150);fig.clear()
        controls=[r for r in table['lineage'] if r['subject'] in subjects]
        pd.DataFrame(controls).to_csv(out/'same_subject_controls.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame([r for r in table['lineage'] if r['condition'] in {x['condition'] for x in requested}]).to_csv(out/'same_condition_controls.csv',index=False,encoding='utf-8-sig')
        body=['<h1>LargeFlick 高面積來源診斷</h1>',
              '<p>只讀原封存與原來源；正式20秒窗、指標、納入與統計完全不變。所有分段／mouse-frame／未濾波結果只作診斷。</p>',
              '<h2>平均重現與三次分布</h2>',pd.DataFrame(group_rows).to_html(index=False),pd.DataFrame(trial_rows).to_html(index=False),
              '<p>between_1s_trace_share為每秒block均值變動占總變異(trace)的比例，不是面積百分比。body_over_global_3d_trace比較同一原始相對向量在三點mouse frame與global frame的變異，不能直接當作正式方法修正。滑鼠點間距離用於檢查幾何一致性，未設定排除閾值。</p>',
              '<h2>同一受試者四條件對照</h2>',pd.DataFrame(controls).to_html(index=False)]
        for row in trial_rows:
            name=row['trial'];body+=['<h2>'+html.escape(row['subject']+' / '+row['condition']+' / '+str(row['capture_trial']))+'</h2>',
              '<img style="max-width:1450px;width:100%" src="trials/'+name+'/diagnosis.png">']
        body+=['<h2>判定界線</h2><p>可確認平均與資料處理是否一致、變異的時間／座標表達貢獻；單靠這些訊號不能認定實際重新握持、錯標、硬體原因或表現好壞。額外標記缺失的探針保持UNAVAILABLE，不刪幀或換點。原正式結果與SmallFlick缺件判定不改。</p>']
        (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font-family:Arial,sans-serif;margin:30px;line-height:1.55}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:5px}</style>'+''.join(body),encoding='utf-8',newline='\n')
        after={n:snapshot(source(root,n)) for n in input_names};assert inputs==after
        verify_archive(batch,before);assert code['tools']==provenance()['tools']
        dump(out/'run.json',dict(provenance=code,prior_batch=dict(path=batch.relative_to(root).as_posix(),seal_sha256=before),
             source_snapshots=inputs,source_snapshots_after=after,diagnostic_only=True,formal_results_unchanged=True,
             hypotheses=['trial_contribution','temporal_centroid_changes','tracking_geometry','processing_or_coordinate_effect'],
             controls='All four conditions of the specified subjects; archived same conditions of all other subjects.',
             method_judge='PROVISIONAL_DIAGNOSTIC_ONLY'))
        seal(out);print('DIAGNOSTIC_REPORT_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_DIAGNOSTIC_STAGE');return 1


if __name__=='__main__':raise SystemExit(main())
