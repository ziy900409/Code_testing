"""Independent post-seal arithmetic audit; no method or outcome validation.

No production segmentation, graph, summary or signal kernel is imported here.
Only immutable IO gates and the C3D decoder are shared.  Continuous raw checks
use a BA filter on the centroid, versus production SOS on marker coordinates.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
import math
import re
import statistics
import bisect

import numpy as np
from scipy import signal
from motion_time_robustness_io import (load, dump, source, sha, verify_archive,
    sources, recording_rows, unchanged, write)

METRICS = ('low_speed_fraction', 'moving_speed_median')
GROUP = ('subject', 'task', 'condition', 'system')


def same(actual, expected, label='value'):
    """Expected projection: extras may be provenance, required fields may not vanish."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), label
        for key, value in expected.items():
            assert key in actual, label+':missing:'+key
            same(actual[key], value, label+'.'+key)
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), label+':length'
        for i, (a, b) in enumerate(zip(actual, expected)):same(a,b,label+'.'+str(i))
    elif expected is None:
        assert actual is None, label+':null'
    elif isinstance(expected, bool):
        assert actual is expected, label+':bool'
    elif isinstance(expected, (int, float)):
        assert actual is not None and not isinstance(actual, bool), label+':number'
        assert math.isfinite(float(actual)), label+':finite'
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), label+':numeric'
    else:assert actual == expected, label


def runs(mask):
    out=[]; start=0
    for k in range(1,len(mask)+1):
        if k == len(mask) or mask[k] != mask[start]:
            out.append((start,k,bool(mask[start])));start=k
    return out


def literal_masks(speed, fs, threshold, minimum, gap):
    raw=[float(v)>threshold for v in speed];closed=list(raw)
    for a,b,state in runs(raw):
        if not state and a and b<len(raw) and (b-a)/fs < gap-1e-12:
            for k in range(a,b):closed[k]=True
    final=list(closed)
    for a,b,state in runs(closed):
        if state and (b-a)/fs < minimum-1e-12:
            for k in range(a,b):final[k]=False
    return dict(raw=raw,after_gap=closed,final=final)


def scalar_summary(speed, mask, fs):
    chosen=[float(v) for v,m in zip(speed,mask) if m];n=len(speed);nm=len(chosen)
    return dict(low_speed_fraction=(n-nm)/n if n else None,
        moving_speed_median=statistics.median(chosen) if chosen else None,
        moving_intervals=nm,low_speed_intervals=n-nm,exposure_s=n/fs,
        low_speed_fraction_status='COMPUTED_PROVISIONAL' if n else 'EMPTY_TIME_BIN',
        moving_speed_median_status='COMPUTED_PROVISIONAL' if nm else
            'NOT_ESTIMABLE_NO_MOVING_INTERVALS' if n else 'EMPTY_TIME_BIN')


def scalar_comparison(a,b,fs,offset):
    n=len(a);states={}
    for name,value in [('moving',True),('low_speed',False)]:
        ac=sum(x==value for x in a);bc=sum(x==value for x in b)
        intersection=sum(x==value and y==value for x,y in zip(a,b))
        union=ac+bc-intersection
        states[name]=dict(a_intervals=ac,b_intervals=bc,intersection_intervals=intersection,
            union_intervals=union,intersection_s=intersection/fs,union_s=union/fs,
            jaccard=intersection/union if union else None,status='COMPUTED' if union else 'ABSENT_IN_BOTH')
    disagreement=sum(x!=y for x,y in zip(a,b));la=(n-sum(a))/n;lb=(n-sum(b))/n
    def degeneracy(m):return 'ALL_MOVING' if all(m) else 'ALL_LOW_SPEED' if not any(m) else 'MIXED'
    return dict(interval_count=n,raw_interval=[offset,offset+n],exposure_s=n/fs,
        disagreement_intervals=disagreement,disagreement_s=disagreement/fs,
        disagreement_fraction=disagreement/n,states=states,
        degeneracy=dict(a=degeneracy(a),b=degeneracy(b)),low_speed_fraction_a=la,
        low_speed_fraction_b=lb,low_speed_fraction_delta=lb-la,
        comparison_direction='B_MINUS_A',comparison_kind='WITHIN_RECORDING_SETTING_DIFFERENCE_NOT_ACCURACY')


def graph_oracle(a,b,fs,offset):
    """Independent positive edges via per-interval labels (linear in exposure)."""
    n=len(a);components=[];counts={k:0 for k in ('ONE_TO_ONE','SPLIT_IN_B','MERGED_IN_B','COMPLEX_REPARTITION','ONLY_A','ONLY_B')}
    for state_name,state in [('moving',True),('low_speed',False)]:
        aa=[(x,y) for x,y,v in runs(a) if v==state];bb=[(x,y) for x,y,v in runs(b) if v==state]
        labels=[]
        for ranges in (aa,bb):
            lab=[None]*n
            for k,(lo,hi) in enumerate(ranges):lab[lo:hi]=[k]*(hi-lo)
            labels.append(lab)
        overlaps=defaultdict(list)
        for k,(i,j) in enumerate(zip(*labels)):
            if i is not None and j is not None:overlaps[i,j].append(k)
        neighbors={('a',i):set() for i in range(len(aa))};neighbors.update({('b',j):set() for j in range(len(bb))})
        edges_by_a=defaultdict(list)
        for i,j in sorted(overlaps):
            neighbors['a',i].add(('b',j));neighbors['b',j].add(('a',i));edges_by_a[i].append(j)
        seen=set();index=0
        for seed in sorted(neighbors):
            if seed in seen:continue
            todo=[seed];found=set()
            while todo:
                node=todo.pop()
                if node in found:continue
                found.add(node);todo.extend(neighbors[node]-found)
            seen.update(found);ai=sorted(k for side,k in found if side=='a');bi=sorted(k for side,k in found if side=='b')
            na,nb=len(ai),len(bi)
            typ='ONLY_B' if not na else 'ONLY_A' if not nb else 'ONE_TO_ONE' if na==nb==1 else 'SPLIT_IN_B' if na==1 else 'MERGED_IN_B' if nb==1 else 'COMPLEX_REPARTITION'
            counts[typ]+=1
            def records(ranges,ix,side):
                return [dict(index=k,id=f'{side}_{state_name}_{k}',raw_interval=[offset+ranges[k][0],offset+ranges[k][1]],duration_s=(ranges[k][1]-ranges[k][0])/fs,
                    censored_start=ranges[k][0]==0,censored_end=ranges[k][1]==n) for k in ix]
            ar=records(aa,ai,'a');br=records(bb,bi,'b');cs=any(r['censored_start'] for r in ar+br);ce=any(r['censored_end'] for r in ar+br)
            edges=[]
            for i in ai:
                for j in edges_by_a[i]:
                    ks=overlaps[i,j];assert ks==list(range(ks[0],ks[-1]+1)), 'GRAPH_NONCONTIGUOUS_OVERLAP'
                    edges.append(dict(a_index=i,b_index=j,raw_interval=[offset+ks[0],offset+ks[-1]+1],overlap_intervals=len(ks),overlap_s=len(ks)/fs))
            sd=ed=dd=None
            if na==nb==1:
                a0,a1=aa[ai[0]];b0,b1=bb[bi[0]]
                sd=None if cs else (b0-a0)/fs;ed=None if ce else (b1-a1)/fs;dd=((b1-b0)-(a1-a0))/fs
            components.append(dict(component_id=f'{state_name}_{index}',state=state_name,type=typ,a_segments=ar,b_segments=br,edges=edges,
                start_delta_s=sd,end_delta_s=ed,duration_delta_s=dd,censored_start=cs,censored_end=ce,
                duration_delta_kind='OBSERVED_WITHIN_WINDOW',boundary_status='NOT_ESTIMABLE_NON_ONE_TO_ONE' if na!=1 or nb!=1 else 'PARTIALLY_CENSORED' if cs or ce else 'COMPUTED_UNCENSORED'))
            index+=1
    return dict(components=components,counts=counts,interval_count=n,raw_interval=[offset,offset+n],exposure_s=n/fs,
        comparison_direction='B_MINUS_A',matching_policy='ALL_POSITIVE_OVERLAP_GRAPH_NO_FORCED_EVENT_PAIRING')


def indexed(rows, fields):
    result={}
    for row in rows:
        key=tuple(tuple(row[k]) if isinstance(row[k],list) else row[k] for k in fields)
        assert key not in result, 'DUPLICATE_ROW:'+str(fields)
        result[key]=row
    return result


def packed(path,n,fs,offset,names):
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)=={'packed','n','fs','offset','names','bitorder'}, 'MASK_NPZ_FIELDS'
        assert z['n'].shape==() and int(z['n'])==n, 'MASK_N'
        assert z['fs'].shape==() and float(z['fs'])==fs, 'MASK_FS'
        assert z['offset'].shape==() and int(z['offset'])==offset, 'MASK_OFFSET'
        assert str(z['bitorder'])=='little', 'MASK_BITORDER'
        keys=z['names'].tolist();assert isinstance(keys,list) and len(set(keys))==len(keys), 'MASK_NAMES'
        assert set(keys)==set(names), 'MASK_KEY_COVERAGE'
        arr=z['packed'];assert arr.dtype==np.uint8 and arr.shape==(len(keys),(n+7)//8), 'MASK_PACK_AXIS'
        bits=np.unpackbits(arr,axis=1,bitorder='little')
        assert not bits[:,n:].any(), 'MASK_NONZERO_PADDING'
        return {key:bits[i,:n].astype(bool).tolist() for i,key in enumerate(keys)}


def cache_axis(path,row,c):
    with np.load(path,allow_pickle=False) as z:
        s=z['speed_mm_s'].copy();fs=float(z['fs']);raw=z['raw_indices'].tolist();axis=z['interval_indices'].tolist()
        assert s.dtype.kind in 'fiu' and s.ndim==1 and len(s)>0 and np.isfinite(s).all() and (s>=0).all(), 'SPEED_VALUES'
        assert z['fs'].shape==() and raw==row['raw_indices'] and fs==row['fs'], 'SPEED_METADATA'
        lo,hi=raw;assert axis==[lo,hi-1]==row['interval_indices'] and len(s)==hi-lo-1, 'SPEED_INTERVAL_AXIS'
        start=row['start_1based']-1
        def snapped_ceil(v):
            nearest=round(v)
            return nearest if abs(v-nearest)<1e-8 else math.ceil(v)
        assert raw==[snapped_ceil((start/fs)*fs),snapped_ceil((start/fs+row['analysis_seconds'])*fs)], 'WINDOW_LENGTH'
        same(row['exposure_s'],len(s)/fs,'EXPOSURE')
        f=c['baseline']['filter'];sos=signal.butter(f['order'],f['cutoff_hz'],fs=fs,output='sos')
        np.testing.assert_allclose(z['filter_sos'],sos,rtol=1e-14,atol=1e-14)
    return s,fs,lo


def bins_oracle(s,m,fs,offset):
    n=len(s);out=[]
    for k in range(3):
        a=k*n//3;b=(k+1)*n//3;local=m[a:b];nm=sum(local);size=b-a
        row=scalar_summary(s[a:b],local,fs)
        row.update(bin_index=k,raw_interval=[offset+a,offset+b],time_interval_s=[(offset+a)/fs,(offset+b)/fs],
            intervals=size,low_time_s=(size-nm)/fs,moving_time_s=nm/fs,status='COMPUTED_PROVISIONAL' if size else 'EMPTY_TIME_BIN',
            left_censored=bool(size),right_censored=bool(size),continues_from_previous_bin=bool(size and a>0 and m[a]==m[a-1]),
            continues_into_next_bin=bool(size and b<n and m[b-1]==m[b]),start_state=('moving' if m[a] else 'low_speed') if size else None,
            end_state=('moving' if m[b-1] else 'low_speed') if size else None,segmentation_policy='GLOBAL_MASK_SLICE_NO_RESEGMENTATION',method_status='PROVISIONAL')
        out.append(row)
    return out


def repeat_oracle(rows,ts):
    groups=defaultdict(dict)
    for r in rows:groups[tuple(r[k] for k in GROUP)][r['job_id'],r['threshold_mm_s']]=r
    out=dict(available=[],common=[],pairs=[],missing=[],order=[])
    for group,lookup in sorted(groups.items()):
        jobs=sorted({j for j,t in lookup});base=dict(zip(GROUP,group));base['fs']=next(iter(lookup.values()))['fs']
        assert all(r['fs']==base['fs'] for r in lookup.values()), 'MIXED_NATIVE_FS_GROUP'
        for metric in METRICS:
            common=[j for j in jobs if all((j,t) in lookup and lookup[j,t].get(metric) is not None for t in ts)]
            for t in ts:
                present=[j for j in jobs if (j,t) in lookup];available=[j for j in present if lookup[j,t].get(metric) is not None]
                for j in jobs:
                    r=lookup.get((j,t))
                    if r is None or r.get(metric) is None:
                        reason='MISSING_THRESHOLD_ROW' if r is None else r.get(metric+'_status') or r.get('status') or 'NOT_ESTIMABLE_VALUE_MISSING'
                        out['missing'].append(dict(base,job_id=j,threshold_mm_s=t,metric=metric,reason=reason,source_reason=None if r is None else r.get('reason')))
                for kind,selected,key in [('AVAILABLE',available,'available'),('COMMON_ALL_THRESHOLDS',common,'common')]:
                    values=[lookup[j,t][metric] for j in selected];n=len(values)
                    out[key].append(dict(base,metric=metric,threshold_mm_s=t,set_kind=kind,n_expected=len(jobs),n_present=len(present),n=n,n_unique_recordings=n,
                        n_pairs=n*(n-1)//2,recording_ids=selected,excluded_recording_ids=[j for j in jobs if j not in selected],common_recording_ids=common,
                        mean=statistics.mean(values) if n else None,sample_sd=statistics.stdev(values) if n>=2 else None,
                        minimum=min(values) if n else None,maximum=max(values) if n else None,status='COMPUTED_PROVISIONAL' if n>=2 else 'NOT_ESTIMABLE_NO_REPEATS' if n else 'NOT_ESTIMABLE_NO_VALUES',
                        reason=None if n>=2 else 'ONE_ESTIMABLE_RECORDING' if n else 'NO_ESTIMABLE_RECORDINGS',sample_size_unit='UNIQUE_RECORDINGS',method_status='PROVISIONAL'))
                    for ja,jb in combinations(selected,2):
                        va=lookup[ja,t][metric];vb=lookup[jb,t][metric]
                        out['pairs'].append(dict(base,metric=metric,threshold_mm_s=t,set_kind=kind,job_a=ja,job_b=jb,value_a=va,value_b=vb,
                            signed_difference=vb-va,absolute_difference=abs(vb-va),n_unique_recordings_in_group=n,pairs_are_independent_samples=False,status='COMPUTED_PROVISIONAL'))
            for ja,jb in combinations(jobs,2):
                for ta,tb in combinations(ts,2):
                    vals=[lookup.get((j,t),{}).get(metric) for j,t in ((ja,ta),(jb,ta),(ja,tb),(jb,tb))]
                    va,vb,vc,vd=vals;da=None if va is None or vb is None else vb-va;db=None if vc is None or vd is None else vd-vc
                    sa=None if da is None else (da>0)-(da<0);sb=None if db is None else (db>0)-(db<0)
                    status='NOT_ESTIMABLE' if sa is None or sb is None else 'TIE_BOTH' if sa==sb==0 else 'ORDER_PRESERVED' if sa==sb else 'TIE_CHANGED' if not sa or not sb else 'ORDER_REVERSED'
                    inc=ja in common and jb in common;tol=1e-10 if metric=='low_speed_fraction' else 1e-8
                    out['order'].append(dict(base,metric=metric,job_a=ja,job_b=jb,threshold_a_mm_s=ta,threshold_b_mm_s=tb,
                        value_job_a_at_threshold_a=va,value_job_b_at_threshold_a=vb,value_job_a_at_threshold_b=vc,value_job_b_at_threshold_b=vd,
                        difference_a=da,difference_b=db,sign_a=sa,sign_b=sb,numerical_near_zero_a=None if da is None else abs(da)<=tol,
                        numerical_near_zero_b=None if db is None else abs(db)<=tol,in_common_all_thresholds=inc,status=status,
                        reason='MISSING_CANDIDATE_VALUE_OR_THRESHOLD_ROW' if status=='NOT_ESTIMABLE' else None,
                        coverage_status='NOT_ESTIMABLE' if status=='NOT_ESTIMABLE' else 'COMMON_ALL_THRESHOLDS' if inc else 'PAIRWISE_ONLY',
                        interpretation='RELATIVE_VALUE_ORDER_NOT_CAPTURE_CHRONOLOGY',pairs_are_independent_samples=False,method_status='PROVISIONAL'))
    return out


def table_check(report,name,expected,fields):
    actual=load(report/(name+'.json'));a=indexed(actual,fields);e=indexed(expected,fields)
    assert set(a)==set(e), 'TABLE_COVERAGE:'+name
    for k in e:same(a[k],e[k],name+':'+str(k))
    return actual


def primary_check(report,rows,c,upstream):
    b=c['baseline'];ts=b['thresholds_mm_s'];grid=c['phase_primary']['rule_grid'];data=defaultdict(list)
    baselines=load(report/'baseline_summaries.json');baseix=indexed(baselines,('job_id','threshold_mm_s'))
    assert set(baseix)==set(product([r['job_id'] for r in rows],ts)), 'MOTHER_THRESHOLD_COVERAGE'
    for row in rows:
        job=row['job_id'];ctx={k:row.get(k) for k in ('job_id',*GROUP,'fs','raw_indices','interval_indices','source_unit','length_to_mm')}
        if row['status']!='COMPUTED_PROVISIONAL':
            for t in ts:same(baseix[job,t],dict(ctx,threshold_mm_s=t,low_speed_fraction=None,moving_speed_median=None,status=row['status'],reason=row['reason']),'ORIGINAL_UNAVAILABLE')
            data['baseline_summaries'].extend(baseix[job,t] for t in ts)
            data['not_estimable_reasons'].append(dict(ctx,module='all_primary',status=row['status'],reason=row['reason']));continue
        trial=source(report,'trials/'+job);s,fs,lo=cache_axis(trial/'speed.npz',row,c)
        assert sha(trial/'speed.npz')==sha(upstream/'trials'/job/'speed.npz'), 'COPIED_SPEED_BYTES'
        expected_names=[f'T{t:g}_{step}' for t in ts for step in ('raw','after_gap','final','added_by_gap','removed_after_minimum','added_then_removed')]+[f'T{t:g}_min{m:g}_gap{g:g}' for t,m,g in product(ts,grid['minimum_move_s'],grid['merge_low_gap_s'])]
        stored=packed(trial/'masks.npz',len(s),fs,lo,expected_names);finals={};summaries={};graphs=[]
        for t in ts:
            masks=literal_masks(s,fs,t,b['minimum_move_s'],b['merge_low_gap_s']);finals[t]=masks['final'];summaries[t]=scalar_summary(s,masks['final'],fs)
            same(baseix[job,t],dict(ctx,threshold_mm_s=t,**summaries[t],status='COMPUTED_PROVISIONAL',reason=None),'BASELINE')
            data['baseline_summaries'].append(baseix[job,t]);raw,closed,final=(masks[k] for k in ('raw','after_gap','final'))
            added=[v and not u for u,v in zip(raw,closed)];removed=[v and not u for v,u in zip(closed,final)]
            for key,values in [('added_by_gap',added),('removed_after_minimum',removed),('added_then_removed',[a and r for a,r in zip(added,removed)])]:
                same(stored[f'T{t:g}_{key}'],values,'CHANGE_PACKED')
            counts=dict(added_by_gap=sum(added),removed_after_minimum=sum(removed),added_then_removed=sum(a and r for a,r in zip(added,removed)),net_low_count_delta=sum(raw)-sum(final))
            for key,stage in [('raw','RAW_THRESHOLD'),('after_gap','AFTER_GAP_MERGE'),('final','FINAL_AFTER_MINIMUM')]:
                same(stored[f'T{t:g}_{key}'],masks[key],'BASELINE_PACKED')
                data['rule_stages'].append(dict(ctx,threshold_mm_s=t,stage=stage,segments=None,**scalar_summary(s,masks[key],fs),**counts))
            for m,g in product(grid['minimum_move_s'],grid['merge_low_gap_s']):
                alt=literal_masks(s,fs,t,m,g)['final'];same(stored[f'T{t:g}_min{m:g}_gap{g:g}'],alt,'GRID_PACKED')
                su=scalar_summary(s,alt,fs);isbase=m==b['minimum_move_s'] and g==b['merge_low_gap_s']
                data['rule_grid'].append(dict(ctx,threshold_mm_s=t,minimum_move_s=m,merge_low_gap_s=g,stage='FINAL_AFTER_MINIMUM',segments=None,**su,is_baseline=isbase))
                if not isbase:
                    ma=summaries[t]['moving_speed_median'];mb=su['moving_speed_median']
                    data['rule_comparisons'].append(dict(ctx,threshold_mm_s=t,minimum_move_s=m,merge_low_gap_s=g,**scalar_comparison(final,alt,fs,lo),moving_speed_median_difference=None if ma is None or mb is None else mb-ma))
            if summaries[t]['moving_speed_median'] is None:data['not_estimable_reasons'].append(dict(ctx,module='moving_speed_median',threshold_mm_s=t,status='NOT_ESTIMABLE_NO_MOVING_INTERVALS',reason='NO_RETAINED_MOVING_INTERVALS'))
            for width in c['phase_primary']['near_threshold']['relative_half_widths']:
                lower=t*(1-width);upper=t*(1+width);count=sum(lower<=v<=upper for v in s);eq=sum(v==t for v in s)
                data['near_threshold'].append(dict(ctx,threshold_mm_s=t,relative_half_width=width,lower_mm_s=lower,upper_mm_s=upper,intervals=len(s),near_intervals=int(count),equal_threshold_intervals=int(eq),near_fraction=count/len(s),near_time_s=count/fs,equal_threshold_time_s=eq/fs,exposure_s=len(s)/fs,status='COMPUTED_PROVISIONAL',basis='ASSUMED_DIAGNOSTIC_BAND_NOT_MEASUREMENT_UNCERTAINTY'))
        for ta,tb in combinations(ts,2):
            graph=graph_oracle(finals[ta],finals[tb],fs,lo);graphs.append(dict(threshold_a_mm_s=ta,threshold_b_mm_s=tb,**graph))
            ma=summaries[ta]['moving_speed_median'];mb=summaries[tb]['moving_speed_median']
            data['mask_comparisons'].append(dict(ctx,threshold_a_mm_s=ta,threshold_b_mm_s=tb,**scalar_comparison(finals[ta],finals[tb],fs,lo),component_counts=graph['counts'],moving_speed_median_difference=None if ma is None or mb is None else mb-ma))
        same(load(trial/'segment_components.json'),graphs,'SEGMENT_GRAPH')
        data['segment_components_index'].append(dict(ctx,path='trials/'+job+'/segment_components.json',component_count=sum(len(z['components']) for z in graphs)))
    keys={'rule_stages':('job_id','threshold_mm_s','stage'),'rule_grid':('job_id','threshold_mm_s','minimum_move_s','merge_low_gap_s'),
        'rule_comparisons':('job_id','threshold_mm_s','minimum_move_s','merge_low_gap_s'),'near_threshold':('job_id','threshold_mm_s','relative_half_width'),
        'mask_comparisons':('job_id','threshold_a_mm_s','threshold_b_mm_s'),'segment_components_index':('job_id',)}
    for name,fields in keys.items():table_check(report,name,data[name],fields)
    # Reason tables have optional T/filter identifiers: retain multiset projection.
    reason_keys=lambda r:(r['job_id'],r['module'],r.get('threshold_mm_s'),r.get('filter_id'))
    actual_reasons={reason_keys(r):r for r in load(report/'not_estimable_reasons.json')}
    assert len(actual_reasons)==len(data['not_estimable_reasons']), 'REASON_COVERAGE'
    for r in data['not_estimable_reasons']:same(actual_reasons[reason_keys(r)],r,'REASON')
    rep=repeat_oracle(data['baseline_summaries'],ts)
    for key in ('available','common'):table_check(report,'repeatability_'+key,rep[key],(*GROUP,'metric','threshold_mm_s','set_kind'))
    table_check(report,'repeatability_pairs',rep['pairs'],(*GROUP,'metric','threshold_mm_s','set_kind','job_a','job_b'))
    table_check(report,'repeatability_missing',rep['missing'],(*GROUP,'metric','threshold_mm_s','job_id'))
    table_check(report,'recording_order_comparisons',rep['order'],(*GROUP,'metric','job_a','job_b','threshold_a_mm_s','threshold_b_mm_s'))
    orderfacts={}
    for metric in METRICS:
        rr=[r for r in rep['order'] if r['metric']==metric]
        pair=lambda x:(x['job_a'],x['job_b'])
        orderfacts[metric]=dict(setting_comparison_statuses=dict(Counter(r['status'] for r in rr)),
            unique_recording_pairs=len({pair(r) for r in rr}),pairs_with_any_order_reversal=len({pair(r) for r in rr if r['status']=='ORDER_REVERSED'}),
            pairs_with_reversal_away_from_numerical_zero=len({pair(r) for r in rr if r['status']=='ORDER_REVERSED' and not r['numerical_near_zero_a'] and not r['numerical_near_zero_b']}),
            interpretation='DESCRIPTIVE_REUSED_PAIRS_NOT_INDEPENDENT_SAMPLE_SIZE')
    componenttypes=Counter()
    for r in data['mask_comparisons']:componenttypes.update(r['component_counts'])
    final=[r for r in data['rule_stages'] if r['stage']=='FINAL_AFTER_MINIMUM']
    return dict(recordings=len(rows),cache_computable=sum(r['status']=='COMPUTED_PROVISIONAL' for r in rows),original_not_available=sum(r['status']!='COMPUTED_PROVISIONAL' for r in rows),
        not_estimable_rows=len(data['not_estimable_reasons']),phase='primary',threshold_pair_comparisons=len(data['mask_comparisons']),
        comparisons_with_any_state_difference=sum(r['disagreement_intervals']>0 for r in data['mask_comparisons']),moving_state_absent_in_both=sum(r['states']['moving']['status']=='ABSENT_IN_BOTH' for r in data['mask_comparisons']),
        segment_components=sum(r['component_count'] for r in data['segment_components_index']),segment_component_types=dict(componenttypes),order_comparisons=orderfacts,
        recording_threshold_cases_with_gap_additions=sum(r['added_by_gap']>0 for r in final),recording_threshold_cases_with_island_removals=sum(r['removed_after_minimum']>0 for r in final),
        rule_pairs_with_state_difference=sum(r['disagreement_intervals']>0 for r in data['rule_comparisons']))


def distributions_check(report,rows,c):
    distributions=load(report/'speed_distributions.json')
    expected_groups=defaultdict(list)
    for r in rows:
        if r['status']=='COMPUTED_PROVISIONAL':expected_groups[r['task'],r['system'],r['fs']].append(r)
    assert {(d['task'],d['system'],d['fs']) for d in distributions}==set(expected_groups),'DISTRIBUTION_GROUPS'
    assert len(distributions)==len(expected_groups),'DISTRIBUTION_UNIQUE_GROUPS'
    for d in distributions:
        group=expected_groups[d['task'],d['system'],d['fs']];edges=d['edges_mm_s'];counts=[0]*200;size=0;maximum=0.
        assert len(edges)==201 and edges[0]==0 and all(x<y for x,y in zip(edges,edges[1:])),'DISTRIBUTION_EDGES'
        for r in group:
            s,_,_=cache_axis(report/'trials'/r['job_id']/'speed.npz',r,c)
            for v in s:
                k=bisect.bisect_right(edges,float(v))-1
                if k==200 and v==edges[-1]:k=199
                assert 0<=k<200,'DISTRIBUTION_VALUE_RANGE'
                counts[k]+=1
            size+=len(s);maximum=max(maximum,float(max(s)))
        np.testing.assert_allclose(edges,np.expm1(np.linspace(0,np.log1p(maximum if maximum else 1.),201)),rtol=1e-14,atol=1e-14)
        same(d,dict(recording_ids=[r['job_id'] for r in group],counts=counts,interval_count=size,weight='SPEED_INTERVALS_WITHIN_TASK_SYSTEM_NATIVE_FS'),'SPEED_DISTRIBUTION')


def raw_branch(points,residuals,row,indices,settings):
    lo,hi=row['raw_indices'];p=points[lo:hi];r=residuals[lo:hi];fs=row['fs']
    assert p.shape==(hi-lo,3,3) and r.shape==(hi-lo,3), 'RAW_THREE_MARKER_SHAPE'
    assert np.isfinite(p).all() and np.isfinite(r).all() and (r>=0).all(), 'RAW_MAIN_SET_VALIDITY'
    if settings['cutoff_hz']>=fs/2:return None,'FILTER_NOT_SUPPORTED_BY_NATIVE_FS'
    if hi-lo<=settings['padlen']:return None,'FILTER_NOT_SUPPORTED_BY_WINDOW_LENGTH'
    centroid=p[:,indices,:2].mean(axis=1)*row['length_to_mm']
    ba=signal.butter(settings['order'],settings['cutoff_hz'],fs=fs,output='ba')
    filtered=signal.filtfilt(*ba,centroid,axis=0,padtype=settings['padtype'],padlen=settings['padlen'])
    d=np.diff(filtered,axis=0);return np.sqrt(d[:,0]**2+d[:,1]**2)*fs,None


def secondary_check(root,report,rows,c,upstream):
    # Shared reader only; marker labels independently resolved by literal names.
    from performance_motion_sources import point_data
    b=c['baseline'];ts=b['thresholds_mm_s'];bins=[];markers=[];filters=[];reasons=[]
    for row in rows:
        ctx={k:row.get(k) for k in ('job_id',*GROUP,'fs','raw_indices','interval_indices','source_unit','length_to_mm')};job=row['job_id']
        if row['status']!='COMPUTED_PROVISIONAL':reasons.append(dict(ctx,module='all_secondary',status=row['status'],reason=row['reason']));continue
        trial=source(report,'trials/'+job);s,fs,lo=cache_axis(trial/'speed.npz',row,c)
        assert sha(trial/'speed.npz')==sha(upstream/'trials'/job/'speed.npz'), 'COPIED_SPEED_BYTES'
        original={t:literal_masks(s,fs,t,b['minimum_move_s'],b['merge_low_gap_s'])['final'] for t in ts}
        for t in ts:bins.extend(dict(ctx,threshold_mm_s=t,**x) for x in bins_oracle(s,original[t],fs,lo))
        points,residual,meta=point_data(source(root,row['path']))
        assert meta['fs']==fs and meta['source_unit']==row['source_unit'] and meta['length_to_mm']==row['length_to_mm'], 'RAW_METADATA'
        labels=meta['labels']
        # Study reader labels differ by instrument; explicit suffix aliases only.
        ix=[]
        for k in (1,2,3):
            allowed={f'M{k}',f'MOS{k}'} if row['system']=='Vicon' else {f'M{k}'}
            matches=[i for i,x in enumerate(labels) if str(x).split(':')[-1] in allowed]
            assert len(matches)==1, 'AMBIGUOUS_MOUSE_LABEL:'+str(k)
            ix.append(matches[0])
        p=points[:,ix];r=residual[:,ix];del points,residual
        with np.load(trial/'filter_speeds.npz',allow_pickle=False) as z:
            assert float(z['fs'])==fs and int(z['offset'])==lo, 'BRANCH_SPEED_AXIS'
            arrays={key:z[key].copy() for key in z.files if key not in ('fs','offset')}
        wanted_speeds=set();expected_masks={}
        base_raw,reason=raw_branch(p,r,row,[0,1,2],b['filter']);assert base_raw is not None and reason is None, 'BASE_RAW_SUPPORTED'
        np.testing.assert_allclose(base_raw,s,rtol=1e-8,atol=1e-8)
        for pair in ((0,1),(0,2),(1,2)):
            name='marker_'+'_'.join(str(k+1) for k in pair);wanted_speeds.add(name);assert name in arrays, 'MISSING_MARKER_SPEED'
            raw,reason=raw_branch(p,r,row,list(pair),b['filter']);assert raw is not None and reason is None, 'MARKER_RAW_SUPPORTED'
            z=arrays[name];assert z.shape==s.shape and np.isfinite(z).all() and (z>=0).all(), 'MARKER_SPEED_AXIS'
            np.testing.assert_allclose(z,raw,rtol=1e-8,atol=1e-8)
            for t in ts:
                mask=literal_masks(z,fs,t,b['minimum_move_s'],b['merge_low_gap_s'])['final'];expected_masks[name.replace('marker_','markers_')+f'_T{t:g}']=mask
                base=scalar_summary(s,original[t],fs);su=scalar_summary(z,mask,fs);ma=base['moving_speed_median'];mb=su['moving_speed_median']
                markers.append(dict(ctx,threshold_mm_s=t,marker_subset=[k+1 for k in pair],**su,comparison=scalar_comparison(original[t],mask,fs,lo),
                    baseline_moving_speed_median=ma,baseline_low_speed_fraction=base['low_speed_fraction'],moving_speed_median_difference=None if ma is None or mb is None else mb-ma,status='COMPUTED_PROVISIONAL'))
        for branch in c['phase_secondary']['filter_sensitivity']['branches']:
            name=branch['id'];settings={k:v for k,v in branch.items() if k!='id'};raw,reason=raw_branch(p,r,row,[0,1,2],settings)
            if raw is None:
                filters.append(dict(ctx,filter_id=name,status='NOT_SUPPORTED',reason=reason));reasons.append(dict(ctx,module='filter_sensitivity',filter_id=name,status='NOT_SUPPORTED',reason=reason));continue
            wanted_speeds.add(name);assert name in arrays, 'MISSING_FILTER_SPEED';z=arrays[name]
            assert z.shape==s.shape and np.isfinite(z).all() and (z>=0).all(), 'FILTER_SPEED_AXIS'
            np.testing.assert_allclose(z,raw,rtol=1e-8,atol=1e-8)
            for t in ts:
                mask=literal_masks(z,fs,t,b['minimum_move_s'],b['merge_low_gap_s'])['final'];expected_masks[name+f'_T{t:g}']=mask
                base=scalar_summary(s,original[t],fs);su=scalar_summary(z,mask,fs);ma=base['moving_speed_median'];mb=su['moving_speed_median']
                filters.append(dict(ctx,threshold_mm_s=t,filter_id=name,**su,filter_config=settings,padlen_s=settings['padlen']/fs,comparison=scalar_comparison(original[t],mask,fs,lo),
                    baseline_moving_speed_median=ma,baseline_low_speed_fraction=base['low_speed_fraction'],moving_speed_median_difference=None if ma is None or mb is None else mb-ma,status='COMPUTED_PROVISIONAL',reason=None))
        assert set(arrays)==wanted_speeds, 'BRANCH_SPEED_COVERAGE'
        stored=packed(trial/'masks.npz',len(s),fs,lo,expected_masks)
        same(stored,expected_masks,'SECONDARY_PACKED')
    table_check(report,'time_bins',bins,('job_id','threshold_mm_s','bin_index'))
    table_check(report,'marker_sensitivity',markers,('job_id','threshold_mm_s','marker_subset'))
    # unsupported rows omit T, so use a schema-neutral signature.
    def compare_optional(name,expected):
        actual=load(report/(name+'.json'));key=lambda x:(x['job_id'],x.get('filter_id'),x.get('threshold_mm_s'),x.get('module'))
        aa={key(x):x for x in actual};ee={key(x):x for x in expected}
        assert len(aa)==len(actual) and set(aa)==set(ee), 'TABLE_COVERAGE:'+name
        for k in ee:same(aa[k],ee[k],name)
        return actual
    actualfilters=compare_optional('filter_sensitivity',filters);compare_optional('not_estimable_reasons',reasons)
    for r in actualfilters:
        if r['status']=='COMPUTED_PROVISIONAL':
            f=r['filter_config'];expected=signal.butter(f['order'],f['cutoff_hz'],fs=r['fs'],output='sos')
            np.testing.assert_allclose(r['filter_sos'],expected,rtol=1e-14,atol=1e-14)
    return dict(recordings=len(rows),cache_computable=sum(r['status']=='COMPUTED_PROVISIONAL' for r in rows),original_not_available=sum(r['status']!='COMPUTED_PROVISIONAL' for r in rows),
        not_estimable_rows=len(reasons),phase='secondary',filter_statuses=dict(Counter(r['status'] for r in filters)),
        marker_cases_with_state_difference=sum(r['comparison']['disagreement_intervals']>0 for r in markers),filter_cases_with_state_difference=sum(r['comparison']['disagreement_intervals']>0 for r in filters if r['status']=='COMPUTED_PROVISIONAL'))


def presentation(report,run,facts,c):
    from PIL import Image
    stored=load(report/'facts.json');same(stored,facts,'FACTS');same(run['facts'],stored,'RUN_FACTS')
    manifest=load(report/'figure_manifest.json');assert isinstance(manifest,list) and manifest, 'EMPTY_FIGURE_MANIFEST'
    assert len({r['id'] for r in manifest})==len(manifest), 'DUPLICATE_FIGURE_ID'
    html=(report/'REPORT.html').read_text(encoding='utf-8');md=(report/'REPORT.md').read_text(encoding='utf-8')
    for row in manifest:
        assert row['nonblank'] is True, 'FIGURE_FLAG'
        assert source(report,row['source_table']).is_file(), 'FIGURE_SOURCE_TABLE'
        for ext in ('png','svg'):
            name=row[ext];p=source(report,name)
            assert p.parent==report/'figures' and p.suffix=='.'+ext and p.stat().st_size>100, 'FIGURE_PATH'
            assert name in html, 'FIGURE_NOT_LINKED'
            if ext=='png':
                with Image.open(p) as im:assert np.asarray(im).std()>=1, 'BLANK_PNG'
            else:assert '<svg' in p.read_text(encoding='utf-8'), 'INVALID_SVG'
    for link in re.findall(r'\]\(([^)]+)\)',md):
        if '://' not in link and not link.startswith('#'):assert source(report,link).is_file(), 'BROKEN_REPORT_LINK'
    judgement=load(report/'method_judgement.json')
    assert {r['metric'] for r in judgement}==set(METRICS) and len(judgement)==2, 'METHOD_SET'
    for r in judgement:
        assert r['method_status']=='PROVISIONAL' and r['researcher_status_judge'] is None, 'METHOD_ESCALATION'
        assert r['independent_reference_status']=='NOT_ESTABLISHED', 'INDEPENDENT_REFERENCE_CLAIM'


def validate(root,out,args,config):
    root=Path(root);out=Path(out);report=source(root,args.report)
    verify_archive(report,args.report_seal);run=load(report/'run.json');phase=run['phase']
    assert phase in ('primary','secondary') and run['status']=='MOTION_TIME_ROBUSTNESS_'+phase.upper()+'_COMPLETE', 'REPORT_STATUS'
    assert load(report/'analysis_config.json')==config, 'REPORT_CONFIG_CHANGED'
    assert run['method_status']=='PROVISIONAL' and run['researcher_status_judge'] is None and run['estimated_new_score_associations'] is False, 'REPORT_POLICY'
    assert run['ready_for_score_specification'] is False and run['independent_reference_status']=='NOT_ESTABLISHED', 'SCORE_GATE'
    paths=sources(root,config);rows=recording_rows(paths['speed_report'],config)
    same(load(report/'recordings.json'),rows,'MOTHER_SET');assert run['recordings']==len(rows), 'RUN_MOTHER_N'
    refs=load(report/'references.json');assert refs[1:]==config['input_policy']['source_roles'], 'REPORT_UPSTREAM_REFERENCES'
    pre=refs[0];assert pre['role']=='preflight', 'PREFLIGHT_ROLE';prepath=source(root,pre['path']);verify_archive(prepath,pre['seal_sha256'])
    pr=load(prepath/'run.json');assert pr['status']=='PASS_MOTION_TIME_ROBUSTNESS_PREFLIGHT' and pr['config_sha256']==sha(report/'analysis_config.json'), 'PREFLIGHT_CONFIG'
    same(load(prepath/'recordings.json'),rows,'PREFLIGHT_MOTHER_SET')
    before=load(report/'inputs_before.json');assert before==load(report/'inputs_after.json'), 'REPORT_SOURCE_CHANGE'
    inputs_after=unchanged(root,before)
    # Every current trial has exactly the original native cache; no phantom trials.
    expected={r['job_id'] for r in rows if r['status']=='COMPUTED_PROVISIONAL'}
    assert {p.name for p in (report/'trials').iterdir()}==expected, 'TRIAL_DIRECTORY_COVERAGE'
    facts=primary_check(report,rows,config,paths['speed_report']) if phase=='primary' else secondary_check(root,report,rows,config,paths['speed_report'])
    if phase=='primary':distributions_check(report,rows,config)
    presentation(report,run,facts,config)
    for name,n in run['counts'].items():assert len(load(report/(name+'.json')))==n, 'RUN_TABLE_COUNT:'+name
    unchanged(root,before);sources(root,config);verify_archive(prepath,pre['seal_sha256']);verify_archive(report,args.report_seal)
    checks=[dict(name=name,passed=True) for name in ('fixed_seals_and_links','mother_set_and_unavailable_reasons','native_cache_axes_and_units','literal_masks_all_settings',
        'scalar_candidate_summaries_and_comparisons','full_segment_overlap_graph' if phase=='primary' else 'raw_BA_centroid_branch_crosscheck',
        'statistics_repeatability_and_order' if phase=='primary' else 'global_mask_three_bins','figures_and_report_links','source_snapshots_before_after','report_postcheck_seal')]
    dump(out/'checks.json',checks);dump(out/'inputs_after.json',inputs_after)
    return dict(status='PASS_MOTION_TIME_ROBUSTNESS_POSTSEAL',phase=phase,report=args.report,report_seal_sha256=args.report_seal,
        checks=len(checks),recordings=len(rows),method_status='PROVISIONAL',researcher_status_judge=None,estimated_new_score_associations=False,
        independent_reference_status='NOT_ESTABLISHED',ready_for_score_specification=False,
        independence_limits='Shared immutable IO and C3D decoder; scalar rules/statistics/per-interval graph labels and BA centroid filtering are separate implementations. Engineering tolerances do not certify physical validity.')


def delivery(root,out,args,c):
    root=Path(root);out=Path(out);refs=[];runs={}
    for role in ('primary','secondary','primary_validation','secondary_validation'):
        name=getattr(args,role);digest=getattr(args,role+'_seal');assert name and digest, 'DELIVERY_ARGUMENT'
        p=source(root,name);verify_archive(p,digest);r=load(p/'run.json');runs[role]=r
        expected='PASS_MOTION_TIME_ROBUSTNESS_POSTSEAL' if role.endswith('_validation') else 'MOTION_TIME_ROBUSTNESS_'+role.upper()+'_COMPLETE'
        assert r['status']==expected and r['method_status']=='PROVISIONAL' and r['estimated_new_score_associations'] is False, 'DELIVERY_STATUS'
        if not role.endswith('_validation'):
            assert load(p/'analysis_config.json')==c and r['researcher_status_judge'] is None and r['ready_for_score_specification'] is False, 'DELIVERY_POLICY'
        refs.append(dict(role=role,path=name,seal_sha256=digest))
    for phase in ('primary','secondary'):
        v=runs[phase+'_validation'];assert v['phase']==phase and v['report']==getattr(args,phase) and v['report_seal_sha256']==getattr(args,phase+'_seal'), 'DELIVERY_VALIDATION_LINK'
        checks=load(source(root,getattr(args,phase+'_validation'))/'checks.json');assert checks and all(r['passed'] is True for r in checks), 'DELIVERY_CHECKS'
    assert runs['primary']['recordings']==runs['secondary']['recordings'], 'DELIVERY_MOTHER_COUNTS'
    sources(root,c);dump(out/'references.json',refs)
    lines=['# 既有資料動作時間結構穩健性診斷交付','',
        '兩階段報告及封存後獨立重算通過工程核對。兩項方法仍為 PROVISIONAL，研究者 status.judge 留白。八項 Score 關聯均為未評估；本輪沒有計算新的 Score 關聯。','']
    import os
    for ref in refs:
        filename='run.json' if ref['role'].endswith('_validation') else 'REPORT.md'
        relative=Path(os.path.relpath(source(root,ref['path'])/filename,out)).as_posix()
        lines.append(f"- [{ref['role']}]({relative})；seal `{ref['seal_sha256']}`")
    lines += ['', '1. 未確認可作精確靜止、速度或邊界真值的獨立參考；既有資料只支持同錄製操作設定間的重算比較。',
        '2. 低速比例與移動段速度中位數可按既定規則計算；本交付不將可計算或設定穩定宣告為可靠的物理量測。無移動區間時速度中位數保留 null。',
        '3. 工程核對與參考不足分開。各設定差異、不可估原因及原不可估錄製均保留在報告表格，不能全部稱為程式或方法失敗。',
        '4. 六個門檻與片段規則全部保留為暫定操作假設；沒有因穩定、Score 或 p 值選擇主要門檻，沒有新的獨立門檻支持。',
        '5. 重算直接適用於封存的既有錄製與其處理配置；只能證明該資料內的計算及設定依賴，沒有補上舊錄製的物理真值。',
        '6. 尚未具備自動開啟下一階段 Score 規格的條件；研究用途與可接受差異須由研究者判定，方法通過狀態不得由工程通過代填。',
        '', '完整結果、PNG／SVG、時序示例、錄製表、版本與重播命令見上述報告；封存後驗證 checks.json 區分實作一致性與研究適用性。']
    write(out/'ANSWER.md','\n'.join(lines)+'\n')
    return dict(status='PASS_MOTION_TIME_ROBUSTNESS_DELIVERY_PROVISIONAL',recordings=runs['primary']['recordings'],method_status='PROVISIONAL',researcher_status_judge=None,
        independent_reference_status='NOT_ESTABLISHED',estimated_new_score_associations=False,score_association_status='NOT_ASSESSED_THRESHOLD_UNVALIDATED',ready_for_score_specification=False)
