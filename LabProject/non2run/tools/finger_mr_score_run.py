"""Corrected M–R analysis in new research archives; historical I–M bytes stay immutable."""
import argparse
import gc
import importlib.util
import math
from pathlib import Path
import traceback

import ezc3d
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter,filtfilt

from finger_mr_angle import ROLES,NATIVE,FILTER,locate_four,window_four,analyse_four
from finger_mr_cohort import cohort_sets
from finger_angle_score import pair_records
from finger_angle_score_run import dump_channel_metadata
from finger_angle_statistics import fit_association,secondary_conditions
from reproduction_io import UNIT,ReproductionError,load,new_archive,provenance,seal,sha,snapshot,source,verify_archive
from reproduction_synthetic import jsonable
from timing import SampleAxis,interval

VERIFY=UNIT/'verification/finger_mr_score'


def save(path,value):dump_channel_metadata(path,jsonable(value))


def reference(root,path,expected=None):
    verify_archive(path,expected)
    return dict(path=path.relative_to(root).as_posix(),seal_sha256=sha(path/'FINAL_HASHES.json'))


def check_sources(root,records):
    for name,value in records.items():
        if snapshot(source(root,name))!=value:raise ReproductionError('IMMUTABLE_SOURCE_CHANGED')


def preflight(root,out):
    prior=root/'6.Reproducibility/finger_angle_score_acceptance_20261202_02'
    old_guards=load(UNIT/'verification/finger_angle_score_execution/GUARDS.json')
    prior_ref=next(r for r in old_guards['new_study_archives'] if r['path']==prior.relative_to(root).as_posix())
    reference(root,prior,prior_ref['seal_sha256'])
    state=load(prior/'run.json');check_sources(root,state['source_snapshots'])
    original=load(prior/'pairs.json')
    # Only reuse formally paired source/score keys. Never inherit I–M validity or marker indices.
    paired=pair_records([r['score'] for r in original],[r['motion'] for r in original])
    extras={r['motion']['job_id']:r for r in original}
    cases=[];qc=[];cache=out/'windows';cache.mkdir()
    for n,pair in enumerate(paired,1):
        j,s=pair['motion'],pair['score'];old=extras[j['job_id']]
        record=dict(motion=j,score=s,status='PREFLIGHT_FAILED',definition='M-R',
            Motion_File=old.get('Motion_File'),motion_ledger=old.get('motion_ledger',[]),
            original_recording_filename=old.get('original_recording_filename',Path(j['path']).name),
            window_basis=old.get('window_basis','Established start-1 and 20-second task window'),
            score_window_evidence='Same source/task/product/capture key; workbook has no independent scoring timestamp.')
        quality=dict(trial=j['job_id'],source_sha256=j['sha256'],roles=[])
        try:
            path=source(root,j['path'])
            if sha(path)!=j['sha256']:raise ReproductionError('MOTION_HASH_CHANGED')
            c=ezc3d.c3d(str(path));labels=list(c['parameters']['POINT']['LABELS']['value'])
            ids=locate_four(labels,j['system']);fs=float(c['header']['points']['frame_rate'])
            if (fs!=j['fs'] or fs!=float(c['parameters']['POINT']['RATE']['value'][0]) or
                list(c['parameters']['POINT']['UNITS']['value'])!=[j['unit']]):
                raise ReproductionError('SOURCE_CLOCK_OR_UNIT_CHANGED')
            count=c['data']['points'].shape[2]
            points=c['data']['points'][:3,ids,:].transpose(2,1,0).copy()
            residuals=c['data']['meta_points']['residuals'][0,ids,:].T.copy();del c
            lo,hi=interval(SampleAxis(fs,count),(j['start_1based']-1)/fs,(j['start_1based']-1)/fs+20)
            if [lo,hi]!=j['raw_indices']:raise ReproductionError('ESTABLISHED_WINDOW_MISMATCH')
            bad=~np.isfinite(points[lo:hi]).all(axis=2)|~np.isfinite(residuals[lo:hi])|(residuals[lo:hi]<0)
            quality.update(raw_indices=[lo,hi],roles=[dict(role=role,label=labels[i],marker_index=i,
                invalid_raw_indices=(np.flatnonzero(bad[:,k])+lo).tolist()) for k,(role,i) in enumerate(zip(ROLES,ids))])
            w=window_four(points,residuals,fs,j['start_1based'],ROLES,[j['sha256']]*4,j['sha256'],np.repeat(np.arange(count)[:,None],4,axis=1))
            target=cache/(j['job_id']+'.npz')
            np.savez_compressed(target,raw=w['raw'],residuals=w['residuals'],times=w['times'])
            record.update(status='READY',finger_indices=ids,finger_labels=[labels[i] for i in ids],
                cache=target.relative_to(out).as_posix(),cache_sha256=sha(target),raw_indices=[lo,hi],fs=fs)
            quality['status']='VALID'
        except Exception as exc:
            record.update(reason=getattr(exc,'code','MR_SOURCE_PREFLIGHT_EXCEPTION'),detail=traceback.format_exc())
            quality.update(status='INVALID',reason=record['reason'])
        cases.append(record);qc.append(quality);gc.collect()
        if n%24==0:print('MR_SOURCE_PREFLIGHT_CHECKPOINT',flush=True)
    check_sources(root,state['source_snapshots'])
    save(out/'pairs.json',cases);save(out/'four_marker_qc.json',qc)
    save(out/'run.json',dict(status='MR_SOURCE_PREFLIGHT_WITH_EXPLICIT_VALIDITY',definition='M-R',roles=ROLES,native=NATIVE,
        prior_pairing=prior_ref,source_snapshots=state['source_snapshots'],source_snapshots_after=state['source_snapshots'],
        provenance=provenance(),spec_sha256=sha(VERIFY/'SPEC.md'),filter=FILTER,seconds=20,angles_computed=False))


def calculate(pair,preflight,out,heading):
    j,s=pair['motion'],pair['score'];cache=preflight/pair['cache']
    if sha(cache)!=pair['cache_sha256']:raise ReproductionError('RAW_CACHE_CHANGED')
    with np.load(cache) as data:
        w=dict(raw=data['raw'].copy(),residuals=data['residuals'].copy(),times=data['times'].copy(),
               fs=pair['fs'],seconds=20,roles=list(ROLES),raw_indices=pair['raw_indices'],source_sha256=j['sha256'])
    r=analyse_four(w,FILTER)
    h=heading.get(j['job_id']);heading_ok=(h is not None and h['lineage']['sha256']==j['sha256'] and h['raw_indices']==j['raw_indices'])
    metric=dict(subject=j['subject'],system=j['system'],condition=j['condition'],task='SmallFlick',trial=j['job_id'],
        definition='M-R',roles=list(ROLES),mean_angle=r['mean_angle'],sd_angle=r['sd_angle'],angle_unit='degree',
        Score=s['Score'],accuracy=s['accuracy'],hitcount=s['hitcount'],score_status=s['score_status'],
        score_trial=s['score_trial'],capture_trial=j['capture_trial'],staging_trial=j['staging_trial'],
        Motion_File=pair['Motion_File'],original_recording_filename=pair['original_recording_filename'],
        raw_indices=pair['raw_indices'],n_samples=len(r['angles']),source=dict(path=j['path'],sha256=j['sha256'],
          labels=pair['finger_labels'],marker_indices=pair['finger_indices'],fs=pair['fs'],unit=j['unit']),score_source=s,
        heading_area=h['heading_area'] if heading_ok else None,heading_status='EXACT_SOURCE_WINDOW' if heading_ok else 'UNRESOLVED',
        heading_filled=h['filled'] if heading_ok else None)
    folder=out/j['job_id'];folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'signal.npz',raw=w['raw'],residuals=w['residuals'],times=w['times'],filtered=r['filtered'],
        u=r['u'],v=r['v'],angles=r['angles'],sos=r['sos'])
    save(folder/'metric.json',metric)
    return metric


def independent_trial(root,pair,folder):
    j=pair['motion'];path=source(root,j['path'])
    if sha(path)!=j['sha256']:raise ReproductionError('ORACLE_SOURCE_DRIFT')
    c=ezc3d.c3d(str(path));labels=list(c['parameters']['POINT']['LABELS']['value'])
    ids=[]
    for canonical,native in zip(('R.M.Finger1','R.M.Finger2','R.R.Finger1','R.R.Finger2'),('RMD1','RMD2','RRG1','RRG2')):
        allowed={canonical,native} if j['system']=='Vicon' else {canonical}
        found=[i for i,name in enumerate(labels) if name.split(':')[-1] in allowed]
        if len(found)!=1:raise ReproductionError('ORACLE_MR_MARKER_AMBIGUOUS')
        ids.append(found[0])
    lo=int(j['start_1based'])-1;fs=float(c['parameters']['POINT']['RATE']['value'][0]);hi=lo+int(20*fs)
    if [lo,hi]!=j['raw_indices'] or hi>c['data']['points'].shape[2]:raise ReproductionError('ORACLE_WINDOW_MISMATCH')
    raw=np.stack([c['data']['points'][:3,i,lo:hi].T for i in ids],axis=1)
    residual=np.stack([c['data']['meta_points']['residuals'][0,i,lo:hi] for i in ids],axis=1);del c
    b,a=butter(2,10/.802,fs=fs,btype='lowpass');filtered=filtfilt(b,a,raw,axis=0,padtype='odd',padlen=9)
    angles=[]
    for frame in filtered:
        u=frame[1]-frame[0];v=frame[3]-frame[2]
        cross=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
        angles.append(math.degrees(math.atan2(math.sqrt(sum(x*x for x in cross)),sum(x*y for x,y in zip(u,v)))))
    angles=np.asarray(angles)
    with np.load(folder/'signal.npz') as data:
        np.testing.assert_array_equal(raw,data['raw']);np.testing.assert_array_equal(residual,data['residuals'])
        np.testing.assert_allclose(filtered,data['filtered'],atol=1e-8,rtol=1e-9)
        np.testing.assert_allclose(angles,data['angles'],atol=1e-6,rtol=1e-9)
        error=float(np.max(abs(angles-data['angles'])))
    metric=load(folder/'metric.json')
    np.testing.assert_allclose([angles.mean(),angles.std(ddof=0)],[metric['mean_angle'],metric['sd_angle']],atol=1e-6)
    return dict(trial=j['job_id'],passed=True,source_sha256=sha(path),raw_indices=[lo,hi],marker_indices=ids,
                max_angle_error=error,oracle='Independent C3D stack + BA filtfilt + scalar cross/dot atan2')


def execute(root,preflight,out):
    pref=reference(root,preflight);state=load(preflight/'run.json');pairs=load(preflight/'pairs.json')
    acceptance=load(VERIFY/'ACCEPTANCE.json')
    if not acceptance['all_discriminated']:raise ReproductionError('NEW_MR_ACCEPTANCE_NOT_PASSED')
    for name,value in acceptance['sources'].items():
        if sha(UNIT/name)!=value:raise ReproductionError('ACCEPTED_MR_SOURCE_CHANGED')
    if sha(VERIFY/'SPEC.md')!=state['spec_sha256']:raise ReproductionError('MR_SPEC_CHANGED_AFTER_PREFLIGHT')
    check_sources(root,state['source_snapshots'])
    heading_path=root/'6.Reproducibility/heading_analysis_20261201_01';head_ref=reference(root,heading_path)
    heading={r['trial']:r for r in load(heading_path/'trials.json') if r['task']=='SmallFlick'}
    reps=[]
    for system in ('Vicon','Cortex'):
        candidates=sorted((r for r in pairs if r['motion']['system']==system),key=lambda r:r['motion']['path'])
        if not candidates or candidates[0]['status']!='READY':raise ReproductionError('FIXED_MR_REPRESENTATIVE_NOT_READY')
        reps.append(candidates[0])
    save(out/'selection.json',dict(rule='First paired motion path per instrument; no outcome or quality replacement.',trials=[r['motion']['job_id'] for r in reps]))
    single=out/'single';single.mkdir();single_checks=[]
    for pair in reps:
        calculate(pair,preflight,single,heading);single_checks.append(independent_trial(root,pair,single/pair['motion']['job_id']))
    save(out/'single_independent.json',single_checks);print('MR_REPRESENTATIVES_INDEPENDENTLY_ACCEPTED',flush=True)
    batch=out/'batch';batch.mkdir();metrics=[];checks=[];failures=[];replay=[]
    representative_ids={r['motion']['job_id'] for r in reps}
    for n,pair in enumerate(pairs,1):
        j=pair['motion']
        if pair['status']!='READY':
            failures.append(dict(trial=j['job_id'],subject=j['subject'],condition=j['condition'],reason=pair['reason']));continue
        try:
            m=calculate(pair,preflight,batch,heading)
            check=independent_trial(root,pair,batch/j['job_id']);checks.append(check);metrics.append(m)
            if j['job_id'] in representative_ids:
                a=single/j['job_id'];b=batch/j['job_id']
                if (a/'metric.json').read_bytes()!=(b/'metric.json').read_bytes():raise ReproductionError('SINGLE_BATCH_METRIC_DIFFERS')
                with np.load(a/'signal.npz') as x,np.load(b/'signal.npz') as y:
                    for field in x.files:np.testing.assert_array_equal(x[field],y[field])
                replay.append(dict(trial=j['job_id'],all_arrays_and_metric_bytes_equal=True))
        except Exception as exc:
            failures.append(dict(trial=j['job_id'],subject=j['subject'],condition=j['condition'],reason=getattr(exc,'code','MR_TRIAL_EXCEPTION'),detail=traceback.format_exc()))
        gc.collect()
        if n%24==0:print('MR_BATCH_CHECKPOINT',flush=True)
    selected=[dict(trial=r['motion']['job_id'],subject=r['motion']['subject'],condition=r['motion']['condition'],
                   Score=r['score']['Score'],score_status=r['score']['score_status']) for r in pairs]
    sets=cohort_sets(metrics,selected);table=sets['table'];models={};condition={}
    if len(sets['included_subjects'])>=3:
        models['primary']=fit_association(table,'Score');models['condition_adjusted']=fit_association(table,'Score',True)
        for endpoint in ('accuracy','hitcount','heading_area'):
            r=fit_association(table,endpoint)
            if r['status'] in ('SUCCESS','BOUNDARY'):
                c=r['coefficients']['theta_W'];z=stats.norm.ppf(1-.05/6)
                r.update(p_bonf3=min(1.,3*c['p']),ci_family3=[c['estimate']-z*c['se'],c['estimate']+z*c['se']])
            models[endpoint]=r
        try:condition=secondary_conditions(table)
        except Exception as exc:condition=dict(status='FAILED',reason=getattr(exc,'code','CONDITION_STATISTIC_EXCEPTION'),detail=traceback.format_exc())
    else:models['primary']=dict(status='BLOCKED',reason='INSUFFICIENT_COMPLETE_SUBJECTS',coefficients={})
    for name,value in [('trial_metrics',metrics),('subject_condition',table),('models',models),('condition_statistics',condition),
        ('failures',failures),('independent_trials',checks),('single_batch_replay',replay),('cohort_sets',sets),
        ('excluded_subjects',sets['excluded_subjects']),('subject_audit',sets['subject_audit']),('score_rejections',sets['score_rejections'])]:
        save(out/(name+'.json'),value)
    pd.json_normalize(metrics).to_csv(out/'trial_metrics.csv',encoding='utf-8-sig',index=False)
    pd.DataFrame(table).to_csv(out/'subject_condition.csv',encoding='utf-8-sig',index=False)
    pd.DataFrame(sets['subject_audit']).to_csv(out/'subject_audit.csv',encoding='utf-8-sig',index=False)
    save(out/'heading_join.json',[dict(trial=r['trial'],status=r['heading_status'],filled=r['heading_filled'],
        lineage=heading[r['trial']]['lineage'] if r['trial'] in heading else None,prior_archive=head_ref) for r in metrics])
    check_sources(root,state['source_snapshots']);reference(root,preflight,pref['seal_sha256']);reference(root,heading_path,head_ref['seal_sha256'])
    old_analysis=root/'6.Reproducibility/finger_angle_score_analysis_20261202_02'
    old_report=root/'6.Reproducibility/finger_angle_score_report_20261202_01'
    save(out/'run.json',dict(definition='M-R',roles=ROLES,native=NATIVE,status='COMPUTED_WITH_EXPLICIT_INCLUSION_AND_MODEL_STATES',
        preflight=pref,heading=head_ref,provenance=provenance(),spec_sha256=sha(VERIFY/'SPEC.md'),
        acceptance_sha256=sha(VERIFY/'ACCEPTANCE.json'),source_snapshots=state['source_snapshots'],
        source_snapshots_after=state['source_snapshots'],selected_trials=[r['trial'] for r in selected],
        selected_subjects=sorted({r['subject'] for r in selected}),angle_success_trials=[r['trial'] for r in metrics],
        included_trials=sets['included_trials'],included_subjects=sets['included_subjects'],
        models={n:r['status'] for n,r in models.items()},filter=FILTER,seconds=20,angle_summary='time mean; time SD ddof0 secondary',
        emg_qc_reference=reference(root,old_analysis),mvc_reference=reference(root,old_report),
        emg_status='Reuse immutable same-source storage QC; electrode/preprocessing/clock/MVC formal gates unresolved.',
        method_judge='PROVISIONAL_NOT_PROMOTED',causal_claim=False))
    print('MR_STATISTICS_AND_COHORT_ACCOUNTING_SAVED',flush=True)


def verify_statistics(root,stage,out):
    # Reuse the accepted independent numerical verifier against a NEW archive.
    path=UNIT/'verification/finger_angle_score_execution/independent_real.py'
    spec=importlib.util.spec_from_file_location('accepted_independent_statistics',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.verify(root,stage,out)
    save(out/'mr_scope.json',dict(definition='M-R',reused_statistical_oracle_sha256=sha(path),
        changed_kinematics_oracle='New MR C3D/BA/scalar checks in analysis independent_trials; old evidence not overwritten.'))


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('action',choices=('preflight','run','verify'))
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preflight',type=Path);p.add_argument('--stage',type=Path);p.add_argument('--prior-attempt',type=Path)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        if a.prior_attempt:
            prior=source(root,str(a.prior_attempt.absolute().relative_to(root)))
            save(out/'prior_attempt.json',dict(path=prior.relative_to(root).as_posix(),files={p.relative_to(prior).as_posix():sha(p) for p in prior.rglob('*') if p.is_file()}))
        if a.action=='preflight':preflight(root,out)
        elif a.action=='run':execute(root,source(root,str(a.preflight.absolute().relative_to(root))),out)
        else:verify_statistics(root,source(root,str(a.stage.absolute().relative_to(root))),out)
        seal(out);print('MR_STAGE_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_MR_STAGE');return 1


if __name__=='__main__':raise SystemExit(main())
