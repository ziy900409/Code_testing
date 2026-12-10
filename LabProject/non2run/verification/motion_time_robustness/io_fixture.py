"""Synthetic C3D and fixed-seal cache fixture; never a source of physical truth."""
import copy
from pathlib import Path
import sys
import numpy as np
import ezc3d

UNIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,sha,seal,new_archive
from motion_time_structure import marker_speed,summarize
from motion_time_robustness_io import EXPECTED
from performance_motion_sources import point_data


def build(root,config,duplicate_consumed=False):
    root=Path(root);(root/'raw').mkdir();c=copy.deepcopy(config);made={}
    speed=new_archive(root,root/'6.Reproducibility/synthetic_speed');rows=[];all_summaries=[]
    for i,velocity in enumerate((.5,7.5,60.,7.5,0.)):
        task='LargeFlick' if i<3 else 'GridShot' if i==3 else 'SmallFlick'
        fs=100.;seconds=c['baseline']['tasks_seconds'][task];lo=13;n=int(fs*seconds)
        t=np.arange(n+lo+11)/fs
        points=np.array([[0,0,0],[30,0,2],[0,20,1.]])[None]+t[:,None,None]*np.array([velocity,0,0])
        invalid=i==4
        if invalid:points[lo+10,1,0]=np.nan
        cc=ezc3d.c3d();cc['parameters']['POINT']['RATE']['value']=[fs]
        cc['parameters']['POINT']['LABELS']['value']=['M1','M2','M3'];cc['parameters']['POINT']['UNITS']['value']=['mm']
        cc['data']['points']=np.concatenate((points.transpose(2,1,0),np.ones((1,3,len(points)))),axis=0)
        path=root/'raw'/f'synthetic_{i}.c3d';cc.write(str(path))
        row=dict(job_id=f'synthetic_{i}',subject='synthetic_person',task=task,condition='B',system='Vicon',fs=fs,
            path=path.relative_to(root).as_posix(),sha256=sha(path),source_unit='mm',length_to_mm=1.,
            start_1based=lo+1,analysis_seconds=seconds,raw_indices=[lo,lo+n],interval_indices=[lo,lo+n-1],
            exposure_s=(n-1)/fs,unsampled_tail_s=1/fs,
            status='NOT_AVAILABLE' if invalid else 'COMPUTED_PROVISIONAL',reason='SYNTHETIC_MISSING_MOUSE' if invalid else None)
        rows.append(row)
        if invalid:continue
        # Cache the coordinates actually stored by the float32 C3D writer.
        # Comparing unquantized doubles with stored C3D is not a replay test.
        stored_points,stored_residual,_=point_data(path)
        r=marker_speed(stored_points,stored_residual,fs,lo+1,seconds,1,c['baseline'])
        folder=speed/'trials'/row['job_id'];folder.mkdir(parents=True)
        np.savez_compressed(folder/'speed.npz',speed_mm_s=r['speed'],centroid_xy_mm=r['centroid_xy_mm'],raw_indices=r['raw_indices'],interval_indices=r['interval_indices'],fs=fs,filter_sos=r['filter_sos'])
        summaries=[summarize(r['speed'],fs,th,c['baseline'],lo) for th in c['baseline']['thresholds_mm_s']]
        dump(folder/'segments.json',summaries)
        all_summaries.extend(dict(job_id=row['job_id'],threshold_mm_s=z['threshold_mm_s'],**{m:z[m] for m in ('low_speed_fraction','moving_speed_median')}) for z in summaries)
    dump(speed/'recordings.json',rows);dump(speed/'threshold_sensitivity.json',all_summaries)
    dump(speed/'run.json',dict(status=EXPECTED['speed_report'],estimated_new_score_associations=False));h=seal(speed)
    made['speed_report']=dict(role='speed_report',path=speed.relative_to(root).as_posix(),seal_sha256=h)
    sv=new_archive(root,root/'6.Reproducibility/synthetic_speed_validation')
    dump(sv/'checks.json',[dict(passed=True)]);dump(sv/'run.json',dict(status=EXPECTED['speed_validation'],report=made['speed_report']['path'],report_seal_sha256=h));h=seal(sv)
    made['speed_validation']=dict(role='speed_validation',path=sv.relative_to(root).as_posix(),seal_sha256=h)
    old=new_archive(root,root/'6.Reproducibility/synthetic_old_audit');dump(old/'run.json',dict(status=EXPECTED['audit']));oh=seal(old)
    ov=new_archive(root,root/'6.Reproducibility/synthetic_old_validation');dump(ov/'run.json',dict(status=EXPECTED['audit_validation'],report=old.relative_to(root).as_posix(),report_seal_sha256=oh));ovh=seal(ov)
    audit=new_archive(root,root/'6.Reproducibility/synthetic_audit')
    references=[dict(made['speed_report'],role='motion_only_feasibility'),dict(made['speed_validation'],role='postseal_independent_validation'),
        dict(made['speed_validation'],role='validation'),dict(role='validation',path=ov.relative_to(root).as_posix(),seal_sha256=ovh)]
    if duplicate_consumed:references.append(dict(made['speed_report'],role='motion_only_feasibility'))
    dump(audit/'references.json',references)
    dump(audit/'packaging_reuse.json',dict(numeric_report=dict(path=old.relative_to(root).as_posix(),seal_sha256=oh),numeric_validation=dict(path=ov.relative_to(root).as_posix(),seal_sha256=ovh)))
    dump(audit/'run.json',dict(status=EXPECTED['audit']));h=seal(audit);made['audit']=dict(role='audit',path=audit.relative_to(root).as_posix(),seal_sha256=h)
    av=new_archive(root,root/'6.Reproducibility/synthetic_audit_validation');dump(av/'run.json',dict(status=EXPECTED['audit_validation'],report=made['audit']['path'],report_seal_sha256=h));h=seal(av)
    made['audit_validation']=dict(role='audit_validation',path=av.relative_to(root).as_posix(),seal_sha256=h)
    delivery=new_archive(root,root/'6.Reproducibility/synthetic_delivery');dump(delivery/'references.json',[dict(made['audit'],role='reference_feasibility_audit'),dict(made['audit_validation'],role='postseal_validation')])
    dump(delivery/'run.json',dict(status=EXPECTED['delivery']));h=seal(delivery);made['delivery']=dict(role='delivery',path=delivery.relative_to(root).as_posix(),seal_sha256=h)
    c['input_policy']['source_roles']=[made[k] for k in EXPECTED]
    return c,rows
