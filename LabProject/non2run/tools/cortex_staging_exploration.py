"""Pure explicit worksheet identity and trial-policy integration."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import PureWindowsPath

from asymmetry_exploration import canonical_task, positive_trial
from reproduction_io import ReproductionError


def build_staging_jobs(rows, cohort_jobs, score_subjects, prior_mapping):
    by_name=defaultdict(list)
    for j in cohort_jobs:
        if j['system']!='Cortex':continue
        motions=[s for s in j['sources'] if s['role']=='motion']
        if len(motions)!=1:raise ReproductionError('NONUNIQUE_COHORT_MOTION')
        by_name[PureWindowsPath(motions[0]['path']).name.casefold()].append(j)
    cortex=[];ignored=[];owners=defaultdict(set)
    for row in rows:
        f={k:v['value'] for k,v in row['cells'].items()}
        if row['sheet'] not in score_subjects:
            ignored.append(dict(row=row,reason='WORKSHEET_NOT_IN_SCORE_COHORT'));continue
        if f.get('Task') not in ('GridShot','LargeFlick','SmallFlick','SmallTrack'):
            ignored.append(dict(row=row,reason='NON_TASK_ROW'));continue
        hits=by_name.get(PureWindowsPath(str(f.get('Motion_File_C3D',''))).name.casefold(),[])
        if not hits:
            ignored.append(dict(row=row,reason='STAGING_SOURCE_ABSENT_FROM_CURRENT_COHORT'));continue
        if len(hits)!=1:raise ReproductionError('STAGING_RECORDING_NONUNIQUE')
        old=hits[0];motion=next(s for s in old['sources'] if s['role']=='motion')
        if old['task']!=canonical_task(f['Task']) or old['condition']!=f['Mouse']:
            raise ReproductionError('STAGING_TASK_PRODUCT_SOURCE_CONFLICT')
        start=f.get('start')
        if isinstance(start,bool) or not isinstance(start,(int,float)) or start<1 or int(start)!=start:
            raise ReproductionError('INVALID_STAGING_START')
        owners[row['sheet']].add(old['source_identity'])
        cortex.append(dict(job_id=old['job_id'],subject=old['source_identity'],system='Cortex',
            task=old['task'],condition=old['condition'],capture_trial=positive_trial(old['capture_trial']),
            staging_trial=positive_trial(f['Trial']),path=motion['path'],sha256=motion['sha256'],
            start_1based=int(start),score_subject=row['sheet'],staging_evidence=deepcopy(row),
            staging_links=[dict(worksheet=row['sheet'],excel_row=row['excel_row'],
                motion_filename=f['Motion_File_C3D'],emg_filename=f.get('EMG_File'),
                start_frame=start,trial=f['Trial'])]))
    mapping=dict(prior_mapping)
    if any(len(ids)!=1 for ids in owners.values()):raise ReproductionError('WORKSHEET_CROSSES_SOURCE_IDENTITIES')
    for sheet,ids in owners.items():mapping[sheet]=next(iter(ids))
    if len(set(mapping.values()))!=len(mapping):raise ReproductionError('SOURCE_IDENTITY_SHARED_BY_WORKSHEETS')
    cortex_ids=[j['job_id'] for j in cortex]
    keys=[(j['score_subject'],j['task'],j['condition'],j['staging_trial']) for j in cortex]
    if len(set(cortex_ids))!=len(cortex_ids) or len(set(keys))!=len(keys):
        raise ReproductionError('DUPLICATE_STAGING_RECORDING_OR_KEY')
    vicon=[]
    for old in cohort_jobs:
        if old['system']!='Vicon':continue
        motion=[s for s in old['sources'] if s['role']=='motion']
        if len(motion)!=1:raise ReproductionError('NONUNIQUE_COHORT_MOTION')
        vicon.append(dict(job_id=old['job_id'],subject=old['source_identity'],system='Vicon',
            task=old['task'],condition=old['condition'],capture_trial=positive_trial(old['capture_trial']),
            staging_trial=None,path=motion[0]['path'],sha256=motion[0]['sha256'],start_1based=1,staging_links=[]))
    return vicon+cortex,mapping,ignored


def pair_staging_scores(scores,jobs,policy):
    if policy not in ('capture','staging'):raise ReproductionError('UNRESOLVED_TRIAL_POLICY')
    def job_trial(j):
        # GridShot's unique task uses the explicit stage row even for a re-recorded file.
        return j['staging_trial'] if j['system']=='Cortex' and (j['task']=='GridShot' or policy=='staging') else j['capture_trial']
    def key(r,trial):return r['subject'],r['task'],r['condition'],positive_trial(trial)
    sk=[key(s,s['score_trial']) for s in scores];jk=[key(j,job_trial(j)) for j in jobs]
    sc,jc=Counter(sk),Counter(jk);index=dict(zip(jk,jobs));pairs=[];failures=[]
    for s,k in zip(scores,sk):
        if sc[k]!=1 or jc[k]!=1:
            failures.append(dict(score=s,reason='DUPLICATE_OR_UNMATCHED_KEY',candidate_count=jc[k],policy=policy));continue
        j=deepcopy(index[k]);j['score_link_trial']=job_trial(j);j['score_trial_policy']=policy if j['system']=='Cortex' else 'capture'
        if j['system']=='Cortex' and j['task']=='GridShot':j['score_trial_policy']='staging_unique_gridshot'
        pairs.append(dict(score=s,motion=j))
    used={p['motion']['job_id'] for p in pairs}
    return pairs,failures,[j for j in jobs if j['job_id'] not in used]
