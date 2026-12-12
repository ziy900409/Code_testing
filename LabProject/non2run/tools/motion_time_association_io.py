"""Append-only audit, strict frozen policy and reusable package IO for exploration."""
import copy
import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from reproduction_io import load,dump,sha,source,snapshot,new_archive,seal,verify_archive
from motion_time_robustness_io import archive_dir,freeze,save_table,write

UNIT=Path(__file__).resolve().parents[1]
HERE=UNIT/'verification/motion_time_association'
CONFIG=HERE/'analysis_config.json'
FROZEN_CONFIG_SHA256='0e0247f0c22c8f4f69efe68c3006c53fd1c72c0681d21796cbb3158a72b36872'  # D018 post-hoc covariance-tolerance amendment (was 2454c142...d011)
# D016 (user-authorized 2026-12-10): shared navigation docs that other
# workstreams legitimately edit. Explicit list, no wildcards; each entry must
# exist in BASELINE.json and its state is reported, never silently ignored.
# Every other BASELINE file stays byte-guarded; BASELINE.json is unchanged.
BASELINE_UNGUARDED_NAVIGATION=('LabProject/non2run/README.md','LabProject/non2run/PROGRESS.md',
    'LabProject/non2run/READINESS.md','LabProject/non2run/NAVIGATION_HANDOFF.md','LabProject/non2run/ARCHIVE_NAVIGATION.md')


def configuration(path=CONFIG):
    expected=load(CONFIG)
    if sha(CONFIG)!=FROZEN_CONFIG_SHA256 or expected['spec_sha256']!=sha(HERE/'SPEC.md'):
        raise ValueError('FROZEN_POLICY_SOURCE_CHANGED_REQUIRE_NEW_VERSION')
    c=load(path);projected=copy.deepcopy(c)
    # Source graph fixtures pin their own complete synthetic DAG; methodology
    # and user-authorized exploratory boundary are otherwise byte-fixed.
    projected['input']['entry']=expected['input']['entry']
    if projected!=expected:raise ValueError('EXPLORATORY_POLICY_CHANGED')
    if (c['judgement']['score_gate']!='USER_AUTHORIZED_EXPLORATORY_ONLY'
            or c['judgement']['method_status']!='PROVISIONAL'
            or c['judgement']['researcher_status_judge'] is not None
            or c['authorization']['independent_measurement_validated']):
        raise ValueError('METHOD_PROMOTION_OR_UNAUTHORIZED_SCOPE')
    return c


def jsonable(value):
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    if isinstance(value,np.ndarray):return jsonable(value.tolist())
    if isinstance(value,np.generic):return jsonable(value.item())
    if isinstance(value,Path):return value.as_posix()
    if isinstance(value,float) and not np.isfinite(value):raise ValueError('NONFINITE_OUTPUT_NOT_A_NULL_REASON')
    return value


def audit(path,owner,event,status,**details):
    """One writer per journal; record complete JSONL events with a hash chain."""
    p=Path(path);previous=None;seq=1
    if p.exists():
        rows=p.read_text(encoding='utf-8').splitlines()
        for i,line in enumerate(rows):
            row=json.loads(line);digest=row.pop('event_sha256')
            actual=hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            if digest!=actual or row['previous_event_sha256']!=previous or row['seq']!=i+1:
                raise ValueError('AUDIT_HISTORY_CHANGED')
            previous=digest;seq=i+2
    row=jsonable(dict(seq=seq,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),owner=owner,
        event=event,status=status,previous_event_sha256=previous,**details))
    row['event_sha256']=hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    encoded=json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'
    if p.resolve().is_relative_to(HERE.resolve()) and re.search(r'job_[0-9a-f]{20}',encoded):
        raise ValueError('PRIVATE_RECORDING_IN_PUBLIC_JOURNAL')
    with p.open('a',encoding='utf-8',newline='\n') as f:f.write(encoded);f.flush()
    return row


def source_manifest():
    files=set(UNIT.glob('tools/motion_time_association*.py'))
    files.update(UNIT.glob('tests/test_motion_time_association*.py'))
    for p in HERE.rglob('*.py'):
        if not any(x.startswith(('evidence_','pipeline_','scratch_')) for x in p.relative_to(HERE).parts):files.add(p)
    files.update(p for p in HERE.rglob('SPEC*.md') if not any(x.startswith('evidence_') for x in p.relative_to(HERE).parts))
    files.update([CONFIG,HERE/'BASELINE.json'])
    # Direct shared dependencies are explicit. check_sources additionally
    # rehashes every pre-existing tracked UNIT file, including all transitive
    # local imports, against the preserved base-commit manifest.
    for name in ('performance_motion.py','performance_motion_sources.py','angle_emg_score.py','reproduction_io.py','motion_time_robustness_io.py',
                 'asymmetry_exploration.py','asymmetry_exploration_run.py','cortex_staging_exploration.py'):
        files.add(UNIT/'tools'/name)
    return {p.relative_to(UNIT).as_posix():sha(p) for p in sorted(files)}


def check_sources(expected):
    for name,digest in expected.items():
        if sha(source(UNIT,name))!=digest:raise ValueError('TESTED_SOURCE_CHANGED:'+name)
    b=load(HERE/'BASELINE.json')
    for name in BASELINE_UNGUARDED_NAVIGATION:
        if name not in b['files']:raise ValueError('BASELINE_EXCLUSION_NOT_IN_BASELINE:'+name)
    for name,digest in b['files'].items():
        if name in BASELINE_UNGUARDED_NAVIGATION:continue
        if sha(UNIT.parents[1]/name)!=digest:raise ValueError('PRIOR_SOURCE_OR_EVIDENCE_CHANGED:'+name)
    report=[]
    for name in BASELINE_UNGUARDED_NAVIGATION:
        p=UNIT.parents[1]/name;present=p.is_file()
        report.append(dict(path=name,present=present,unchanged_from_base=present and sha(p)==b['files'][name]))
    return report


def check_engineering(path):
    path=Path(path);verify_archive(path,sha(path/'FINAL_HASHES.json'));r=load(path/'run.json')
    if r['status']!='PASS_MOTION_TIME_ASSOCIATION_ENGINEERING' or not r.get('sources'):
        raise ValueError('ENGINEERING_NOT_ACCEPTED')
    check_sources(r['sources']);return r


def snapshot_names(root,names):
    result={};cache={}
    for name in names:
        p=source(root,name);key=str(p.resolve()).casefold()
        if key not in cache:cache[key]=snapshot(p)
        result[name]=cache[key]
    return result


def unchanged(root,before):
    after=snapshot_names(root,before)
    if after!=before:raise ValueError('SOURCE_BYTES_OR_METADATA_CHANGED')
    return after


def replay(out,mode,root,**options):
    q=lambda x:"'"+str(x).replace("'","''")+"'"
    command='& '+q(sys.executable)+' -B '+q(out/'code/tools/motion_time_association_run.py')+' '+mode
    command+=' --data-root '+q(root)+' --config '+q(out/'analysis_config.json')
    for k,v in options.items():
        if v is not None:command+=' --'+k.replace('_','-')+' '+q(v)
    command+=' --output '+q(out.parent/(out.name+'_REPLAY_NEW_NAME'))
    write(out/'RUN.ps1','# Frozen code and configuration; new output directory only.\n'+command+'\n')


def finish(out,c,run,mode,root,**options):
    dump(out/'analysis_config.json',c)
    audit(out/'EXECUTION_LOG.jsonl','root','COMPUTATION_COMPLETE_BEFORE_FREEZE','PASS',mode=mode,
        run_status=run['status'],config_sha256=sha(out/'analysis_config.json'))
    freeze(out);replay(out,mode,root,**options);dump(out/'run.json',jsonable(run))
    return seal(out)
