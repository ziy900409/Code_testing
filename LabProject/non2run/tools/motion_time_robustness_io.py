"""Append-only, score-blind source gates and portable frozen packages."""
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy import signal
from reproduction_io import load, dump, source, sha, snapshot, verify_archive, new_archive, seal, no_links
from timing import SampleAxis,integer,interval

UNIT = Path(__file__).resolve().parents[1]
HERE = UNIT/'verification/motion_time_robustness'
CONFIG = HERE/'analysis_config.json'
METRICS = ('low_speed_fraction', 'moving_speed_median')
SOURCE_KEYS = ('job_id','subject','task','condition','system','fs','path','sha256','source_unit',
    'length_to_mm','start_1based','analysis_seconds','raw_indices','interval_indices',
    'exposure_s','unsampled_tail_s','status','reason')
EXPECTED = dict(delivery='PASS_INDEPENDENT_SEGMENTATION_FEASIBILITY_DELIVERY_REFERENCE_INSUFFICIENT',
    audit='PASS_REFERENCE_FEASIBILITY_AUDIT_REFERENCE_INSUFFICIENT',
    audit_validation='PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL',
    speed_report='MOTION_TIME_STRUCTURE_FEASIBILITY_COMPLETE',
    speed_validation='PASS_MOTION_TIME_STRUCTURE_POSTSEAL_VALIDATION')


def write(path, text):
    with Path(path).open('x',encoding='utf-8',newline='\n') as f:f.write(text)


def table(path, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        if not keys:return
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)


def save_table(out, name, rows):
    dump(out/(name+'.json'),rows);table(out/(name+'.csv'),rows)


def configuration(path=CONFIG):
    c=load(path)
    if (c['judgement']['score_gate']!='CLOSED_METHOD_ROBUSTNESS_ONLY'
            or c['judgement']['researcher_status_judge'] is not None
            or c['baseline']['thresholds_mm_s']!=[1,2,5,10,20,50]
            or c['baseline']['candidate_metrics']!=list(METRICS)
            or c['baseline']['primary_threshold_mm_s'] is not None
            or c['baseline']['interpolate'] or c['baseline']['resample']
            or any(v is not None for v in c['method_acceptance'].values())):
        raise ValueError('CONFIG_POLICY_CHANGED')
    if c['status']!='FROZEN_FOR_EXECUTION':raise ValueError('CONFIG_NOT_FROZEN')
    proposal=load(HERE/'PARAMETERS_PROPOSAL.json')
    proposal['status']='FROZEN_FOR_EXECUTION'
    proposal['proposal_sha256']=sha(HERE/'PARAMETERS_PROPOSAL.json')
    # Synthetic fixtures pin their own sealed sources; all computation and
    # judgement policy must still match the preserved preregistered proposal.
    proposal['input_policy']['source_roles']=c['input_policy']['source_roles']
    if c!=proposal:raise ValueError('CONFIG_PREREGISTERED_POLICY_CONFLICT')
    return c


def sources(root, c):
    refs=c['input_policy']['source_roles'];roles={r['role']:r for r in refs}
    if set(roles)!=set(EXPECTED) or len(roles)!=len(refs):raise ValueError('SOURCE_ROLES_CONFLICT')
    paths={}
    for role,ref in roles.items():
        p=source(root,ref['path']);verify_archive(p,ref['seal_sha256'])
        if load(p/'run.json')['status']!=EXPECTED[role]:raise ValueError('UPSTREAM_NOT_PASS')
        paths[role]=p
    def link(vrole,rrole):
        v=load(paths[vrole]/'run.json');r=roles[rrole]
        if v['report']!=r['path'] or v['report_seal_sha256']!=r['seal_sha256']:
            raise ValueError('VALIDATION_REFERENCE_CONFLICT')
    link('audit_validation','audit');link('speed_validation','speed_report')
    def unique_roles(path,required):
        rows=[r for r in load(path) if r['role'] in required];roles={r['role']:r for r in rows}
        if set(roles)!=set(required) or len(roles)!=len(rows):raise ValueError('MISSING_OR_DUPLICATE_CONSUMED_REFERENCE_ROLE')
        return roles
    entry=unique_roles(paths['delivery']/'references.json',('reference_feasibility_audit','postseal_validation'))
    for er,cr in [('reference_feasibility_audit','audit'),('postseal_validation','audit_validation')]:
        if entry[er]['path']!=roles[cr]['path'] or entry[er]['seal_sha256']!=roles[cr]['seal_sha256']:
            raise ValueError('DELIVERY_REFERENCE_CONFLICT')
    audit_refs=unique_roles(paths['audit']/'references.json',('motion_only_feasibility','postseal_independent_validation'))
    for ar,cr in [('motion_only_feasibility','speed_report'),('postseal_independent_validation','speed_validation')]:
        if audit_refs[ar]['path']!=roles[cr]['path'] or audit_refs[ar]['seal_sha256']!=roles[cr]['seal_sha256']:
            raise ValueError('AUDIT_REFERENCE_CONFLICT')
    reuse=load(paths['audit']/'packaging_reuse.json')
    for key in ('numeric_report','numeric_validation'):
        ref=reuse[key];verify_archive(source(root,ref['path']),ref['seal_sha256'])
    rv=load(source(root,reuse['numeric_validation']['path'])/'run.json')
    if (rv['status']!='PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL'
            or load(source(root,reuse['numeric_report']['path'])/'run.json')['status']!='PASS_REFERENCE_FEASIBILITY_AUDIT_REFERENCE_INSUFFICIENT'
            or rv['report']!=reuse['numeric_report']['path'] or rv['report_seal_sha256']!=reuse['numeric_report']['seal_sha256']):
        raise ValueError('NUMERIC_REUSE_CONFLICT')
    for row in load(paths['speed_validation']/'checks.json'):
        if not row['passed']:raise ValueError('LEGACY_NUMERICAL_CHECK_FAILED')
    return paths


def recording_rows(report, c):
    rows=[{k:r.get(k) for k in SOURCE_KEYS} for r in load(report/'recordings.json')]
    ids=[r['job_id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('DUPLICATE_RECORDING_ID')
    for r in rows:
        if r['task'] not in c['baseline']['tasks_seconds']:raise ValueError('UNKNOWN_TASK')
        if r['analysis_seconds']!=c['baseline']['tasks_seconds'][r['task']]:raise ValueError('WINDOW_POLICY_CONFLICT')
    return rows


def cached_trial(report, row, c):
    p=source(report,'trials/'+row['job_id']+'/speed.npz')
    with np.load(p,allow_pickle=False) as z:
        s=z['speed_mm_s'].copy();fs=float(z['fs']);raw=z['raw_indices'].tolist();intervals=z['interval_indices'].tolist();sos=z['filter_sos'].copy()
    lo,hi=raw
    start=integer(row['start_1based'])-1
    expected=interval(SampleAxis(fs,hi),start/fs,start/fs+row['analysis_seconds'])
    if (s.ndim!=1 or not len(s) or not np.isfinite(s).all() or np.any(s<0)
            or fs!=row['fs'] or raw!=row['raw_indices'] or intervals!=[lo,hi-1]
            or row['interval_indices']!=intervals or len(s)!=hi-lo-1
            or raw!=list(expected)
            or abs(len(s)/fs-row['exposure_s'])>1e-10):
        raise ValueError('CACHE_AXIS_CONFLICT')
    f=c['baseline']['filter'];expected=signal.butter(f['order'],f['cutoff_hz'],fs=fs,output='sos')
    np.testing.assert_allclose(sos,expected,rtol=1e-14,atol=1e-14)
    return s,fs,lo


def archive_dir(root, output):
    no_links(Path(output).absolute(),Path(root).absolute())
    root=Path(root).resolve();output=Path(output).resolve()
    if not output.is_relative_to(root/'6.Reproducibility'):raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    return new_archive(root,output)


def capture(root, name, before, cache=None, expected=None):
    p=source(root,name);key=str(p.resolve()).casefold()
    current=cache.get(key) if cache is not None else None
    if current is None:
        current=snapshot(p)
        if cache is not None:cache[key]=current
    if expected is not None and current['sha256']!=expected:raise ValueError('SOURCE_HASH_CONFLICT')
    before[name]=current;return current


def unchanged(root, before):
    after={};cache={}
    for name in before:capture(root,name,after,cache)
    if after!=before:raise ValueError('SOURCE_BYTES_OR_METADATA_CHANGED')
    return after


def freeze(out):
    dest=out/'code'
    for name in ('tools','tests','verification'):
        shutil.copytree(UNIT/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','evidence_*_source'))
    shutil.copyfile(UNIT/'requirements-analysis.lock',dest/'requirements-analysis.lock')
    p=subprocess.run(['git','rev-parse','HEAD'],cwd=UNIT,capture_output=True)
    version=dict(commit=p.stdout.decode().strip() if p.returncode==0 else 'FROZEN_REPLAY_NO_GIT',
        python=sys.version,executable=sys.executable,
        packages=dict(sorted((d.metadata['Name'],d.version) for d in importlib.metadata.distributions())),
        files={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file()},
        omitted_nonruntime_archives={p.relative_to(UNIT).as_posix():sha(p/'FINAL_HASHES.json') for p in (HERE/'io_engineering').glob('evidence_*_source')})
    dump(out/'code_version.json',version)


def packed_masks(path, masks, fs, offset):
    names=list(masks);lengths=[len(masks[n]) for n in names]
    if len(set(lengths))!=1:raise ValueError('MASK_AXIS_CONFLICT')
    n=lengths[0]
    packed=np.stack([np.packbits(np.asarray(masks[nm],bool),bitorder='little') for nm in names])
    np.savez_compressed(path,packed=packed,n=np.array(n),fs=np.array(fs),offset=np.array(offset),names=np.asarray(names),bitorder=np.array('little'))
    for i,nm in enumerate(names):
        if not np.array_equal(np.unpackbits(packed[i],bitorder='little')[:n].astype(bool),masks[nm]):raise AssertionError('PACKBITS_ROUNDTRIP')


def run_command(out, mode, root, config_relative=None, **options):
    def q(v):return "'"+str(v).replace("'","''")+"'"
    cmd='& '+q(sys.executable)+' -B '+q(out/'code/tools/motion_time_robustness_run.py')+' '+mode+' --data-root '+q(root)
    cmd+=' --config '+q(out/'analysis_config.json')
    for key,value in options.items():
        if value is not None:cmd+=' --'+key.replace('_','-')+' '+q(value)
    cmd+=' --output '+q(out.parent/(out.name+'_REPLAY_NEW_NAME'))
    write(out/'RUN.ps1','# Frozen code; same .venv-analysis, new output only.\n'+cmd+'\n')


def finish(out, c, run, mode, root, **options):
    dump(out/'analysis_config.json',c);freeze(out);run_command(out,mode,root,**options);dump(out/'run.json',run)
    return seal(out)
