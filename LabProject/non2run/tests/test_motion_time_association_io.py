"""Pure-synthetic known answers for the association IO module (see io/SPEC.md).

Never writes to the real analysis_config.json, SPEC.md or EXECUTION_LOG.jsonl;
module paths are redirected with mock.patch.object to TemporaryDirectory trees.
"""
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import uuid

import numpy as np

UNIT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(UNIT/'tools'))
import motion_time_association_io as io
from reproduction_io import load,dump,sha,new_archive,seal

SHARED=('performance_motion.py','performance_motion_sources.py','angle_emg_score.py','reproduction_io.py',
        'motion_time_robustness_io.py','asymmetry_exploration.py','asymmetry_exploration_run.py','cortex_staging_exploration.py')
PRIVATE='job_'+'0123456789abcdef0123'
EXCLUDED=('evidence_','pipeline_','scratch_')
# D016 known answer, written independently of io.py: exactly these five shared
# navigation docs are not byte-guarded; every other BASELINE file still is.
NAVIGATION=tuple('LabProject/non2run/'+n for n in ('README.md','PROGRESS.md','READINESS.md','NAVIGATION_HANDOFF.md','ARCHIVE_NAVIGATION.md'))
OTHER_GUARDED=('LabProject/non2run/protected.txt','LabProject/non2run/CORTEX_TIMING_DECISIONS.md','LabProject/non2run/docs/README.md')


def expected_hash(row):
    body={k:v for k,v in row.items() if k!='event_sha256'}
    return hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()


def put(path,data=b'synthetic\n'):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data if isinstance(data,bytes) else data.encode('utf-8'))
    return path


def synthetic_tree(tmp):
    """Minimal UNIT/HERE layout with the same relative shape as the repository."""
    unit=Path(tmp)/'repo/LabProject/non2run';here=unit/'verification/motion_time_association'
    put(unit/'tools/motion_time_association_io.py',b'# synthetic io\n')
    put(unit/'tests/test_motion_time_association_io.py',b'# synthetic test\n')
    for name in SHARED:put(unit/'tools'/name,('# '+name+'\n').encode())
    put(unit/'protected.txt',b'protected\n')
    put(here/'analysis_config.json',b'{}\n');put(here/'SPEC.md',b'# root\n')
    put(here/'sub/checks.py');put(here/'sub/SPEC.md');put(here/'sub/SPEC_PROPOSAL.md')
    for prefix in EXCLUDED:
        put(here/(prefix+'01')/'leak.py');put(here/'sub'/(prefix+'02')/'leak.py')
    repo=unit.parents[1]
    for name in (*NAVIGATION,*OTHER_GUARDED[1:]):put(repo/name,('# base '+name+'\n').encode())
    dump(here/'BASELINE.json',dict(head='synthetic',files={n:sha(repo/n) for n in (*NAVIGATION,*OTHER_GUARDED)}))
    return unit,here


def patched(unit,here,config=None):
    stack=[mock.patch.object(io,'UNIT',unit),mock.patch.object(io,'HERE',here),
           mock.patch.object(io,'CONFIG',config or here/'analysis_config.json')]
    class Context:
        def __enter__(self):
            for p in stack:p.start()
        def __exit__(self,*exc):
            for p in reversed(stack):p.stop()
    return Context()


class Base(unittest.TestCase):
    def assertRejects(self,code,fn,*args,**kwargs):
        try:fn(*args,**kwargs)
        except ValueError as exc:
            self.assertIn(code,str(exc));return exc
        self.fail('ACCEPTED_BUT_EXPECTED '+code)

    def assertAccepts(self,fn,*args,**kwargs):
        try:return fn(*args,**kwargs)
        except ValueError as exc:self.fail('REJECTED_BUT_EXPECTED_ACCEPT '+str(exc))


class ConfigurationChecks(Base):
    def write(self,tmp,name,c):
        p=Path(tmp)/name;p.write_text(json.dumps(c),encoding='utf-8');return p

    def test_C1_C2_frozen_config_and_reformatted_copy(self):
        frozen=load(io.CONFIG)
        self.assertEqual(self.assertAccepts(io.configuration),frozen)
        with tempfile.TemporaryDirectory(prefix='association_io_config_') as tmp:
            self.assertEqual(self.assertAccepts(io.configuration,self.write(tmp,'compact.json',frozen)),frozen)

    def test_C3_only_input_entry_may_differ(self):
        c=load(io.CONFIG);c['input']['entry']=dict(role='synthetic_final',path='6.Reproducibility/synthetic',seal_sha256='a'*64,status='SYNTHETIC')
        with tempfile.TemporaryDirectory(prefix='association_io_config_') as tmp:
            got=self.assertAccepts(io.configuration,self.write(tmp,'entry.json',c))
        self.assertEqual(got['input']['entry']['path'],'6.Reproducibility/synthetic')
        self.assertEqual(got['input']['entry']['seal_sha256'],'a'*64)

    def test_C4_any_other_policy_change_rejected(self):
        frozen=load(io.CONFIG)
        edits={
            'threshold':lambda c:c['thresholds_mm_s'].__setitem__(0,1.5),
            'family':lambda c:c['families'].__setitem__('Score',95),
            'axis':lambda c:c['axes']['filter'].pop(),
            'input_other_than_entry':lambda c:c['input'].__setitem__('score_grain','frame'),
            'extra_top_level':lambda c:c.__setitem__('synthetic_extra',True),
            'metric_order':lambda c:c['metrics'].reverse(),
        }
        with tempfile.TemporaryDirectory(prefix='association_io_config_') as tmp:
            for name,edit in edits.items():
                with self.subTest(name):
                    c=copy.deepcopy(frozen);edit(c)
                    self.assertRejects('EXPLORATORY_POLICY_CHANGED',io.configuration,self.write(tmp,name+'.json',c))

    def test_C5_promotion_on_real_frozen_policy_rejected_by_equality_first(self):
        # judgement/authorization are part of the frozen policy, so the
        # equality gate fires before the explicit promotion guard (io/SPEC.md C5).
        frozen=load(io.CONFIG)
        edits={
            'method_status':lambda c:c['judgement'].__setitem__('method_status','VALIDATED'),
            'judge':lambda c:c['judgement'].__setitem__('researcher_status_judge','ACCEPT'),
            'score_gate':lambda c:c['judgement'].__setitem__('score_gate','OPEN_VALIDATED_AND_FIXED'),
            'measurement':lambda c:c['authorization'].__setitem__('independent_measurement_validated',True),
        }
        with tempfile.TemporaryDirectory(prefix='association_io_config_') as tmp:
            for name,edit in edits.items():
                with self.subTest(name):
                    c=copy.deepcopy(frozen);edit(c)
                    self.assertRejects('EXPLORATORY_POLICY_CHANGED',io.configuration,self.write(tmp,name+'.json',c))

    def synthetic_frozen(self,tmp,edit=None):
        here=Path(tmp)/'here';here.mkdir()
        (here/'SPEC.md').write_bytes(b'# synthetic frozen spec\n')
        c=load(io.CONFIG);c['spec_sha256']=sha(here/'SPEC.md')
        if edit:edit(c)
        config=here/'analysis_config.json';config.write_text(json.dumps(c,indent=2),encoding='utf-8')
        return here,config

    def test_C6_promotion_guard_is_independent_defence(self):
        edits={
            'control':None,
            'method_status':lambda c:c['judgement'].__setitem__('method_status','VALIDATED'),
            'judge':lambda c:c['judgement'].__setitem__('researcher_status_judge','ACCEPT'),
            'score_gate':lambda c:c['judgement'].__setitem__('score_gate','OPEN_VALIDATED_AND_FIXED'),
            'measurement':lambda c:c['authorization'].__setitem__('independent_measurement_validated',True),
        }
        for name,edit in edits.items():
            with self.subTest(name),tempfile.TemporaryDirectory(prefix='association_io_promotion_') as tmp:
                here,config=self.synthetic_frozen(tmp,edit)
                with mock.patch.object(io,'HERE',here),mock.patch.object(io,'CONFIG',config),\
                        mock.patch.object(io,'FROZEN_CONFIG_SHA256',sha(config)):
                    if edit is None:self.assertAccepts(io.configuration,config)
                    else:self.assertRejects('METHOD_PROMOTION_OR_UNAUTHORIZED_SCOPE',io.configuration,config)

    def test_C7_frozen_source_bytes_pinned(self):
        with tempfile.TemporaryDirectory(prefix='association_io_frozen_') as tmp:
            here=Path(tmp)/'here';here.mkdir()
            spec=here/'SPEC.md';config=here/'analysis_config.json'
            spec.write_bytes((io.HERE/'SPEC.md').read_bytes());config.write_bytes(io.CONFIG.read_bytes())
            with mock.patch.object(io,'HERE',here),mock.patch.object(io,'CONFIG',config):
                self.assertAccepts(io.configuration,config)
                spec.write_bytes(spec.read_bytes()+b' ')
                self.assertRejects('FROZEN_POLICY_SOURCE_CHANGED_REQUIRE_NEW_VERSION',io.configuration,config)
                spec.write_bytes((io.HERE/'SPEC.md').read_bytes())
                config.write_bytes(config.read_bytes()+b'\n')
                self.assertRejects('FROZEN_POLICY_SOURCE_CHANGED_REQUIRE_NEW_VERSION',io.configuration,config)


class JsonableChecks(Base):
    def test_J1_numpy_path_nested_known_answer(self):
        got=io.jsonable({'a':np.int64(3),'b':np.float32(0.5),'c':np.array([[1,2],[3,4]]),'d':Path('x/y'),
                         'e':(1,np.bool_(True)),5:None,'f':{'g':[np.float64(2.25)]}})
        self.assertIsInstance(got['c'],list);self.assertIsInstance(got['c'][0],list)
        self.assertIs(type(got['a']),int);self.assertIs(type(got['b']),float);self.assertIs(type(got['c'][0][0]),int)
        self.assertIs(type(got['e'][1]),bool);self.assertIs(type(got['f']['g'][0]),float)
        self.assertEqual(got,{'a':3,'b':0.5,'c':[[1,2],[3,4]],'d':'x/y','e':[1,True],'5':None,'f':{'g':[2.25]}})
        self.assertEqual(json.loads(json.dumps(got,allow_nan=False)),got)

    def test_J2_nonfinite_raises(self):
        for name,value in [('nan',float('nan')),('inf',float('inf')),('np_nan',np.float64('nan')),
                           ('array_inf',np.array([1.,np.inf])),('nested',{'a':[{'b':-float('inf')}]})]:
            with self.subTest(name):
                self.assertRejects('NONFINITE_OUTPUT_NOT_A_NULL_REASON',io.jsonable,value)


class AuditChecks(Base):
    def rows(self,journal):
        return [json.loads(x) for x in journal.read_text(encoding='utf-8').splitlines()]

    def rewrite(self,journal,rows):
        journal.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')

    def journal(self,tmp,n=2):
        # Independent fixture writer: rows hashed by the definition in
        # expected_hash, not by io.audit, so tamper checks do not depend on it.
        p=Path(tmp)/'journal.jsonl';rows=[];previous=None
        for i in range(n):
            row=dict(seq=i+1,utc='2026-01-01T00:00:0%d+00:00'%i,owner='synthetic',event='STEP_%d'%(i+1),
                     status='PASS',previous_event_sha256=previous,note='中文',count=i)
            row['event_sha256']=previous=expected_hash(row);rows.append(row)
        self.rewrite(p,rows)
        return p

    def test_A0_independent_fixture_accepted_and_extended(self):
        with tempfile.TemporaryDirectory(prefix='association_io_audit_') as tmp:
            p=self.journal(tmp);rows=self.rows(p)
            third=self.assertAccepts(io.audit,p,'synthetic','STEP_3','PASS')
            self.assertEqual((third['seq'],third['previous_event_sha256']),(3,rows[-1]['event_sha256']))

    def test_A1_hash_chain_known_answer(self):
        with tempfile.TemporaryDirectory(prefix='association_io_audit_') as tmp:
            p=Path(tmp)/'journal.jsonl'
            try:first=io.audit(p,'synthetic','START','RUNNING',note='中文',count=np.int64(2))
            except TypeError as exc:self.fail('NUMPY_DETAIL_NOT_MADE_JSONABLE '+str(exc))
            self.assertEqual(first['event_sha256'],expected_hash(first))
            second=io.audit(p,'synthetic','DONE','PASS')
            third=io.audit(p,'synthetic','AFTER','PASS')
            rows=self.rows(p)
            self.assertEqual([r['seq'] for r in rows],[1,2,3])
            self.assertEqual([r['previous_event_sha256'] for r in rows],[None,rows[0]['event_sha256'],rows[1]['event_sha256']])
            for r in rows:self.assertEqual(r['event_sha256'],expected_hash(r))
            self.assertEqual(rows,[first,second,third])
            self.assertIs(type(rows[0]['count']),int);self.assertEqual(rows[0]['note'],'中文')
            self.assertIn('中文',p.read_text(encoding='utf-8'))
            self.assertIsNotNone(datetime.datetime.fromisoformat(rows[0]['utc']).tzinfo)
            self.assertTrue(p.read_bytes().endswith(b'\n'));self.assertNotIn(b'\r\n',p.read_bytes())

    def assertTamperRejected(self,p):
        before=p.read_bytes()
        self.assertRejects('AUDIT_HISTORY_CHANGED',io.audit,p,'synthetic','AFTER_TAMPER','PASS')
        self.assertEqual(p.read_bytes(),before)

    def test_A2_changed_line_without_rehash(self):
        with tempfile.TemporaryDirectory(prefix='association_io_audit_') as tmp:
            p=self.journal(tmp);rows=self.rows(p);rows[0]['status']='FAIL';self.rewrite(p,rows)
            self.assertTamperRejected(p)

    def test_A3_changed_line_with_rehash_breaks_previous_link(self):
        with tempfile.TemporaryDirectory(prefix='association_io_audit_') as tmp:
            p=self.journal(tmp);rows=self.rows(p);rows[0]['status']='FAIL';rows[0]['event_sha256']=expected_hash(rows[0])
            self.rewrite(p,rows);self.assertTamperRejected(p)

    def test_A4_renumbered_last_line_with_rehash(self):
        with tempfile.TemporaryDirectory(prefix='association_io_audit_') as tmp:
            p=self.journal(tmp);rows=self.rows(p);rows[-1]['seq']=7;rows[-1]['event_sha256']=expected_hash(rows[-1])
            self.rewrite(p,rows);self.assertTamperRejected(p)

    def test_A5_nonfinite_detail_not_appended(self):
        with tempfile.TemporaryDirectory(prefix='association_io_audit_') as tmp:
            p=self.journal(tmp,1);before=p.read_bytes()
            self.assertRejects('NONFINITE',io.audit,p,'synthetic','BAD','PASS',value=float('nan'))
            self.assertEqual(p.read_bytes(),before)

    def test_A6_private_recording_id_blocked_only_inside_public_unit(self):
        with tempfile.TemporaryDirectory(prefix='association_io_private_') as tmp:
            here=Path(tmp)/'public_here';here.mkdir();outside=Path(tmp)/'private_stage';outside.mkdir()
            with mock.patch.object(io,'HERE',here):
                public=here/'EXECUTION_LOG.jsonl'
                self.assertRejects('PRIVATE_RECORDING_IN_PUBLIC_JOURNAL',io.audit,public,'synthetic','LEAK','PASS',job=PRIVATE)
                self.assertFalse(public.exists())
                self.assertAccepts(io.audit,public,'synthetic','GENERIC','PASS',job='job_role_placeholder')
                self.assertAccepts(io.audit,outside/'private.jsonl','synthetic','PRIVATE_OK','PASS',job=PRIVATE)
                self.assertIn(PRIVATE,(outside/'private.jsonl').read_text(encoding='utf-8'))

    def test_A7_real_public_unit_path_rejected_before_any_write(self):
        missing=io.HERE/('scratch_io_never_created_'+uuid.uuid4().hex)
        self.assertFalse(missing.exists())
        try:
            try:io.audit(missing/'journal.jsonl','synthetic','LEAK','PASS',job=PRIVATE)
            except ValueError as exc:self.assertIn('PRIVATE_RECORDING_IN_PUBLIC_JOURNAL',str(exc))
            except OSError as exc:self.fail('GUARD_NOT_APPLIED_BEFORE_WRITE_ATTEMPT '+type(exc).__name__)
            else:self.fail('ACCEPTED_PRIVATE_ID_IN_PUBLIC_UNIT')
        finally:
            self.assertFalse(missing.exists())


class ManifestChecks(Base):
    def test_S1_real_manifest_contents(self):
        m=io.source_manifest()
        here=io.HERE.relative_to(io.UNIT).as_posix()
        required={'tools/motion_time_association_io.py','tests/test_motion_time_association_io.py',
                  here+'/analysis_config.json',here+'/BASELINE.json',here+'/SPEC.md',here+'/io/SPEC.md',
                  *('tools/'+n for n in SHARED),
                  *(p.relative_to(io.UNIT).as_posix() for p in io.UNIT.glob('tools/motion_time_association*.py')),
                  *(p.relative_to(io.UNIT).as_posix() for p in io.UNIT.glob('tests/test_motion_time_association*.py'))}
        self.assertEqual(required-set(m),set())
        for name,digest in m.items():
            with self.subTest(name):
                self.assertFalse(any(part.startswith(EXCLUDED) for part in name.split('/')))
                self.assertRegex(digest,'^[0-9a-f]{64}$')
                self.assertEqual(digest,sha(io.UNIT/name))

    def test_S2_synthetic_manifest_python_exclusions(self):
        with tempfile.TemporaryDirectory(prefix='association_io_manifest_') as tmp:
            unit,here=synthetic_tree(tmp)
            with patched(unit,here):m=io.source_manifest()
        h='verification/motion_time_association/'
        expected={'tools/motion_time_association_io.py','tests/test_motion_time_association_io.py',
                  h+'analysis_config.json',h+'BASELINE.json',h+'SPEC.md',h+'sub/checks.py',h+'sub/SPEC.md',h+'sub/SPEC_PROPOSAL.md',
                  *('tools/'+n for n in SHARED)}
        self.assertEqual({k for k in m if k.endswith('.py')},{k for k in expected if k.endswith('.py')})
        self.assertEqual(expected-set(m),set())

    @unittest.expectedFailure
    def test_S2b_spec_markdown_under_pipeline_or_scratch_excluded(self):
        # KNOWN DISCREPANCY (reported to root, not fixed here): the .py rule
        # excludes evidence_/pipeline_/scratch_ parts, but the SPEC*.md rule
        # only excludes evidence_. Root's brief states all three are excluded.
        # Repro: HERE/scratch_x/SPEC.md is pinned by source_manifest().
        with tempfile.TemporaryDirectory(prefix='association_io_manifest_') as tmp:
            unit,here=synthetic_tree(tmp)
            for prefix in EXCLUDED:put(here/(prefix+'03')/'SPEC.md')
            with patched(unit,here):m=io.source_manifest()
        self.assertEqual([k for k in m if any(p.startswith(EXCLUDED) for p in k.split('/'))],[])

    def test_S2c_spec_markdown_under_evidence_excluded(self):
        with tempfile.TemporaryDirectory(prefix='association_io_manifest_') as tmp:
            unit,here=synthetic_tree(tmp);put(here/'evidence_04/SPEC.md');put(here/'sub/evidence_05/SPEC_X.md')
            with patched(unit,here):m=io.source_manifest()
        self.assertEqual([k for k in m if 'evidence_' in k],[])

    def test_S3_check_sources_detects_changes(self):
        with tempfile.TemporaryDirectory(prefix='association_io_sources_') as tmp:
            unit,here=synthetic_tree(tmp)
            with patched(unit,here):
                m=io.source_manifest();self.assertAccepts(io.check_sources,m)
                tool=unit/'tools/motion_time_association_io.py';original=tool.read_bytes()
                tool.write_bytes(original+b'#')
                self.assertRejects('TESTED_SOURCE_CHANGED:tools/motion_time_association_io.py',io.check_sources,m)
                tool.write_bytes(original);self.assertAccepts(io.check_sources,m)
                (unit/'protected.txt').write_bytes(b'changed\n')
                self.assertRejects('PRIOR_SOURCE_OR_EVIDENCE_CHANGED:LabProject/non2run/protected.txt',io.check_sources,m)
                (unit/'protected.txt').write_bytes(b'protected\n')
                self.assertRejects('UNSAFE_RELATIVE_PATH',io.check_sources,{'../outside.py':'0'*64})


class BaselineExclusionChecks(Base):
    """D016: explicit five-file navigation exclusion; reported, never silent."""

    def rows(self,report):
        self.assertIsInstance(report,list,'NAVIGATION_STATE_NOT_REPORTED')
        return [(r['path'],r['present'],r['unchanged_from_base']) for r in report]

    def test_S4_exclusion_list_known_answer(self):
        self.assertEqual(getattr(io,'BASELINE_UNGUARDED_NAVIGATION',None),NAVIGATION)

    def test_S5_navigation_doc_change_accepted_and_reported(self):
        with tempfile.TemporaryDirectory(prefix='association_io_d016_') as tmp:
            unit,here=synthetic_tree(tmp);repo=unit.parents[1]
            with patched(unit,here):
                m=io.source_manifest()
                report=self.assertAccepts(io.check_sources,m)
                self.assertEqual(self.rows(report),[(n,True,True) for n in NAVIGATION])
                for name in NAVIGATION:
                    with self.subTest(name):
                        p=repo/name;original=p.read_bytes();p.write_bytes(original+b'other workstream edit\n')
                        try:report=self.assertAccepts(io.check_sources,m)
                        finally:p.write_bytes(original)
                        self.assertEqual(self.rows(report),
                                         [(n,True,n!=name) for n in NAVIGATION])
                (repo/NAVIGATION[0]).unlink()
                try:report=self.assertAccepts(io.check_sources,m)
                except OSError as exc:self.fail('DELETED_NAVIGATION_DOC_NOT_REPORTED '+type(exc).__name__)
                self.assertEqual(self.rows(report),
                                 [(n,n!=NAVIGATION[0],n!=NAVIGATION[0]) for n in NAVIGATION])

    def test_S6_every_other_baseline_file_still_rejected(self):
        # Includes a different top-level .md and a README.md outside the top level.
        with tempfile.TemporaryDirectory(prefix='association_io_d016_') as tmp:
            unit,here=synthetic_tree(tmp);repo=unit.parents[1]
            with patched(unit,here):
                m=io.source_manifest()
                for name in OTHER_GUARDED:
                    with self.subTest(name):
                        p=repo/name;original=p.read_bytes();p.write_bytes(original+b'changed\n')
                        try:self.assertRejects('PRIOR_SOURCE_OR_EVIDENCE_CHANGED:'+name,io.check_sources,m)
                        finally:p.write_bytes(original)
                self.assertAccepts(io.check_sources,m)

    def test_S7_exclusion_entry_missing_from_baseline_rejected(self):
        with tempfile.TemporaryDirectory(prefix='association_io_d016_') as tmp:
            unit,here=synthetic_tree(tmp);b=load(here/'BASELINE.json')
            with patched(unit,here):
                for name in NAVIGATION:
                    with self.subTest(name):
                        (here/'BASELINE.json').write_text(json.dumps(dict(b,files={k:v for k,v in b['files'].items() if k!=name})),
                                                          encoding='utf-8')
                        m=io.source_manifest()  # BASELINE.json is itself pinned by the manifest
                        try:self.assertRejects('BASELINE_EXCLUSION_NOT_IN_BASELINE:'+name,io.check_sources,m)
                        except KeyError as exc:self.fail('MISSING_EXCLUSION_NOT_REJECTED_BY_CODE '+repr(exc))


class SnapshotChecks(Base):
    def test_N1_snapshot_known_sha_and_alias(self):
        with tempfile.TemporaryDirectory(prefix='association_io_snapshot_') as tmp:
            root=Path(tmp);p=put(root/'a.txt',b'abc');st=p.stat()
            names=['a.txt','A.TXT'] if sys.platform=='win32' else ['a.txt']
            got=io.snapshot_names(root,names)
            self.assertEqual(got['a.txt'],dict(sha256='ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',size=3,mtime_ns=st.st_mtime_ns))
            for n in names:self.assertEqual(got[n],got['a.txt'])
            self.assertRejects('UNSAFE_RELATIVE_PATH',io.snapshot_names,root,['../a.txt'])

    def test_N2_unchanged_detects_bytes_and_metadata(self):
        with tempfile.TemporaryDirectory(prefix='association_io_snapshot_') as tmp:
            root=Path(tmp);p=put(root/'a.txt',b'abc');put(root/'b.txt',b'other')
            before=io.snapshot_names(root,['a.txt','b.txt'])
            self.assertEqual(self.assertAccepts(io.unchanged,root,before),before)
            st=p.stat();p.write_bytes(b'abd');os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns))
            self.assertEqual(p.stat().st_size,3);self.assertEqual(p.stat().st_mtime_ns,st.st_mtime_ns)
            self.assertRejects('SOURCE_BYTES_OR_METADATA_CHANGED',io.unchanged,root,before)
            p.write_bytes(b'abc');os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns))
            self.assertAccepts(io.unchanged,root,before)
            os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns+10**9))
            self.assertRejects('SOURCE_BYTES_OR_METADATA_CHANGED',io.unchanged,root,before)


class ReplayChecks(Base):
    def test_R1_run_ps1_quoting_known_answer(self):
        with tempfile.TemporaryDirectory(prefix='association_io_replay_') as tmp:
            base=Path(tmp);out=base/"out'stage";out.mkdir();root=base/"data'root"
            exe="C:\\py'env\\python.exe"
            with mock.patch.object(io.sys,'executable',exe):
                io.replay(out,'final',root,engineering_gate=base/"gate's",skipped_option=None,plain_value='x')
            text=(out/'RUN.ps1').read_text(encoding='utf-8')
            s=os.sep;b=str(base)
            expected=('# Frozen code and configuration; new output directory only.\n'
                "& 'C:\\py''env\\python.exe' -B '"+b+s+"out''stage"+s+'code'+s+'tools'+s+"motion_time_association_run.py' final"
                " --data-root '"+b+s+"data''root' --config '"+b+s+"out''stage"+s+"analysis_config.json'"
                " --engineering-gate '"+b+s+"gate''s' --plain-value 'x'"
                " --output '"+b+s+"out''stage_REPLAY_NEW_NAME'\n")
            self.assertEqual(text,expected)
            self.assertNotIn('skipped',text)
            with self.assertRaises(FileExistsError):io.replay(out,'final',root)
            self.assertEqual((out/'RUN.ps1').read_text(encoding='utf-8'),expected)


class EngineeringChecks(Base):
    STATUS='PASS_MOTION_TIME_ASSOCIATION_ENGINEERING'

    def gate(self,base,name,run,sealed=True):
        g=new_archive(base,base/'archives'/name);dump(g/'run.json',run)
        if sealed:seal(g)
        return g

    def test_E1_E2_E3_engineering_run_acceptance(self):
        with tempfile.TemporaryDirectory(prefix='association_io_engineering_') as tmp:
            base=Path(tmp);unit,here=synthetic_tree(tmp)
            with patched(unit,here):
                sources=io.source_manifest()
                ok=self.gate(base,'valid',dict(status=self.STATUS,sources=sources))
                self.assertEqual(self.assertAccepts(io.check_engineering,ok)['sources'],sources)
                for name,run in [('not_pass',dict(status='FAIL_MOTION_TIME_ASSOCIATION_ENGINEERING',sources=sources)),
                                 ('robustness_status',dict(status='PASS_MOTION_TIME_ROBUSTNESS_ENGINEERING',sources=sources)),
                                 ('empty_sources',dict(status=self.STATUS,sources={})),
                                 ('missing_sources',dict(status=self.STATUS))]:
                    with self.subTest(name):
                        self.assertRejects('ENGINEERING_NOT_ACCEPTED',io.check_engineering,self.gate(base,name,run))
                stale=dict(sources);stale['tools/motion_time_association_io.py']='0'*64
                self.assertRejects('TESTED_SOURCE_CHANGED:tools/motion_time_association_io.py',io.check_engineering,
                                   self.gate(base,'stale',dict(status=self.STATUS,sources=stale)))

    def test_E4_archive_integrity(self):
        with tempfile.TemporaryDirectory(prefix='association_io_engineering_') as tmp:
            base=Path(tmp);unit,here=synthetic_tree(tmp)
            with patched(unit,here):
                run=dict(status=self.STATUS,sources=io.source_manifest())
                tampered=self.gate(base,'tampered',run)
                (tampered/'run.json').write_text(json.dumps(dict(run,extra=1)),encoding='utf-8')
                self.assertRejects('OUTPUT_HASH_MISMATCH',io.check_engineering,tampered)
                interrupted=self.gate(base,'interrupted',run)
                (interrupted/'INCOMPLETE').write_text('x',encoding='utf-8')
                self.assertRejects('INCOMPLETE_ARCHIVE',io.check_engineering,interrupted)
                unsealed=self.gate(base,'unsealed',run,sealed=False)
                with self.assertRaises((FileNotFoundError,ValueError)):io.check_engineering(unsealed)


if __name__=='__main__':unittest.main(verbosity=2)
