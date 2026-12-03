"""Synthetic worksheet identities and explicit capture/staging policy checks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from cortex_staging_exploration import build_staging_jobs,pair_staging_scores
from reproduction_io import ReproductionError


def fixture(task='LargeFlick',captures=(1,2,3),stages=(2,3,4)):
    rows=[];jobs=[]
    for capture,stage in zip(captures,stages):
        name=f'UnrelatedAlias_{task}_B_{capture}.c3d'
        jobs.append(dict(system='Cortex',source_identity='Cortex:recording_folder',job_id=f'j{capture}',
            task=task,condition='B',capture_trial=capture,
            sources=[dict(role='motion',path='recording_folder/'+name,sha256='fiction')]))
        f=dict(Motion_File_C3D=name,Task=task,Mouse='B',Trial=stage,start=101,EMG_File='fiction.csv')
        rows.append(dict(sheet='ScorePerson',excel_row=capture+1,
                         cells={k:dict(value=v,cache=v,type='n' if isinstance(v,int) else 's') for k,v in f.items()}))
    return rows,jobs


class StagingChecks(unittest.TestCase):
    def test_worksheet_identity_not_filename_alias(self):
        rows,raw=fixture();jobs,mapping,ignored=build_staging_jobs(rows,raw,{'ScorePerson'},{'ScorePerson':'Cortex:recording_folder'})
        self.assertEqual(mapping['ScorePerson'],'Cortex:recording_folder')
        self.assertEqual(jobs[0]['score_subject'],'ScorePerson')
        self.assertNotIn('UnrelatedAlias',mapping)
        self.assertEqual(ignored,[])

    def test_policies_pair_different_explicit_trials(self):
        rows,raw=fixture();jobs,_,_=build_staging_jobs(rows,raw,{'ScorePerson'},{'ScorePerson':'Cortex:recording_folder'})
        scores=[dict(subject='Cortex:recording_folder',task='LargeFlick',condition='B',score_trial=i) for i in (1,2,3)]
        capture,fail,_=pair_staging_scores(scores,jobs,'capture')
        self.assertEqual([x['motion']['job_id'] for x in capture],['j1','j2','j3']);self.assertEqual(fail,[])
        stage,fail,unmatched=pair_staging_scores(scores,jobs,'staging')
        self.assertEqual([x['motion']['job_id'] for x in stage],['j1','j2'])
        self.assertEqual([x['score']['score_trial'] for x in stage],[2,3])
        self.assertEqual(len(fail),1);self.assertEqual(len(unmatched),1)
        self.assertEqual(capture[0]['motion']['staging_trial'],2)

    def test_gridshot_rerecording_uses_explicit_stage(self):
        rows,raw=fixture('GridShot',(2,),(1,));jobs,_,_=build_staging_jobs(rows,raw,{'ScorePerson'},{'ScorePerson':'Cortex:recording_folder'})
        score=[dict(subject='Cortex:recording_folder',task='GridShot',condition='B',score_trial=1)]
        pair,fail,_=pair_staging_scores(score,jobs,'capture')
        self.assertEqual(fail,[]);self.assertEqual(pair[0]['motion']['capture_trial'],2)
        self.assertEqual(pair[0]['motion']['score_trial_policy'],'staging_unique_gridshot')

    def test_permutation_and_noncohort_sheets(self):
        rows,raw=fixture();extra=deepcopy(rows[0]);extra['sheet']='NotInScores'
        a,_,ignored=build_staging_jobs([extra,*rows],raw,{'ScorePerson'},{'ScorePerson':'Cortex:recording_folder'})
        b,_,_=build_staging_jobs(rows[::-1],raw[::-1],{'ScorePerson'},{'ScorePerson':'Cortex:recording_folder'})
        self.assertEqual({j['job_id'] for j in a},{j['job_id'] for j in b})
        self.assertEqual(len(ignored),1)
        missing=deepcopy(rows[0]);missing['cells']['Motion_File_C3D']['value']='Unrecorded_task.c3d'
        _,_,ignored=build_staging_jobs([missing,*rows],raw,{'ScorePerson'},{'ScorePerson':'Cortex:recording_folder'})
        self.assertEqual(ignored[0]['reason'],'STAGING_SOURCE_ABSENT_FROM_CURRENT_COHORT')

    def test_duplicate_cross_source_and_invalid_start_rejected(self):
        rows,raw=fixture()
        with self.assertRaises(ReproductionError):build_staging_jobs(rows+rows[:1],raw,{'ScorePerson'},{'ScorePerson':'Cortex:recording_folder'})
        cross=deepcopy(raw);cross[0]['source_identity']='Cortex:other_folder'
        with self.assertRaises(ReproductionError):build_staging_jobs(rows,cross,{'ScorePerson'},{'ScorePerson':'Cortex:recording_folder'})
        bad=deepcopy(rows);bad[0]['cells']['start']['value']=0
        with self.assertRaises(ReproductionError):build_staging_jobs(bad,raw,{'ScorePerson'},{'ScorePerson':'Cortex:recording_folder'})


if __name__=='__main__':unittest.main()
