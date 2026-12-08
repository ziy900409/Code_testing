"""Discriminating synthetic contracts for descriptive individual condition responses."""
import copy
from pathlib import Path
import sys
import unittest

UNIT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(UNIT/'tools'))
sys.path.insert(0,str(UNIT/'verification/personal_condition_response'))
import personal_condition_response as m
from inputs import recording as r, jobs


def run(rows, manifest=None):
    return m.calculate(m.prepare(rows, jobs(rows) if manifest is None else manifest),
                       {t:1 if t=='GridShot' else 3 for t in m.TASKS})


def subset(output, what='points', metric='heading_area', comparator='I', selection=None):
    return [p for p in output[what] if p['task']=='LargeFlick' and p['metric']==metric
            and p['comparator']==comparator and (selection is None or p['selection']==selection)]


def one(items):
    assert len(items)==1, 'Expected exactly one subject response'
    return items[0]


class ResponseContract(unittest.TestCase):
    def test_direction_and_unmatched_captures(self):
        rows=[r('A','B',1,10,100), r('A','B',2,14,140), r('A','I',8,3,70)]
        point=one(subset(run(rows)))
        self.assertEqual((point['delta_motion'], point['delta_Score'],point['n_B'],point['n_C']),(9,50,2,1))
        self.assertEqual(one(subset(run(rows[::-1])))['delta_Score'],50)

    def test_subject_equal_weight(self):
        rows=[r('A',c,i,10,100 if c=='B' else 90) for c in ('B','I') for i in (1,2,3)]
        rows += [r('Z','B',1,10,100),r('Z','I',1,5,60)]
        s=subset(run(rows),'summaries',selection='available')[0]
        self.assertEqual(s['mean_delta_Score'],25)
        self.assertEqual(s['n'],2)

    def test_joint_recording_set(self):
        rows=[r('A','B',1,None,1000),r('A','B',2,100,None),r('A','B',3,10,100),r('A','I',9,2,50)]
        p=one(subset(run(rows)))
        self.assertEqual((p['delta_motion'],p['delta_Score'],p['n_B']),(8,50,1))

    def test_independent_metric_and_comparator_missingness(self):
        rows=[r('A','B',1,None,100),r('A','DA',1,2,50),r('A','HS',1,3,40),r('A','I',1,1,None)]
        o=run(rows)
        self.assertEqual(len(subset(o)),0)
        self.assertEqual(len(subset(o,metric='mr_angle_sd',comparator='DA')),1)
        self.assertEqual(len(subset(o,metric='mr_angle_sd',comparator='HS')),1)
        self.assertEqual(len(subset(o,metric='mr_angle_sd',comparator='I')),0)

    def test_duplicate_keys_isolate_all_members(self):
        rows=[r('A','B',1,10,100),r('A','I',1,2,60),r('Z','B',1,9,80),r('Z','I',1,2,40)]
        manifest=jobs(rows)
        duplicate=copy.deepcopy(rows[0]); duplicate['job_id']='another';duplicate['trial']='another'
        duplicate['path']='another.c3d'; duplicate['score_source']['excel_row']='another'
        rows.append(duplicate);manifest+=jobs([duplicate])
        o=run(rows,manifest)
        self.assertEqual([p['subject'] for p in subset(o)],['Z'])
        audit=subset(o,'audit')
        self.assertEqual(sum('DUPLICATE_RECORDING_KEY' in a['reasons'] for a in audit),2)

    def test_source_and_window_conflicts(self):
        rows=[r('A','B',1,10,100),r('A','I',1,2,60)]
        manifest=jobs(rows)
        rows[0]['raw_indices']=[1,2001]
        self.assertEqual(subset(run(rows,manifest)),[])
        rows=copy.deepcopy([j for j in manifest]); rows[0]['Score']=999
        self.assertEqual(subset(run(rows,manifest)),[])

    def test_reused_physical_or_score_source_isolated(self):
        rows=[r('A','B',1,10,100),r('A','I',1,2,60)]
        rows[1]['path']=rows[0]['path']
        self.assertEqual(subset(run(rows)),[])
        rows=[r('A','B',1,10,100),r('A','I',1,2,60)]
        rows[1]['score_source']=copy.deepcopy(rows[0]['score_source'])
        self.assertEqual(subset(run(rows)),[])

    def test_complete_expected_trial_sensitivity(self):
        rows=[r(p,c,i,10,100) for p in ('A','Z') for c in ('B','I') for i in (1,2,3)
              if (p,c,i)!=('Z','I',3)]
        o=run(rows)
        self.assertEqual(subset(o,'summaries',selection='available')[0]['n'],2)
        self.assertEqual(subset(o,'summaries',selection='complete')[0]['subjects'],['A'])

    def test_sample_sd_singleton_and_no_ci(self):
        rows=[r('A','B',i,v,v) for i,v in enumerate((10,20,30),1)]+[r('A','I',7,1,1)]
        p=one(subset(run(rows)))
        self.assertEqual(p['sd_motion_B'],10)
        self.assertIsNone(p['sd_motion_C'])
        self.assertFalse(any('ci' in k.lower() for k in p))

    def test_four_tasks_and_gridshot_complete_singleton(self):
        rows=[r('A',c,1,10,100,task=t) for t in m.TASKS for c in ('B','I','DA','HS')]
        o=run(rows)
        self.assertEqual(len(o['points']),24)
        complete=[s for s in o['summaries'] if s['selection']=='complete']
        self.assertEqual(sum(s['n'] for s in complete),6)
        self.assertTrue(all(c['sd_Score'] is None for c in o['cells']))

    def test_shift_and_scale_invariance(self):
        rows=[r('A','B',1,10,100),r('A','I',1,2,60)]
        original=subset(run(rows))[0]
        for row in rows: row['heading_area']=row['heading_area']*2+30;row['Score']+=999
        p=subset(run(rows))[0]
        self.assertEqual(p['delta_motion'],2*original['delta_motion'])
        self.assertEqual(p['delta_Score'],original['delta_Score'])

    def test_nonfinite_negative_bool_and_missing(self):
        for bad in (None,float('nan'),float('inf'),True,-1):
            rows=[r('A','B',1,bad,100),r('A','I',1,2,60)]
            self.assertEqual(subset(run(rows)),[])

    def test_independent_statistics_oracle(self):
        from personal_condition_oracle import verify
        rows=[r(p,c,i,10+i,100+i,task=t) for p in ('A','Z') for t in m.TASKS
              for c in ('B','I','DA','HS') for i in ((1,) if t=='GridShot' else (1,2,3))]
        rows[0]['heading_area']=None
        o=run(rows)
        checks=verify(rows,jobs(rows),{t:1 if t=='GridShot' else 3 for t in m.TASKS},o)
        self.assertEqual(len(checks),24)
        self.assertTrue(all(c['passed'] and not c['error'] for c in checks),checks)

    def test_independent_cell_reader_handles_blank_cells(self):
        import tempfile
        import openpyxl
        from personal_condition_oracle import verify_cells
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);w=openpyxl.Workbook();w.active.title='Synthetic';w.active['A2']=123
            w.save(root/'All_Score.xlsx');w.close()
            manifest={'score_cells':[{'sheet':'Synthetic','cells':{
                'Score':{'cell':'A2','value':123,'cache':123,'type':'n'},
                'missing':{'cell':'B2','value':None,'cache':None,'type':'n'}}}]}
            c=verify_cells(root,manifest)
            self.assertTrue(c['passed']);self.assertEqual(c['cells'],2)


if __name__=='__main__':unittest.main()
