"""Synthetic source fields, metadata, numeric validity and version comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from emg_source_completeness import MUSCLES,index_jobs,audit_row,compare_versions


def fixture():
    job=dict(path='motion/Recording_Fiction_B_1.c3d',job_id='fiction_job',subject='FictionPerson',
             system='Vicon',task='Fiction',condition='B',capture_trial=1,sha256='fiction_hash')
    cells={name:dict(cell=f'F{i+2}',value=float(i+1),cache=float(i+1),type='n') for i,name in enumerate(MUSCLES)}
    for name,value in [('subject','Recording_Fiction_B_1'),('method','mean')]:
        cells[name]=dict(cell='A2',value=value,cache=value,type='s')
    return job,dict(sheet='iMVC_cal',excel_row=2,cells=cells)


class CompletenessTests(unittest.TestCase):
    def test_workbook_reader_keeps_duplicate_source_cells(self):
        from openpyxl import Workbook
        from emg_source_completeness_run import coordinate_rows
        job,_=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.xlsx';w=Workbook();s=w.active;s.title='iMVC_cal'
            s.append(['subject','subject','method',*MUSCLES])
            s.append(['FictionPerson','Recording_Fiction_B_1','mean',*range(1,9)])
            w.save(path);w.close();rows,duplicates=coordinate_rows(path,'iMVC_cal')
            self.assertEqual(duplicates,[dict(header='subject',count=2)])
            r=audit_row(rows[0],index_jobs([job]),'synthetic.xlsx')
            self.assertTrue(r['complete_numeric_trial_candidate'])
            self.assertEqual(r['source_fields'][0]['cell'],'B2')

    def test_trial_filename_in_subject_and_missing_metadata(self):
        job,row=fixture();r=audit_row(row,index_jobs([job]),'book.xlsx')
        self.assertTrue(r['complete_numeric_trial_candidate'])
        self.assertEqual(r['subject'],'FictionPerson');self.assertEqual(r['metadata_missing'],['task','mouse','trial'])

    def test_bare_subject_not_source_and_ambiguous_stems(self):
        job,row=fixture();row['cells']['subject']['value']='FictionPerson'
        self.assertEqual(audit_row(row,index_jobs([job]),'b.xlsx')['status'],'UNMATCHED_SOURCE')
        job,row=fixture();other=dict(job,job_id='other',subject='Other',path='other/Recording_Fiction_B_1.c3d')
        self.assertEqual(audit_row(row,index_jobs([job,other]),'b.xlsx')['status'],'AMBIGUOUS_SOURCE')

    def test_native_suffix_and_source_override_misleading_workbook_label(self):
        vicon,row=fixture()
        cortex=dict(vicon,path='cortex/Recording_Fiction_B_1_ok.c3d',job_id='cortex_job',
                    subject='DifferentGlobalPerson',system='Cortex')
        row['cells']['subject']['value']='Recording_Fiction_B_1_ok'
        result=audit_row(row,index_jobs([vicon,cortex]),'vicon_named_old_version.xlsx')
        self.assertEqual(result['subject'],'DifferentGlobalPerson')
        self.assertEqual(result['system'],'Cortex')
        self.assertEqual(result['trial'],'cortex_job')

    def test_conflicting_columns_and_metadata(self):
        job,row=fixture();row['cells']['mouse']=dict(cell='B2',value='I',cache='I',type='s')
        r=audit_row(row,index_jobs([job]),'b.xlsx')
        self.assertEqual(r['status'],'METADATA_CONFLICT');self.assertFalse(r['complete_numeric_trial_candidate'])
        self.assertTrue(r['numeric_source_candidate'])
        self.assertEqual(len(compare_versions([r],include_metadata_conflicts=True)),1)
        other=dict(job,job_id='other',path='motion/Other_Fiction_B_1.c3d')
        row['cells']['data_name']=dict(cell='C2',value='Other_Fiction_B_1',cache='',type='s')
        self.assertEqual(audit_row(row,index_jobs([job,other]),'b.xlsx')['status'],'AMBIGUOUS_SOURCE')

    def test_averages_and_invalid_channels_not_trial_complete(self):
        job,row=fixture();index=index_jobs([job])
        self.assertFalse(audit_row(row,index,'book_ed.xlsx')['complete_numeric_trial_candidate'])
        for value,kind in [(float('nan'),'n'),(True,'b'),('=1+1','f')]:
            bad=deepcopy(row);bad['cells'][MUSCLES[0]].update(value=value,type=kind)
            self.assertFalse(audit_row(bad,index,'book.xlsx')['complete_numeric_trial_candidate'])

    def test_exact_agreement_and_changed_version_no_selection(self):
        job,row=fixture();index=index_jobs([job]);a=audit_row(row,index,'a.xlsx');b=audit_row(row,index,'b.xlsx')
        self.assertEqual(compare_versions([a,b])[0]['status'],'EXACT_NUMERIC_AGREEMENT')
        b['vector'][0]+=2
        result=compare_versions([a,b])[0]
        self.assertEqual(result['status'],'SAVED_VALUE_DIFFERENCE');self.assertEqual(result['max_absolute_channel_difference'],2)

    def test_duplicate_headers_preserve_coordinates_without_alias_guess(self):
        job,row=fixture();cell=row['cells'].pop('subject')
        row['cells']['subject@A']=dict(cell,header='subject')
        row['cells']['subject@B']=dict(cell,header='subject',cell='B2',value='FictionPerson')
        r=audit_row(row,index_jobs([job]),'book.xlsx')
        self.assertTrue(r['complete_numeric_trial_candidate']);self.assertEqual(r['subject'],'FictionPerson')
        original=row['cells'].pop(MUSCLES[0]);row['cells']['muscle@F']=dict(original,header=MUSCLES[0])
        row['cells']['muscle@G']=dict(original,header=MUSCLES[0],cell='G2')
        self.assertFalse(audit_row(row,index_jobs([job]),'book.xlsx')['numeric_source_candidate'])


if __name__=='__main__':unittest.main()
