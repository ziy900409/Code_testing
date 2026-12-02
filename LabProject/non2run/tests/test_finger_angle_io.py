"""Synthetic storage/missingness acceptance at the score-to-adapter seam."""
from pathlib import Path
import sys
import tempfile
import unittest

from openpyxl import Workbook

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from finger_angle_score_run import workbook_rows,cells_to_rows,score_endpoints,dump_channel_metadata


class ScoreStorageTests(unittest.TestCase):
    def test_channel_codepoints_reversible_and_utf8(self):
        import json
        data=dict(name='EMG'+chr(0xdcff),other='貼點',value=2.5)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.json'
            try:dump_channel_metadata(path,data)
            except UnicodeEncodeError:self.fail('Source channel code points must be preserved through JSON escapes.')
            text=path.read_bytes().decode('utf-8')
            self.assertEqual(json.loads(text),data)
            self.assertIn('\\udcff',text)
            with self.assertRaises(FileExistsError):dump_channel_metadata(path,data)

    def test_formula_missing_and_literal_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.xlsx';b=Workbook();s=b.active;s.title='SamllFlick'
            s.append(['subject','task','mouse','trial','Score','accuracy','hittcount'])
            s.append(['invented','SamllFlick','I',1,20,.5,3])
            s.append(['invented','SamllFlick','I',2,'=1+2',.6,4])
            s.append(['invented','SamllFlick','I',3])
            b.save(path);before=path.read_bytes()
            rows=cells_to_rows(workbook_rows(path)[0])
            valid=score_endpoints(rows[0]['cell_evidence'])
            self.assertEqual(valid['status'],'VALID')
            self.assertEqual(valid['values']['Score'],20)
            self.assertEqual(score_endpoints(rows[1]['cell_evidence'])['status'],'MISSING_OR_INVALID')
            self.assertIsNone(score_endpoints(rows[1]['cell_evidence'])['values']['Score'])
            self.assertEqual(rows[1]['cell_evidence']['Score']['value'],'=1+2')
            self.assertIsNone(rows[1]['cell_evidence']['Score']['cache'])
            self.assertEqual(score_endpoints(rows[2]['cell_evidence'])['reasons'],['Score:MISSING','accuracy:MISSING','hittcount:MISSING'])
            self.assertEqual(path.read_bytes(),before)


if __name__=='__main__':unittest.main()
