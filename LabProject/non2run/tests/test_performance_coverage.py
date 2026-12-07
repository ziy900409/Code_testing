"""Independent known-count checks for endpoint-specific missingness presentation only."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from performance_motion_report import coverage_sections
from test_performance_four_tasks import assembled_frame


class CoveragePresentationTests(unittest.TestCase):
    def test_missing_score_and_heading_are_separate_and_mean_angle_descriptive(self):
        f=assembled_frame()
        f.loc[(f.task=='SmallFlick') & (f.subject=='synthetic_0'),'Score']=np.nan
        f.loc[(f.task=='SmallFlick') & (f.subject=='synthetic_1') & (f.condition=='B') & (f.capture_trial==1),'heading_area']=np.nan
        before=f.copy(deep=True)
        tables=[]
        with patch('performance_motion_report.tab',side_effect=lambda table:tables.append(table.copy()) or ''):
            page=''.join(coverage_sections(f,f))
        pd.testing.assert_frame_equal(f,before)
        endpoints=tables[0]
        score=endpoints[(endpoints['任務']=='SmallFlick') & (endpoints['端點']=='Score')].iloc[0]
        hits=endpoints[(endpoints['任務']=='SmallFlick') & (endpoints['端點']=='hittcount')].iloc[0]
        self.assertEqual((score['原成績列數'],score['有效筆數'],score['缺失或無效筆數'],score['有效人數']),(96,84,12,7))
        self.assertEqual(hits['有效筆數'],96)
        motion=tables[1].set_index('任務')
        self.assertEqual(motion.loc['SmallFlick','heading有效筆數'],95)
        self.assertEqual(motion.loc['SmallFlick','角度有效筆數'],96)
        np.testing.assert_allclose(tables[2]['平均角度_度'],30.)
        np.testing.assert_allclose(tables[2]['跨人SD_度'],0.)
        self.assertIn('不能恢復缺少的成績',page)


if __name__=='__main__':unittest.main()
