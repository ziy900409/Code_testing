"""Synthetic person accounting and paired-trial membership."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from finger_mr_cohort import cohort_sets


def fixture():
    selected=[];metrics=[]
    for person in ('inventedA','inventedB','inventedC'):
        for condition in ('I','B','HS','DA'):
            row=dict(trial=person+condition,subject=person,condition=condition,score_status='VALID',Score=10)
            if person=='inventedC':row.update(score_status='MISSING_OR_INVALID',Score=None)
            selected.append(row)
            metrics.append(dict(row,mean_angle=20,sd_angle=1,accuracy=.5,hitcount=3,heading_area=4))
    return metrics,selected


class CohortTests(unittest.TestCase):
    def accepted(self,m,s):
        try:return cohort_sets(m,s)
        except ValueError:self.fail('A valid source set must yield explicit membership, including empty-score people.')

    def test_all_missing_person_is_listed(self):
        m,s=fixture();r=self.accepted(m,s)
        self.assertEqual(len(r['subject_audit']),3)
        self.assertEqual(r['included_subjects'],['inventedA','inventedB'])
        self.assertEqual(len(r['excluded_subjects']),1)
        self.assertIn('ALL_SCORES_MISSING_OR_INVALID',r['excluded_subjects'][0]['reasons'])
        self.assertEqual(len(r['score_rejections']),4)
        self.assertEqual(len(r['included_trials']),8)

    def test_missing_condition_and_shuffle(self):
        m,s=fixture();m=[r for r in m if r['trial']!='inventedADA']
        r=self.accepted(m,s)
        self.assertEqual(r['included_subjects'],['inventedB'])
        other=self.accepted(m[::-1],s[::-1])
        self.assertEqual(r['table'],other['table'])
        self.assertEqual(r['included_trials'],other['included_trials'])

    def test_duplicates_and_lineage_are_rejected(self):
        m,s=fixture()
        for a,b in ((m+m[:1],s),(m,s+s[:1]),([dict(m[0],Score=99)]+m[1:],s)):
            with self.assertRaises(ValueError):cohort_sets(a,b)


if __name__=='__main__':unittest.main()
