"""Literal MVC table answers; can run against a scratch reference before implementation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from mvc_reference import audit_reference,align_reference


class KnownAnswers(unittest.TestCase):
    def test_summary_is_labelled_and_channel_ordered(self):
        r=audit_reference(['FileName','time','b','a'],[
            ['trial_one',3,20,2],['Max value',4,20,4],['trial_two',4,10,4]])
        self.assertTrue(r['passed'])
        self.assertEqual(r['denominators'],{'b':20.0,'a':4.0})
        self.assertEqual(align_reference(r,['a','b'])['denominators'],[4.0,20.0])

    def test_bad_maximum_and_zero_and_missing(self):
        for rows,reason in [([['x',3],['Max value',4]],'summary_mismatch'),
                            ([['x',0],['Max value',0]],'nonpositive_denominator'),
                            ([['x',None],['y',3],['Max value',3]],'invalid_source_value')]:
            r=audit_reference(['FileName','a'],rows)
            self.assertFalse(r['passed']);self.assertIn(reason,[e['reason'] for e in r['errors']])

    def test_mapping_requires_exact_unique_identity(self):
        r=audit_reference(['FileName','a','b'],[['x',2,3],['Max value',2,3]])
        self.assertFalse(align_reference(r,['other','b'])['passed'])
        self.assertFalse(align_reference(r,['a','a'])['passed'])


if __name__=='__main__':unittest.main()
