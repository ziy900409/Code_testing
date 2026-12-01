from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from mvc_reference import audit_reference,align_reference


class ReferenceTests(unittest.TestCase):
    def test_summary_middle_and_permutation(self):
        r=audit_reference(['b','FileName','a'],[[20,'one',2],[20,'Max value',4],[10,'two',4]])
        self.assertTrue(r['passed']);self.assertEqual(r['summary_row_index'],1)
        self.assertEqual(align_reference(r,['a','b'])['denominators'],[4,20])

    def test_wrong_summary_not_accepted(self):
        r=audit_reference(['FileName','a'],[['one',2],['two',3],['Max value',4]])
        self.assertFalse(r['passed']);self.assertEqual(r['maxima'],{'a':3})
        self.assertEqual(r['errors'][0]['reason'],'summary_mismatch')

    def test_nonpositive_or_invalid_denominators(self):
        for value in [0,-1,None,float('nan'),float('inf'),True,'3','=MAX(B2:B3)']:
            self.assertFalse(audit_reference(['FileName','a'],[['one',value],['Max value',value]])['passed'])

    def test_invalid_source_not_skipped(self):
        for value in [None,float('nan'),float('inf'),True,'3','=B2']:
            r=audit_reference(['FileName','a'],[['one',value],['two',3],['Max value',3]])
            self.assertFalse(r['passed']);self.assertIn('invalid_source_value',[e['reason'] for e in r['errors']])

    def test_structural_ambiguity_rejected(self):
        for headers,rows in [([],[]),(['FileName','a','a'],[['one',2,3],['Max value',2,3]]),
            (['FileName','a'],[['one',2]]),(['FileName','a'],[['Max value',2]]),
            (['FileName','a'],[['Max value',2],['Max value',2]]),
            (['FileName','a'],[['one',2],['one',3],['Max value',3]]),
            (['FileName','a'],[[None,2],['Max value',2]]),(['FileName','a'],[['one'],['Max value',2]])]:
            self.assertFalse(audit_reference(headers,rows)['passed'])

    def test_missing_duplicate_and_fuzzy_mapping_rejected(self):
        r=audit_reference(['FileName','a','b'],[['one',2,3],['Max value',2,3]])
        for requested in [[],['a','a'],['prefix a','b'],['other','b']]:
            self.assertFalse(align_reference(r,requested)['passed'])
        self.assertFalse(align_reference(dict(passed=False),['a'])['passed'])


if __name__=='__main__':unittest.main()
