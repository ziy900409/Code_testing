"""Known answers independent of Pingouin output extraction."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import stats

UNIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from dispersion_statistics import condition_anova,paired_comparisons

MATRIX=np.array([[5,4,2,1],[6,4,3,2],[7,4,1,6],[8,4,5,3]],float)
CONDITIONS=['I','B','HS','DA']


class Checks(unittest.TestCase):
    def test_anova_ss_f_and_df(self):
        row=condition_anova(MATRIX,CONDITIONS,'none')['table'][0]
        self.assertAlmostEqual(row['SS'],563/16)
        self.assertAlmostEqual(row['F'],563/99)
        self.assertEqual(row['DF'],3)
        self.assertAlmostEqual(row['p-unc'],stats.f.sf(563/99,3,9))
        self.measurement=dict(SS=row['SS'],F=row['F'],p=row['p-unc'],df1=3,df2=9)

    def test_every_pair_preserves_pairing_family_and_ci(self):
        results=paired_comparisons(MATRIX,CONDITIONS,.95,'bonferroni',6)
        self.assertEqual(len(results),6)
        for r in results:
            a,b=CONDITIONS.index(r['A']),CONDITIONS.index(r['B'])
            oracle=stats.ttest_1samp(MATRIX[:,a]-MATRIX[:,b],0)
            self.assertAlmostEqual(r['t'],oracle.statistic)
            self.assertAlmostEqual(r['p_unc'],oracle.pvalue)
            self.assertAlmostEqual(r['p_bonf'],min(6*oracle.pvalue,1))
            ci=oracle.confidence_interval(.95)
            np.testing.assert_allclose(r['marginal_ci'],[ci.low,ci.high])
        self.assertAlmostEqual(results[0]['mean_difference'],2.5)
        self.assertEqual(results[0]['df'],3)
        self.measurement=results[0]


if __name__=='__main__':unittest.main()
