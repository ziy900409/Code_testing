"""Synthetic-only endpoint independence, numerical units and count oracle checks."""
import math
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from test_angle_emg_score import synthetic
import accuracy_hittcount as a
from accuracy_hittcount_count import poisson_sensitivity
from angle_emg_score import align_score_grain, unique_join, KEY


class EndpointAcceptance(unittest.TestCase):
    def test_endpoints_missing_independently(self):
        f=synthetic();f['accuracy']=f.score;f['hittcount']=f.score;f['Score']=np.nan
        f.loc[0,'hittcount']=np.nan;f.loc[1,'accuracy']=np.nan;f.loc[2,'emg']=np.nan
        accuracy,_=a.endpoint_subset(f,'accuracy');kills,_=a.endpoint_subset(f,'hittcount')
        complete,reasons=a.endpoint_subset(f,'accuracy',True)
        self.assertEqual(len(accuracy),len(f)-1);self.assertEqual(len(kills),len(f)-1)
        self.assertEqual(len(complete),len(f)-2)
        self.assertIn(f.iloc[0].trial,set(accuracy.trial));self.assertIn(f.iloc[1].trial,set(kills.trial))
        self.assertIn('MISSING_OR_INVALID_ACCURACY',reasons[0]['reasons'])

    def test_original_percent_units_and_no_direction_inversion(self):
        c=dict(estimate=2.,ci_low=1.,ci_high=3.,simultaneous_ci_low=.5,simultaneous_ci_high=3.5)
        r=a.scale_effect(c,'A','percent_confirmed');self.assertEqual(r['scaled_estimate'],10.)
        self.assertEqual(a.scale_effect(c,'A','fraction_confirmed')['scaled_estimate'],1000.)
        self.assertAlmostEqual(a.scale_effect(c,'C')['scaled_estimate'],2*math.log2(1.1))
        self.assertEqual(a.scale_effect(c,'A')['scaled_estimate'],10.)

    def test_known_slope_percent_projection_and_oracle(self):
        f=synthetic();f['accuracy']=7*f.angle+f.subject.map({s:i*100 for i,s in enumerate(sorted(f.subject.unique()))})
        model,d=a.endpoint_fit(f,'accuracy',['angle'],6)
        self.assertEqual(model['status'],'EXPLORATORY_CR1_T')
        self.assertAlmostEqual(model['coefficients']['angle_W']['estimate'],7.,places=9)
        np.testing.assert_allclose(d.groupby('subject').angle_W.sum(),0,atol=1e-12)
        f['accuracy']=f.score
        model,d=a.endpoint_fit(f,'accuracy',['angle','emg'],18)
        people=sorted(f.subject.unique())
        X=np.column_stack([np.ones(len(f)),*[(f.subject==p).to_numpy(float) for p in people[1:]],
                           *[(f.condition==c).to_numpy(float) for c in ('I','DA','HS')],
                           f.angle-f.groupby('subject').angle.transform('mean'),f.emg-f.groupby('subject').emg.transform('mean')])
        oracle=sm.OLS(f.accuracy,X).fit(cov_type='cluster',cov_kwds={'groups':f.subject,'use_correction':True},use_t=True)
        np.testing.assert_allclose(model['covariance'],oracle.cov_params(),atol=1e-9)

    def test_no_within_outcome_information_gate(self):
        f=synthetic();f['accuracy']=f.subject.factorize()[0]
        m,_=a.endpoint_fit(f,'accuracy',['angle'],6)
        self.assertEqual(m.get('reason'),'NO_WITHIN_PERSON_ENDPOINT_VARIATION')

    def test_exact_cell_attachment_preserves_raw_labels_without_expansion(self):
        cells=[dict(sheet='Synthetic',excel_row=2,cells={
            'accuracy':dict(cell='F2',value=75.,cache=75.,type='n'),
            'hittcount':dict(cell='G2',value=3,cache=3,type='n')})]
        row=dict(subject='synthetic_A',task='Synthetic',condition='B',capture_trial='1',trial='a',
                 motion_sha256='synthetic_hash',score_source=dict(workbook='synthetic.xlsx',sha256='synthetic_hash',**cells[0]))
        channels=[dict(row,muscle=m) for m in ('synthetic_1','synthetic_2','synthetic_3')]
        b,c,audit=a.attach_endpoints([row],channels,cells)
        self.assertEqual(len(b),1);self.assertEqual(len(c),3)
        self.assertEqual(b.accuracy.iloc[0],75.);self.assertEqual(b.hittcount.iloc[0],3)
        self.assertEqual(b.capture_trial.iloc[0],'1')
        self.assertTrue(all(r['status']=='MATCHED' for r in audit))
        with self.assertRaises(ValueError):a.attach_endpoints([row],channels,cells+cells)

    def test_trial_types_join_and_condition_grain(self):
        left=[dict(subject='s',task='t',condition='B',capture_trial=1)]
        pairs,_=unique_join(left,[dict(left[0],capture_trial='1')],KEY);self.assertEqual(len(pairs),1)
        pairs,_=unique_join(left,left+left,KEY);self.assertEqual(len(pairs),0)
        for bad in (True,1.,'１','0','1.0','-1'):
            with self.assertRaises(ValueError):unique_join(left,[dict(left[0],capture_trial=bad)],KEY)
        f=pd.DataFrame([dict(left[0],capture_trial=t,trial=str(t),angle=v) for t,v in ((1,10.),(2,30.))])
        s=pd.DataFrame([dict(subject='s',task='t',condition='B',accuracy=60.)])
        aligned,_=align_score_grain(f,s,['angle'],'condition')
        self.assertEqual(len(aligned),1);self.assertEqual(aligned.angle.iloc[0],20.)

    def test_rank_is_within_person_and_unit_invariant(self):
        f=synthetic();f['accuracy']=f.score
        r=a.within_rank(f,'accuracy')
        f['accuracy']=100*f.accuracy+7
        np.testing.assert_array_equal(r.accuracy,a.within_rank(f,'accuracy').accuracy)
        self.assertEqual(r.groupby('subject').accuracy.min().tolist(),[1.]*8)

    def test_poisson_known_mean_and_independent_score_equations(self):
        f=synthetic();x=f.angle-f.groupby('subject').angle.transform('mean')
        # Integer observed counts; independent solver solves the score equation.
        rng=np.random.default_rng(42);f['hittcount']=rng.poisson(np.exp(4+.06*x+.3*f.emg))
        result=poisson_sensitivity(f,'hittcount',['angle','emg'],18)
        self.assertEqual(result['status'],'EXPLORATORY_PPML_CR1_T')
        people=sorted(f.subject.unique())
        X=np.column_stack([np.ones(len(f)),*[(f.subject==p).to_numpy(float) for p in people[1:]],
                           *[(f.condition==c).to_numpy(float) for c in ('I','DA','HS')],x,
                           f.emg-f.groupby('subject').emg.transform('mean')])
        y=f.hittcount.to_numpy()
        def score(b):return X.T@(np.exp(X@b)-y)
        start=np.zeros(X.shape[1]);start[0]=np.log(y.mean())
        independent=least_squares(score,start,xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=1000)
        self.assertLess(np.max(np.abs(score(independent.x))),1e-6)
        self.assertAlmostEqual(result['coefficients']['angle_W']['estimate'],independent.x[-2],places=8)
        # Analytic synthetic expectation: replicated positive integers exactly log-linear.
        known=f.copy();known['angle']=np.tile([0,1,2],len(known)//3)
        known['hittcount']=10*2**known.angle
        import warnings
        from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',PerfectSeparationWarning)
            known_result=poisson_sensitivity(known,'hittcount',['angle'],6)
        self.assertEqual(known_result['status'],'EXPLORATORY_PPML_CR1_T')
        self.assertAlmostEqual(known_result['coefficients']['angle_W']['estimate'],np.log(2),places=8)


if __name__=='__main__':unittest.main()
