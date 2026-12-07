"""Controlled assertions with hand answers and independent numerical oracles; synthetic only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.transform import Rotation
from matplotlib.figure import Figure

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from performance_motion import TASKS,FAMILIES,paired_contrast,condition_cells,fit_association
from performance_repeatability import repeatability
from performance_occlusion import reconstruction_window
from performance_occlusion_oracle import oracle_window
from performance_motion_report import task_axes
from performance_motion_validate import model_oracle


def build():
    t=np.arange(1000)/50
    body=np.array([[0,0,0],[12,0,0],[0,20,0],[3,4,2],[5,7,9]],float)
    rot=Rotation.from_euler('xyz',np.c_[.2*np.sin(t),.1*np.cos(t),.2*t]).as_matrix()
    truth=np.einsum('nij,kj->nki',rot,body)+np.c_[t,np.sin(t),np.cos(t)][:,None]
    p=truth.copy();r=np.zeros((1000,5));p[200:240,1]=np.nan;r[200:240,1]=-1
    return truth,p,r,['M1','M2','M3','R.M.Finger1','M4']


def main():
    results=[]
    def check(name,call):
        try: measured=call()
        except AssertionError as exc:
            print('FAIL '+name+' '+str(exc));results.append(False)
        except Exception as exc:
            print('ERROR '+name+' '+type(exc).__name__);results.append(False)
        else: print('PASS '+name+' '+str(measured));results.append(True)
    def families():
        assert TASKS==('LargeFlick','SmallFlick','SmallTrack','GridShot')
        assert FAMILIES==dict(A1=8,A2=12,B1=12,B2=18,B3=24)
        rng=np.random.default_rng(42);rows=[]
        for i in range(8):
            for c,off in [('B',0),('I',3),('DA',5),('HS',7)]:
                for trial in range(1,4):
                    x=rng.normal()+i*20
                    rows.append(dict(subject=str(i),task='SmallFlick',condition=c,capture_trial=trial,
                        heading_area=x,Score=i*200+2*x+off+rng.normal(),hittcount=trial*10))
        f=pd.DataFrame(rows)
        m,_,_=fit_association(f,'Score','heading_area');oracle,_=model_oracle(f,'Score','heading_area',family=8)
        assert m['status']=='ESTIMATED'
        c=m['coefficients']['heading_area_W']
        np.testing.assert_allclose(m['covariance'],oracle['covariance'],rtol=1e-9,atol=1e-8)
        np.testing.assert_allclose([c['simultaneous_ci_low'],c['simultaneous_ci_high']],oracle['simultaneous'],rtol=1e-9,atol=1e-8)
        r,pairs=paired_contrast(condition_cells(f,'Score'),'I',12)
        np.testing.assert_allclose(r['p_bonferroni'],min(1,stats.ttest_1samp(pairs.difference,0).pvalue*12))
        sd=repeatability(f,'hittcount',{'SmallFlick':3})
        assert len(sd)==32 and (sd.n_trials==3).all()
        np.testing.assert_allclose(sd.sd,10)
        return 'families=8/12/12/18/24; hit_sample_sd=10; statsmodels_CR1'
    check('families_models_smallflick_hits',families)
    def fill():
        truth,p,r,l=build()
        try: w,a,_=reconstruction_window(p,r,l,'Cortex',50,1,20,1)
        except ValueError: assert False,'known rigid fixture rejected'
        oracle,_,_=oracle_window(p,r,l,'Cortex',0,1000)
        err=float(np.max(abs(w['raw']-oracle)))
        np.testing.assert_allclose(w['raw'],truth[:,:4],atol=1e-9)
        np.testing.assert_allclose(w['raw'],oracle,atol=1e-9)
        assert a['source_ranges']==[[200,240]] and a['longest_gap']==40
        return 'Horn_max_error='+repr(err)
    check('M2_Horn_and_truth',fill)
    def rejection():
        for marker in (0,2,3,4):
            _,p,r,l=build();r[10,marker]=-1
            accepted=True
            try:reconstruction_window(p,r,l,'Cortex',50,1,20,1)
            except ValueError:accepted=False
            assert not accepted,'invalid anchor/finger accepted'
        _,p,r,l=build();p[:901,1]=np.nan;r[:901,1]=-1
        accepted=True
        try:reconstruction_window(p,r,l,'Cortex',50,1,20,1)
        except ValueError:accepted=False
        assert not accepted,'99 valid frames accepted'
        return 'anchors/finger/99-valid rejected'
    check('validity_gates',rejection)
    def panels():
        axes=task_axes(Figure())
        assert len(axes)==4,'task panel truncated'
        return 'visible_task_panels=4'
    check('four_panel_layout',panels)
    # The fixture has explicit original cells and independent expected keys/counts.
    def sources():
        sys.path.insert(0,str(UNIT/'tests'))
        from test_performance_four_tasks import FourTaskTests
        FourTaskTests('test_source_filter_and_numeric_string_prior_trial').test_source_filter_and_numeric_string_prior_trial()
        return 'all four source universes; canonical numeric-string trial identity'
    check('source_contract',sources)
    def coverage():
        from unittest.mock import patch
        from performance_motion_report import coverage_sections
        rows=[]
        for task in ('LargeFlick','SmallFlick','SmallTrack','GridShot'):
            for trial in (1,2):
                rows.append(dict(subject='synthetic',task=task,condition='B',capture_trial=trial,
                    Score=10. if trial==1 else np.nan,accuracy=80.,hittcount=20.,
                    heading_area=np.nan if trial==1 else 1.,mr_angle_sd=2.,mr_angle_mean=30.))
        f=pd.DataFrame(rows);tables=[]
        with patch('performance_motion_report.tab',side_effect=lambda table:tables.append(table.copy()) or ''):
            coverage_sections(f,f)
        endpoints=tables[0]
        sf=endpoints[(endpoints['任務']=='SmallFlick') & (endpoints['端點']=='Score')].iloc[0]
        hit=endpoints[(endpoints['任務']=='SmallFlick') & (endpoints['端點']=='hittcount')].iloc[0]
        assert (sf['有效筆數'],sf['缺失或無效筆數'],hit['有效筆數'])==(1,1,2),'endpoint coverage incorrect'
        np.testing.assert_allclose(tables[2]['平均角度_度'],30.)
        return 'SmallFlick score valid/missing=1/1; hits valid=2; descriptive mean=30'
    check('endpoint_coverage_hand_counts',coverage)
    return 0 if all(results) else 1


if __name__=='__main__':raise SystemExit(main())
