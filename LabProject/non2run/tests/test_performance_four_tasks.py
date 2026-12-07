"""Four-task coverage, fixed multiplicity, M2-only assembly and independent Horn oracle."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.transform import Rotation
from matplotlib.figure import Figure

UNIT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from performance_motion import TASKS, FAMILIES, fit_association, condition_cells, paired_contrast
from performance_repeatability import repeatability
from performance_occlusion import reconstruction_window, gap_ranges
from performance_occlusion_oracle import oracle_window
from performance_motion_report import task_axes, report
from performance_motion_run import model_runs, comparisons_and_repeats, save, calculate_motion, reconstruction_runs
from performance_motion_sources import source_preflight
from reproduction_io import load
from test_performance_motion import synthetic_frame


def moving_markers():
    t = np.arange(1000)/50
    body = np.array([[0,0,0],[18,0,0],[10,44,0],[6,9,3],[25,30,8]],float)
    rot = Rotation.from_euler('xyz',np.c_[.07*np.sin(t),.1*np.cos(t),.3*t]).as_matrix()
    p = np.einsum('nij,kj->nki',rot,body)+np.c_[np.sin(t),np.cos(t),t][:,None]
    p[:,3] += np.c_[np.sin(2*t),2*np.cos(1.7*t),.2*np.sin(t)]
    return p,np.zeros(p.shape[:2]),['M1','M2','M3','R.M.Finger1','M4']


def assembled_frame():
    frames=[]
    for task in TASKS:
        f=synthetic_frame();f['task']=task;f['trial']=task+'_'+f.trial
        f['job_id']=f.trial
        if task == 'GridShot': f=f[f.capture_trial == 1].copy()
        if task not in ('LargeFlick','SmallFlick'): f['hittcount']=np.nan
        f['mr_angle_mean']=30.
        frames.append(f)
    return pd.concat(frames,ignore_index=True)


class FourTaskTests(unittest.TestCase):
    def test_exact_families_and_smallflick_endpoints(self):
        config=load(UNIT/'verification/performance_four_tasks/analysis_config.json')
        self.assertEqual(TASKS,('LargeFlick','SmallFlick','SmallTrack','GridShot'))
        self.assertEqual(FAMILIES,dict(A1=8,A2=12,B1=12,B2=18,B3=24))
        self.assertEqual(config['families'],FAMILIES)
        f=synthetic_frame();f['task']='SmallFlick'
        for endpoint,family in [('Score',8),('accuracy',12),('hittcount',12)]:
            m,_,_=fit_association(f,endpoint,'heading_area')
            self.assertEqual(m['family'],family)
            if m['status']=='ESTIMATED':
                c=m['coefficients']['heading_area_W']
                self.assertAlmostEqual(c['p_bonferroni'],min(1,c['p']*family))
                half=stats.t.ppf(1-.05/(2*family),7)*c['se']
                self.assertAlmostEqual(c['simultaneous_ci_high'],c['estimate']+half)
        for metric,family in [('Score',12),('accuracy',18),('heading_area',24)]:
            result,pairs=paired_contrast(condition_cells(f,metric),'I',family)
            self.assertEqual(result['family'],family)
            self.assertAlmostEqual(result['p_bonferroni'],min(1,stats.ttest_1samp(pairs.difference,0).pvalue*family))
        r=repeatability(f,'hittcount',{'SmallFlick':3})
        self.assertTrue((r.column_status=='AVAILABLE').all())
        self.assertTrue((r.n_trials==3).all())
        np.testing.assert_allclose(r.sd,1.)
        f=f[f.subject=='synthetic_0'].copy()
        self.assertEqual(fit_association(f,'Score','heading_area')[0]['family'],8)

    def test_m2_only_horn_truth_and_source_gap_ranges(self):
        p,res,labels=moving_markers();truth=p.copy()
        mask=np.zeros(1000,bool);mask[120:170]=True;mask[300]=True
        p[mask,1]=np.nan;res[mask,1]=-1
        # Source origin is nonzero; window uses the recording's 1-based start.
        p=np.concatenate([truth[:7],p]);res=np.concatenate([np.zeros((7,5)),res])
        w,a,originals=reconstruction_window(p,res,labels,'Cortex',50,8,20,1.)
        np.testing.assert_allclose(w['raw'],truth[:,:4],atol=1e-9)
        oracle,omask,q=oracle_window(p,res,labels,'Cortex',7,1007)
        np.testing.assert_allclose(w['raw'],oracle,atol=1e-9)
        np.testing.assert_array_equal(w['raw'][~mask,1],p[7:][~mask,1])
        np.testing.assert_array_equal(w['raw'][:,3],p[7:,3])
        self.assertEqual(a['filled_frames'],51)
        self.assertEqual(a['longest_gap'],50)
        self.assertEqual(a['source_ranges'],[[127,177],[307,308]])
        self.assertEqual(a['seconds_ranges'],[[127/50,177/50],[307/50,308/50]])
        np.testing.assert_array_equal(originals['mask'],mask)
        np.testing.assert_array_equal(omask,mask)
        self.assertLess(a['rigidity_rms_mm'],1e-9)

    def test_no_fill_and_rejection_gates(self):
        p,r,l=moving_markers()
        w,a,_=reconstruction_window(p,r,l,'Cortex',50,1,20,1.)
        np.testing.assert_array_equal(w['raw'],p[:,:4])
        self.assertEqual(a['status'],'UNCHANGED_NO_M2_GAP')
        cases=[]
        for marker in (0,2,3,4):
            pp,rr=p.copy(),r.copy();pp[20,1]=np.nan;rr[20,1]=-1;rr[10,marker]=-1
            cases.append((pp,rr,l))
        pp,rr=p.copy(),r.copy();pp[:901,1]=np.nan;rr[:901,1]=-1;cases.append((pp,rr,l))
        pp,rr=p.copy(),r.copy();pp[20,1]=np.nan;rr[20,1]=-1
        pp[:,4]=2*pp[:,2]-pp[:,0];cases.append((pp,rr,l))
        cases.append((pp[:,:4],rr[:,:4],l[:4]))
        for pp,rr,ll in cases:
            with self.assertRaises(ValueError):reconstruction_window(pp,rr,ll,'Cortex',50,1,20,1.)
        self.assertEqual(gap_ranges([True,False,True,True],10),[[10,11],[12,14]])

    def test_all_four_task_axes_and_svg(self):
        fig=Figure(figsize=(17,4));axes=task_axes(fig)
        self.assertEqual(len(axes),4)
        for task,ax in zip(TASKS,axes):ax.set_title(task)
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)/'synthetic.svg';fig.savefig(p)
            self.assertTrue(all(task in p.read_text() for task in TASKS))

    def test_source_filter_and_numeric_string_prior_trial(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);angles=root/'angles';angles.mkdir();pairing=root/'pairing';pairing.mkdir();ref=root/'reference';ref.mkdir()
            jobs=[];cells=[];pairs=[];summaries=[]
            for task in TASKS:
                for condition in ('B','I','DA','HS'):
                    for trial in range(1,2 if task=='GridShot' else 4):
                        jid=f'{task}_{condition}_{trial}';path=jid+'.c3d'
                        j=dict(job_id=jid,subject='synthetic',system='Vicon',task=task,condition=condition,
                            capture_trial=trial,staging_trial=None,path=path,sha256='synthetic',start_1based=1)
                        row=dict(sheet=task,excel_row=len(cells)+2,cells={k:dict(value=v,type='n' if isinstance(v,int) else 's',cache=v,cell='A2') for k,v in
                            dict(task=task,subject='source_synthetic',mouse=condition,trial=trial,Score=30,accuracy=80,**({'hittcount':20} if task in ('LargeFlick','SmallFlick') else {})).items()})
                        cells.append(row);jobs.append(j)
                        pairs.append(dict(motion=j,score=dict(subject='synthetic',score_trial=trial,score_source=dict(sheet=task,excel_row=row['excel_row']))))
                        summaries.append(dict(trial=jid,subject='synthetic',task=task,condition=condition,capture_trial=str(trial),
                            seconds=150 if task=='GridShot' else 20,mean_angle=45.,sd_angle=3.,motion_source=dict(path=path,sha256='synthetic',fs=50.,
                                raw_indices=[0,7500 if task=='GridShot' else 1000],indices=[0,1,2,3])))
            before={j['path']:dict(sha256='synthetic') for j in jobs}
            before.update({'All_Score.xlsx':dict(sha256='synthetic'),'staging.xlsx':dict(sha256='synthetic')})
            for filename,value in [('jobs',jobs),('identity_mapping',{'source_synthetic':'synthetic'}),('score_cells',cells),
                ('staging_cells',[]),('run',dict(staging_workbook='staging.xlsx')),('inputs_before',before),('trial_angles',summaries)]:save(angles/(filename+'.json'),value)
            save(ref/'score_cells.json',cells);save(pairing/'pairs.json',pairs)
            p,r,l=moving_markers();p=np.tile(p,(8,1,1));r=np.tile(r,(8,1))
            meta=dict(labels=l,fs=50.,frames=len(p),source_unit='mm',length_to_mm=1.,first_frame=1)
            config=load(UNIT/'verification/performance_four_tasks/analysis_config.json')
            with patch('performance_motion_sources.verify_reference',return_value=(ref,angles,pairing,[])),patch('performance_motion_sources.sheet_rows',side_effect=[cells,[]]),\
                 patch('performance_motion_sources.snapshot',return_value=dict(sha256='synthetic')),patch('performance_motion_sources.point_data',return_value=(p,r,meta)),\
                 patch('performance_motion_sources.locate_four',return_value=[0,1,2,3]):
                try: result=source_preflight(root,'ref','validation',config)
                except ValueError as exc: result=dict(rejected=str(exc))
            self.assertNotIn('rejected',result,'Identical canonical trial labels must pass source gates')
            self.assertEqual(set(j['task'] for j in result['jobs']),set(TASKS))
            self.assertEqual(len([s for s in result['scores'] if s['task']=='SmallFlick' and s['hittcount']==20]),12)
            self.assertTrue(all(j['prior_angle_capture_trial_normalization']['canonical']==j['capture_trial'] for j in result['jobs']))
            self.assertTrue(all(x['confirmed'] for x in result['expected_trial_audit']))


if __name__=='__main__':unittest.main()
