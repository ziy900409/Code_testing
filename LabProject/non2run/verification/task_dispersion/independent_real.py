"""Independent file/oracle verification. Participant-bearing output stays in study tree."""
from decimal import Decimal
import math
from pathlib import Path
import sys

import ezc3d
import numpy as np
import pandas as pd
from scipy import signal,stats
from statsmodels.stats.anova import AnovaRM

UNIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import load,sha,verify_archive


def verify_trials(root, report, cases):
    verify_archive(report)
    jobs={j['job_id']:j for j in load(report/'jobs.json')}
    metrics={r['trial']:r for r in load(report/'trial_metrics.json')}
    results=[]
    for case in cases:
        if case['status']!='READY':continue
        key=case['job_id'];assert jobs[key]['status']=='SUCCESS'
        metric=metrics[key];folder=report/'trials'/key
        path=root/case['path'];assert sha(path)==case['sha256']
        c=ezc3d.c3d(str(path));fs=float(c['parameters']['POINT']['RATE']['value'][0])
        start=0 if case['system']=='Vicon' else int(float(case['original']['staging_links'][0]['start_frame']))-1
        assert abs(20*fs-round(20*fs))<1e-8
        stop=start+round(20*fs)
        assert [start,stop]==metric['raw_indices']==case['raw_indices']
        indices=case['marker_indices']
        labels=list(c['parameters']['POINT']['LABELS']['value'])
        assert [labels[i] for i in indices]==case['marker_labels']
        assert labels[indices[0]].split(':')[-1] in ('M2','MOS2')
        assert labels[indices[1]].split(':')[-1] in ('R.M.Finger1','RMD1')
        raw=c['data']['points'][:3,indices,start:stop].transpose(2,1,0)
        residual=c['data']['meta_points']['residuals'][0,indices,start:stop].T
        assert np.isfinite(raw).all() and np.isfinite(residual).all() and np.all(residual>=0)
        b,a=signal.butter(2,10/.802,fs=fs,btype='lowpass')
        oracle=signal.filtfilt(b,a,raw,axis=0,padtype='odd',padlen=9)
        with np.load(folder/'intermediates.npz') as saved:
            np.testing.assert_array_equal(saved['raw'],raw)
            np.testing.assert_array_equal(saved['residuals'],residual)
            np.testing.assert_array_equal(saved['times'],np.arange(start,stop)/fs)
            np.testing.assert_allclose(saved['filtered'],oracle,atol=1e-8,rtol=1e-9)
            np.testing.assert_array_equal(saved['relative_xyz'],saved['filtered'][:,0]-saved['filtered'][:,1])
            xy=saved['xy'].copy()
        x,y=xy[:,0],xy[:,1];n=len(x)
        dx=x-math.fsum(map(float,x))/n;dy=y-math.fsum(map(float,y))/n
        xx=math.fsum(float(v*v) for v in dx)/(n-1)
        yy=math.fsum(float(v*v) for v in dy)/(n-1)
        cross=math.fsum(float(a*b) for a,b in zip(dx,dy))/(n-1)
        scalar_area=5.99*math.pi*math.sqrt(xx*yy-cross*cross)
        np.testing.assert_allclose(metric['value'],scalar_area,atol=1e-10,rtol=1e-9)
        np.testing.assert_allclose(metric['geometric_area']/metric['value'],2.45**2/5.99,atol=1e-10,rtol=1e-9)
        assert (folder/'ellipse.png').is_file() and (folder/'ellipse.pdf').is_file()
        results.append(dict(job_id=key,raw_source=True,indices=True,BA_filter_oracle=True,scalar_covariance_area=True,
                            area_difference=float(metric['value']-scalar_area)))
    return results


def verify_statistics(report, subjects):
    records=load(report/'trial_metrics.json');analyses=load(report/'statistics.json');checks=[]
    for analysis in analyses:
        if analysis['status']!='SUCCESS_HISTORICAL_DEFINITION':
            checks.append(dict(task=analysis['task'],status='NOT_VERIFIABLE_STATISTICS_BLOCKED'));continue
        task=analysis['task'];folder=report/task;table=load(folder/'subject_condition.json')
        assert set(table['subjects'])==set(subjects) and len(subjects)==12
        matrix=np.asarray(table['matrix']);conditions=table['conditions']
        for i,subject in enumerate(table['subjects']):
            for j,condition in enumerate(conditions):
                values=[Decimal(str(r['value'])) for r in records if r['subject']==subject and r['task']==task and r['condition']==condition]
                expected=float(sum(values)/Decimal(len(values)))
                np.testing.assert_allclose(matrix[i,j],expected,atol=1e-10,rtol=1e-12)
        frame=pd.DataFrame(matrix,columns=conditions).assign(subject=table['subjects']).melt(id_vars='subject',var_name='condition',value_name='value')
        oracle=AnovaRM(frame,'value','subject',within=['condition']).fit().anova_table.iloc[0]
        aov=load(folder/'anova.json');effect=aov['table'][0];error=aov['table'][1]
        np.testing.assert_allclose(effect['F'],oracle['F Value'],atol=1e-10,rtol=1e-9)
        assert effect['DF']==oracle['Num DF'] and error['DF']==oracle['Den DF']
        pairs=load(folder/'contrasts.json');assert len(pairs)==6
        historical=pd.read_csv(folder/'historical_pairwise.csv')
        for pair in pairs:
            a,b=conditions.index(pair['A']),conditions.index(pair['B'])
            t=stats.ttest_1samp(matrix[:,a]-matrix[:,b],0)
            np.testing.assert_allclose(pair['t'],t.statistic,atol=1e-10,rtol=1e-9)
            np.testing.assert_allclose(pair['p_bonf'],min(6*t.pvalue,1),atol=1e-12,rtol=1e-9)
            old=historical[((historical['A']==pair['A'])&(historical['B']==pair['B']))|((historical['B']==pair['A'])&(historical['A']==pair['B']))]
            assert len(old)==1
            np.testing.assert_allclose(pair['p_bonf'],old.iloc[0]['p-corr'],atol=1e-12,rtol=1e-9)
        checks.append(dict(task=task,status='PASS',Decimal_aggregation=True,statsmodels_raw_anova=True,scipy_pairwise=True,pg_historical_pairwise=True))
    return checks


def replay_equal(single,batch,cases):
    a={r['trial']:r for r in load(single/'trial_metrics.json')};b={r['trial']:r for r in load(batch/'trial_metrics.json')}
    for case in cases:
        key=case['job_id'];assert a[key]==b[key]
        with np.load(single/'trials'/key/'intermediates.npz') as left,np.load(batch/'trials'/key/'intermediates.npz') as right:
            assert left.files==right.files
            for name in left.files:np.testing.assert_array_equal(left[name],right[name])
    return dict(single_batch_same_metric_and_all_intermediates=True,count=len(cases))
