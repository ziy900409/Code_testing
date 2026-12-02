"""New-stage independent Decimal aggregation, REML/GLS and inference checks."""
import argparse
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path[:0]=[str(UNIT/'tools'),str(UNIT/'verification/finger_angle_statistics')]
from oracle import block_reml
from reproduction_io import dump,load,new_archive,seal,sha,snapshot,source,verify_archive,provenance,ReproductionError


def verify(root,stage,out):
    verify_archive(stage);run=load(stage/'run.json')
    for name,s in run['source_snapshots'].items():
        if snapshot(source(root,name))!=s:raise ReproductionError('INDEPENDENT_SOURCE_CHANGED')
    metrics=load(stage/'trial_metrics.json');table=load(stage/'subject_condition.json');models=load(stage/'models.json')
    included=set(run['included_trials']);groups=defaultdict(list)
    for row in metrics:
        if row['trial'] in included:groups[(row['subject'],row['condition'])].append(row)
    checked=[]
    for row in table:
        actual=groups[(row['subject'],row['condition'])]
        if sorted(r['trial'] for r in actual)!=row['trials']:raise ReproductionError('INDEPENDENT_TRIAL_MEMBERSHIP_MISMATCH')
        for field in ('mean_angle','sd_angle','Score','accuracy','hitcount','heading_area'):
            if row.get(field) is None:continue
            independent=float(sum((Decimal(str(r[field])) for r in actual),Decimal(0))/len(actual))
            np.testing.assert_allclose(row[field],independent,atol=1e-10,rtol=1e-10)
        checked.append(dict(subject=row['subject'],condition=row['condition'],n=len(actual),passed=True))
    # Construct predictor decomposition independently of production decompose/design code.
    frame=pd.DataFrame(table).sort_values(['subject','condition']).reset_index(drop=True)
    means={s:float(sum(Decimal(str(v)) for v in g.mean_angle)/len(g)) for s,g in frame.groupby('subject')}
    grand=float(sum(Decimal(str(v)) for v in means.values())/len(means))
    within=np.array([r.mean_angle-means[r.subject] for _,r in frame.iterrows()])
    between=np.array([means[r.subject]-grand for _,r in frame.iterrows()])
    model_checks=[]
    for name,r in models.items():
        if r['status'] not in ('SUCCESS','BOUNDARY'):
            model_checks.append(dict(model=name,status='REPORTED_FAILURE_PRESERVED',reported_status=r['status'],reason=r.get('reason')));continue
        x=np.column_stack((np.ones(len(frame)),within,between))
        if r['adjusted']:
            x=np.column_stack((x,*(np.array(frame.condition==c,dtype=float) for c in ('B','HS','DA'))))
        y=frame[r['outcome']].to_numpy(dtype=float)
        np.testing.assert_allclose(x,r['design'],atol=1e-10)
        np.testing.assert_array_equal(y,r['response'])
        oracle=block_reml(x,y,frame.subject.to_numpy())
        coefficients=list(r['coefficients'].values())
        beta=np.array([c['estimate'] for c in coefficients]);ci=np.array([c['ci95'] for c in coefficients])
        np.testing.assert_allclose(beta,oracle['beta'],atol=1e-6,rtol=1e-7)
        np.testing.assert_allclose(ci,oracle['ci'],atol=1e-4,rtol=2e-4)
        np.testing.assert_allclose(r['residual_variance'],oracle['sigma2'],atol=1e-4,rtol=2e-4)
        np.testing.assert_allclose(r['variance_ratio'],oracle['rho'],atol=1e-4,rtol=2e-3)
        for coefficient in coefficients:
            expected=2*stats.norm.sf(abs(coefficient['estimate']/coefficient['se']))
            np.testing.assert_allclose(coefficient['p'],expected,atol=1e-12)
        if name in ('accuracy','hitcount','heading_area'):
            c=r['coefficients']['theta_W'];z=stats.norm.ppf(1-.05/6)
            np.testing.assert_allclose(r['p_bonf3'],min(1,3*c['p']),atol=1e-12)
            np.testing.assert_allclose(r['ci_family3'],[c['estimate']-z*c['se'],c['estimate']+z*c['se']],atol=1e-10)
        model_checks.append(dict(model=name,passed=True,oracle='Independent block GLS/scalar REML profile and normal Wald',
            max_beta_error=float(np.max(abs(beta-oracle['beta']))),max_CI_error=float(np.max(abs(ci-oracle['ci']))),
            oracle_variance_ratio=oracle['rho'],oracle_residual_variance=oracle['sigma2']))
    conditions=load(stage/'condition_statistics.json')
    aov=AnovaRM(frame,depvar='mean_angle',subject='subject',within=['condition']).fit().anova_table
    pg=conditions['anova']['table'][0]
    np.testing.assert_allclose(aov.iloc[0]['F Value'],pg['F'],rtol=1e-8)
    np.testing.assert_allclose(aov.iloc[0]['Pr > F'],pg['p-unc'],atol=1e-12)
    pairs=[]
    wide=frame.pivot(index='subject',columns='condition',values='mean_angle')
    matrix=wide.loc[:,['I','B','HS','DA']].to_numpy()
    covariance=np.cov(matrix,rowvar=False,ddof=1)
    center=np.eye(4)-np.ones((4,4))/4
    projected=center@covariance@center
    epsilon=float(np.trace(projected)**2/(3*np.trace(projected@projected)))
    np.testing.assert_allclose(pg['eps'],epsilon,atol=1e-10)
    if 'p-GG-corr' in pg:
        gg=stats.f.sf(pg['F'],3*epsilon,3*(len(matrix)-1)*epsilon)
        np.testing.assert_allclose(pg['p-GG-corr'],gg,atol=1e-10)
    for r in conditions['contrasts']:
        a,b=wide[r['A']],wide[r['B']];t=stats.ttest_rel(a,b)
        ci=t.confidence_interval(confidence_level=1-.05/6)
        np.testing.assert_allclose([r['t'],r['p'],r['p_bonf']],[t.statistic,t.pvalue,min(1,6*t.pvalue)],atol=1e-10)
        np.testing.assert_allclose(r['simultaneous_ci'],[ci.low,ci.high],atol=1e-10)
        pairs.append(dict(A=r['A'],B=r['B'],passed=True))
    heading=load(stage/'heading_join.json')
    if not all(r['status']=='EXACT_SOURCE_WINDOW' for r in heading):
        raise ReproductionError('INDEPENDENT_HEADING_JOIN_INCOMPLETE')
    dump(out/'checks.json',dict(aggregation=checked,models=model_checks,condition_anova=True,condition_GG_epsilon=epsilon,condition_pairs=pairs,
        heading_exact_source_window=True,primary_set=sorted(included),all_passed=True,
        stage=dict(path=stage.relative_to(root).as_posix(),seal_sha256=sha(stage/'FINAL_HASHES.json'))))
    dump(out/'run.json',dict(provenance=provenance(),script_sha256=sha(Path(__file__)),oracle_sha256=sha(UNIT/'verification/finger_angle_statistics/oracle.py'),
        original_sources_unchanged=True,source_snapshots=run['source_snapshots']))
    (out/'REPORT.md').write_text('# 獨立核對\n\nDecimal等權平均與集合、另建人內/間設計、block GLS/一維REML profile、Wald/多重比較、AnovaRM/paired CI及heading來源窗核對通過。\n\n主報告：../'+stage.name+'/REPORT.html\n\n實作核對不提升研究方法或因果判定。模型未成功者保留其失敗，不以oracle取代正式模型。\n',encoding='utf-8')


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        verify(root,source(root,str(a.stage.absolute().relative_to(root))),out)
        seal(out);print('INDEPENDENT_ANGLE_SCORE_STAGE_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_INDEPENDENT_ANGLE_SCORE_STAGE');return 1


if __name__=='__main__':raise SystemExit(main())
