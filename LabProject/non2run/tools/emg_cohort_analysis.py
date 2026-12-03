"""Subject-level paired contrasts and compact within-person association models."""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from emg_cohort import MUSCLES,paired_effect


def condition_cells(frame):
    good=frame[frame.status=='VALID_RAW_AMPLITUDE'].copy()
    keys=['subject','score_subject','system','task','muscle','condition','unit']
    return good.groupby(keys,dropna=False).agg(rms=('rms','mean'),
        n_trials=('trial','size'),trial_ids=('trial',lambda x:'|'.join(sorted(x))),
        mean_reference_ratio=('raw_MVC_reference_ratio_percent','mean')).reset_index()


def contrasts(cells):
    pairs=[]; effects=[]
    for (task,muscle),group in cells.groupby(['task','muscle']):
        for condition in ['I','DA','HS']:
            a=group[group.condition=='B']; b=group[group.condition==condition]
            joint=a.merge(b,on=['subject','score_subject','system','task','muscle','unit'],suffixes=('_B','_C'),validate='one_to_one')
            joint['log2_ratio']=np.log2(joint.rms_C/joint.rms_B)
            joint['raw_difference']=joint.rms_C-joint.rms_B
            joint['contrast']=condition+'-B'; pairs.extend(joint.to_dict('records'))
            for system in ['All','Vicon','Cortex']:
                subset=joint if system=='All' else joint[joint.system==system]
                row=dict(task=task,muscle=muscle,contrast=condition+'-B',system=system,
                    subjects='|'.join(sorted(subset.score_subject)),n=len(subset),status='DESCRIPTIVE_ONLY')
                if len(subset)>=3:
                    row.update(paired_effect(subset.log2_ratio),status='EXPLORATORY')
                    if system!='All' and set(subset.unit)=={'V'}:
                        delta=subset.raw_difference.to_numpy()*1e6
                        half=stats.t.ppf(.975,len(delta)-1)*np.std(delta,ddof=1)/np.sqrt(len(delta))
                        row.update(raw_mean_difference_microvolt=float(delta.mean()),
                            raw_difference_ci_low=float(delta.mean()-half),raw_difference_ci_high=float(delta.mean()+half))
                    if len(subset)>=3 and subset.log2_ratio.std()>0:
                        row['difference_shapiro_p']=float(stats.shapiro(subset.log2_ratio).pvalue)
                effects.append(row)
    return pd.DataFrame(pairs),pd.DataFrame(effects)


def fit_within(frame,adjust=True):
    """OLS subject effects; CR1 covariance, t(G-1); exposes data and diagnostics."""
    f=frame.copy(); g=f.subject.nunique()
    if g<6: return dict(status='INSUFFICIENT_SUBJECTS',n_subjects=g,n_trials=len(f)),None
    f['theta_W']=f.angle_mean_degrees-f.groupby('subject').angle_mean_degrees.transform('mean')
    f['log_rms']=np.log(f.rms)
    categorical=['subject']+(['condition'] if adjust else [])
    design=pd.get_dummies(f[categorical].astype(str),drop_first=True,dtype=float)
    X=sm.add_constant(pd.concat([f[['theta_W']].reset_index(drop=True),design.reset_index(drop=True)],axis=1),has_constant='add')
    if np.linalg.matrix_rank(X)<X.shape[1] or len(f)<=X.shape[1]+1:
        return dict(status='RANK_OR_DF_FAILURE',n_subjects=g,n_trials=len(f)),None
    fit=sm.OLS(f.log_rms.to_numpy(),X).fit(cov_type='cluster',cov_kwds=dict(groups=f.subject.to_numpy(),use_correction=True),use_t=False)
    beta=float(fit.params['theta_W']); se=float(fit.bse['theta_W']); df=g-1
    half=float(stats.t.ppf(.975,df)*se); p=float(2*stats.t.sf(abs(beta/se),df)) if se>0 else None
    reduced=X.drop(columns='theta_W')
    angle_res=f.theta_W.to_numpy()-sm.OLS(f.theta_W.to_numpy(),reduced).fit().fittedvalues
    y_res=f.log_rms.to_numpy()-sm.OLS(f.log_rms.to_numpy(),reduced).fit().fittedvalues
    diagnostic=f[['trial','subject','score_subject','system','task','condition','muscle','angle_mean_degrees','rms','theta_W']].reset_index(drop=True)
    diagnostic['angle_partial']=np.asarray(angle_res); diagnostic['log_rms_partial']=np.asarray(y_res)
    diagnostic['fitted']=np.asarray(fit.fittedvalues); diagnostic['residual']=np.asarray(fit.resid)
    influence=sm.OLS(f.log_rms.to_numpy(),X).fit().get_influence()
    diagnostic['leverage']=influence.hat_matrix_diag
    row=dict(status='EXPLORATORY_CR1_T',n_subjects=g,n_trials=len(f),beta_log_per_degree=beta,
        se_cluster=se,ci_low=beta-half,ci_high=beta+half,p=p,p_bonferroni=min(1.,p*32) if p is not None else None,
        percent_change_per_10deg=100*np.expm1(10*beta),percent_ci_low=100*np.expm1(10*(beta-half)),percent_ci_high=100*np.expm1(10*(beta+half)),
        clusters_df=df,residual_df=float(fit.df_resid),design_condition_number=float(np.linalg.cond(X)),
        theta_partial_sd=float(np.std(angle_res,ddof=1)),max_leverage=float(max(influence.hat_matrix_diag)),
        residual_skew=float(stats.skew(fit.resid)),condition_adjusted=adjust,
        subject_effects='fixed; absorbs between-person level and fixed instrument/batch',
        small_cluster_inference='approximate; not confirmatory')
    return row,diagnostic


def associations(frame):
    good=frame[(frame.status=='VALID_RAW_AMPLITUDE')&frame.angle_mean_degrees.notna()].copy()
    results=[]; diagnostics=[]
    for (task,muscle),f in good.groupby(['task','muscle']):
        f=f.reset_index(drop=True)
        for system in ['All','Vicon','Cortex']:
            sub=f if system=='All' else f[f.system==system].reset_index(drop=True)
            row,diag=fit_within(sub)
            row.update(task=task,muscle=muscle,system=system)
            if system=='All' and diag is not None:
                unadj,_=fit_within(sub,False); row['unadjusted_beta']=unadj.get('beta_log_per_degree')
                loo=[]
                for subject in sorted(sub.subject.unique()):
                    one,_=fit_within(sub[sub.subject!=subject].reset_index(drop=True))
                    loo.append(dict(omitted_subject=subject,status=one['status'],beta=one.get('beta_log_per_degree')))
                valid=[x['beta'] for x in loo if x['beta'] is not None]
                row.update(loo_min=min(valid) if valid else None,loo_max=max(valid) if valid else None,loo=loo)
                diagnostics.extend(diag.to_dict('records'))
            results.append(row)
    return pd.DataFrame(results),pd.DataFrame(diagnostics)
