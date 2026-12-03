"""Traditional Chinese report from sealed participant-bearing cohort output."""
import argparse
import html
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'codex-emg-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy import stats
from emg_cohort import MUSCLES,TASK_SECONDS,PARAMETERS
from emg_cohort_analysis import condition_cells,contrasts,associations
from emg_cohort_sensitivity import sensitivities
from emg_cohort_run import save
from reproduction_io import new_archive,seal,verify_archive,source,sha,load,provenance,UNIT

SHORT=['ECR','FCR','TRI','ECU','FDI','ADM','EI','BIC']
ZH=['橈側伸腕肌','橈側屈腕肌','肱三頭肌','尺側伸腕肌','第一背側骨間肌','小指外展肌','示指伸肌','肱二頭肌']
COLORS=dict(B='#343a40',I='#0072b2',DA='#d55e00',HS='#009e73')


def table(frame,cols=None):
    f=frame if cols is None else frame[[c for c in cols if c in frame]]
    return f.to_html(index=False,float_format=lambda x:f'{x:.4g}',escape=True,na_rep='—',border=0)


def figure_save(fig,folder,name):
    fig.savefig(folder/(name+'.png'),dpi=150,bbox_inches='tight')
    fig.savefig(folder/(name+'.svg'),bbox_inches='tight')
    fig.clear()


def plots(frame,cells,effects,diagnostics,folder):
    for task in TASK_SECONDS:
        e=effects[(effects.task==task)&(effects.system=='All')].copy()
        matrix=np.full((8,3),np.nan); text=np.empty((8,3),object)
        for i,m in enumerate(MUSCLES):
            for k,c in enumerate(['I-B','DA-B','HS-B']):
                one=e[(e.muscle==m)&(e.contrast==c)]
                if len(one) and one.iloc[0].get('status')=='EXPLORATORY':
                    x=one.iloc[0]; matrix[i,k]=x.mean_log2_ratio; text[i,k]=f'{x.geometric_ratio:.2f}x\nn={int(x.n)}'
                else: text[i,k]='insufficient'
        fig=Figure(figsize=(7,5)); ax=fig.subplots(); limit=max(.2,float(np.nanmax(abs(matrix))) if np.isfinite(matrix).any() else .2)
        im=ax.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks(range(3),['I / B','DA / B','HS / B']); ax.set_yticks(range(8),SHORT)
        for i in range(8):
            for k in range(3): ax.text(k,i,text[i,k],ha='center',va='center',fontsize=9)
        ax.set_title(task+' | paired muscle pattern (raw RMS)'); fig.colorbar(im,ax=ax,label='Mean within-person log2 ratio')
        figure_save(fig,folder,task+'_B_heatmap')
        fig=Figure(figsize=(13,11)); axes=fig.subplots(4,4,squeeze=False)
        for i,m in enumerate(MUSCLES):
            for k,system in enumerate(['Vicon','Cortex']):
                ax=axes[i//2,2*(i%2)+k]
                f=cells[(cells.task==task)&(cells.muscle==m)&(cells.system==system)&(cells.unit=='V')]
                for subject,g in f.groupby('subject'):
                    p=g.set_index('condition').rms.reindex(['B','I','DA','HS'])*1e6
                    ax.plot(range(4),p,marker='o',ms=3,alpha=.5,lw=.8)
                ax.set_xticks(range(4),['B','I','DA','HS']); ax.set_title(SHORT[i]+' | '+system,fontsize=9)
                ax.set_ylabel('RMS (microvolt)',fontsize=8); ax.tick_params(labelsize=8); ax.grid(alpha=.2)
        fig.suptitle(task+' | absolute activity; each line = one person',fontsize=13); fig.tight_layout()
        figure_save(fig,folder,task+'_absolute_paired')
        fig=Figure(figsize=(12,8)); axes=fig.subplots(2,4).flat
        for i,(m,ax) in enumerate(zip(MUSCLES,axes)):
            f=e[e.muscle==m]
            for k,c in enumerate(['I-B','DA-B','HS-B']):
                one=f[(f.contrast==c)&(f.status=='EXPLORATORY')]
                if len(one):
                    x=one.iloc[0]; ax.errorbar(k,x.mean_log2_ratio,yerr=[[x.mean_log2_ratio-x.ci_low],[x.ci_high-x.mean_log2_ratio]],fmt='o',color=COLORS[c[:-2]],capsize=3)
            ax.axhline(0,color='gray',lw=.8); ax.set_xticks(range(3),['I-B','DA-B','HS-B']); ax.set_title(SHORT[i]); ax.set_ylabel('log2 ratio, 95% t CI'); ax.grid(alpha=.2)
        fig.suptitle(task+' | participant-level effects; intervals unadjusted'); fig.tight_layout()
        figure_save(fig,folder,task+'_effects')
        fig=Figure(figsize=(13,7)); axes=fig.subplots(2,4).flat
        for i,(m,ax) in enumerate(zip(MUSCLES,axes)):
            d=diagnostics[(diagnostics.task==task)&(diagnostics.muscle==m)] if len(diagnostics) else pd.DataFrame()
            if len(d):
                for condition,color in COLORS.items():
                    g=d[d.condition==condition]; ax.scatter(g.angle_partial,g.log_rms_partial,s=9,alpha=.6,color=color,label=condition)
                beta=np.dot(d.angle_partial,d.log_rms_partial)/np.dot(d.angle_partial,d.angle_partial)
                xx=np.array([d.angle_partial.min(),d.angle_partial.max()]); ax.plot(xx,beta*xx,color='black')
                ax.set_title(f'{SHORT[i]} | n={d.subject.nunique()}, trials={len(d)}')
            else: ax.text(.5,.5,'insufficient valid data',transform=ax.transAxes,ha='center'); ax.set_title(SHORT[i])
            ax.set_xlabel('Angle residual (degree)'); ax.set_ylabel('log RMS residual'); ax.grid(alpha=.2)
        fig.suptitle(task+' | within-person angle-EMG, adjusted for subject and condition'); fig.tight_layout()
        figure_save(fig,folder,task+'_angle_EMG')
        fig=Figure(figsize=(12,9)); axes=fig.subplots(4,4)
        for i,m in enumerate(MUSCLES):
            d=diagnostics[(diagnostics.task==task)&(diagnostics.muscle==m)] if len(diagnostics) else pd.DataFrame()
            a,b=axes[i//2,2*(i%2)],axes[i//2,2*(i%2)+1]
            if len(d):
                a.scatter(d.fitted,d.residual,s=7,alpha=.5); a.axhline(0,color='gray'); a.set_xlabel('fitted log RMS'); a.set_ylabel('residual')
                q=stats.probplot(d.residual,dist='norm'); b.scatter(q[0][0],q[0][1],s=7); b.plot(q[0][0],q[1][1]+q[1][0]*q[0][0],color='gray')
                b.set_xlabel('normal quantile'); b.set_ylabel('residual quantile')
            a.set_title(SHORT[i]+' residual'); b.set_title(SHORT[i]+' QQ')
        fig.suptitle(task+' | exploratory model diagnostics'); fig.tight_layout()
        figure_save(fig,folder,task+'_diagnostics')


def version_review(rows,out):
    """Check constant per-muscle scaling compatibility; cannot identify its cause."""
    from itertools import combinations
    good=[r for r in rows if r.get('metric')=='mean' and r.get('complete_numeric_trial_candidate')]
    expanded=[]
    for r in good:
        for m,v in zip(MUSCLES,r['vector']):
            expanded.append(dict(subject=r['subject'],task=r['task'],trial=r['trial'],workbook=r['workbook'],muscle=m,value=v,excel_row=r['excel_row']))
    f=pd.DataFrame(expanded); result=[]
    for (subject,task),g in f.groupby(['subject','task']):
        for a,b in combinations(sorted(g.workbook.unique()),2):
            joint=g[g.workbook==a].merge(g[g.workbook==b],on=['subject','task','trial','muscle'],suffixes=('_a','_b'))
            if not len(joint): continue
            for m,s in joint.groupby('muscle'):
                if (s.value_b==0).any(): continue
                ratio=s.value_a.to_numpy()/s.value_b.to_numpy(); median=float(np.median(ratio))
                residual=float(max(abs(ratio-median))/max(1.,abs(median)))
                result.append(dict(subject=subject,task=task,muscle=m,workbook_a=a,workbook_b=b,n_trials=len(s),median_a_div_b=median,
                    ratio_min=float(ratio.min()),ratio_max=float(ratio.max()),max_relative_deviation=residual,
                    exact_values_equal=bool(np.all(s.value_a.to_numpy()==s.value_b.to_numpy())),
                    constant_scale_compatible_1e_8=residual<1e-8,
                    interpretation='SCALING_COMPATIBILITY_ONLY_NOT_CAUSE_OR_VERSION_SELECTION'))
    result=pd.DataFrame(result); result.to_csv(out/'legacy_version_scaling.csv',index=False,encoding='utf-8-sig')
    return result


def run(root,raw,out,validation=None):
    verify_archive(raw); rawseal=sha(raw/'FINAL_HASHES.json')
    save(out/'code_version.json',provenance())
    save(out/'study_decisions.json',dict(date='2026-12-03',source='Researcher reply in this session',
        vicon_first_sample_is_task_start=True,electrode_record='Researcher will supply later',mvc_designated_contraction_interval=None,
        precedence='Vicon task-origin provisional label in raw stage superseded by this explicit confirmation; numeric windows unchanged',
        normalization='No confirmed percent MVC; standardized raw-MVC reference ratio remains provisional'))
    shutil.copyfile(UNIT/'verification/emg_cohort/SPEC.md',out/'SPEC.md')
    for name in ['emg_cohort_analysis.py','emg_cohort_report.py','emg_cohort_sensitivity.py','emg_cohort_validate.py']: shutil.copyfile(UNIT/'tools'/name,out/name)
    evidence=out/'synthetic_verification'; evidence.mkdir()
    for name in ['CHECKS.json','trace_synthetic.json','VERIFY.md','verify_synthetic.py','inputs.py']:
        p=UNIT/'verification/emg_cohort'/name
        if p.is_file():shutil.copyfile(p,evidence/name)
    shutil.copyfile(UNIT/'tests/test_emg_cohort.py',evidence/'test_emg_cohort.py')
    validation_ref=None
    if validation:
        verify_archive(validation); validation_ref=dict(path=validation.relative_to(root).as_posix(),seal=sha(validation/'FINAL_HASHES.json'),result=load(validation/'run.json'))
        save(out/'independent_validation.json',validation_ref)
    frame=pd.DataFrame(load(raw/'trial_channel_results.json'))
    for col in ['rms','angle_mean_degrees','raw_MVC_reference_ratio_percent','unit']:
        if col not in frame: frame[col]=np.nan
    cells=condition_cells(frame); pairs,effects=contrasts(cells); models,diagnostics=associations(frame)
    sensitivity,angle_sensitivity=sensitivities(frame,effects,models)
    sensitivity.to_csv(out/'paired_sensitivity.csv',index=False,encoding='utf-8-sig')
    angle_sensitivity.to_csv(out/'angle_sensitivity.csv',index=False,encoding='utf-8-sig')
    for name,f in [('condition_cells',cells),('paired_subject_contrasts',pairs),('paired_effects',effects),('angle_models',models.drop(columns='loo',errors='ignore')),('angle_model_diagnostics',diagnostics)]:
        f.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    save(out/'angle_leave_one_out.json',models[['task','muscle','system','loo']].where(pd.notna(models[['task','muscle','system','loo']]),None).to_dict('records'))
    good=frame[frame.status=='VALID_RAW_AMPLITUDE'].copy()
    count_rows=[]
    for (sub,task),g in frame.groupby(['score_subject','task']):
        v=g[g.status=='VALID_RAW_AMPLITUDE']; p=pairs[(pairs.score_subject==sub)&(pairs.task==task)]
        a=v[v.angle_mean_degrees.notna()]
        count_rows.append(dict(subject=sub,system=g.system.iloc[0],task=task,expected_trials=g.trial.nunique(),
            any_valid_channel_trials=v.trial.nunique(),all_8_valid_trials=int(v.groupby('trial').size().eq(8).sum()),
            valid_trial_channels=len(v),angle_EMG_trial_channels=len(a),angle_EMG_trials=a.trial.nunique(),
            B_contrast_muscle_pairs=len(p),paired_I_muscles=int((p.contrast=='I-B').sum()),
            paired_DA_muscles=int((p.contrast=='DA-B').sum()),paired_HS_muscles=int((p.contrast=='HS-B').sum()),
            confirmed_percent_MVC_trials=0))
    counts=pd.DataFrame(count_rows); counts.to_csv(out/'subject_task_availability.csv',index=False,encoding='utf-8-sig')
    audit=root/'6.Reproducibility/emg_source_completeness_20261203_02'
    verify_archive(audit); auditseal=sha(audit/'FINAL_HASHES.json')
    versions=version_review(load(audit/'summary_row_lineage.json'),out)
    folder=out/'figures'; folder.mkdir(); plots(frame,cells,effects,diagnostics,folder)
    overall=effects[(effects.system=='All')&(effects.status=='EXPLORATORY')]
    primary=models[(models.system=='All')&(models.status=='EXPLORATORY_CR1_T')]
    summary=dict(valid_trials_any_channel=good.trial.nunique(),all_8_valid_trials=int(good.groupby('trial').size().eq(8).sum()),
        valid_channel_records=len(good),subjects_with_raw_amplitude=good.subject.nunique(),
        valid_angle_trial_channels=int(good.angle_mean_degrees.notna().sum()),
        contrasts_estimated=len(overall),contrast_bonferroni_below_005=int((overall.p_bonferroni<.05).sum()),
        angle_models_estimated=len(primary),angle_bonferroni_below_005=int((primary.p_bonferroni<.05).sum()),
        formal_percent_MVC_available=False)
    save(out/'summary.json',summary)
    reject=frame[frame.status!='VALID_RAW_AMPLITUDE'].groupby(['score_subject','task','muscle','reason'],dropna=False).size().reset_index(name='n')
    reject.to_csv(out/'exclusion_reasons.csv',index=False,encoding='utf-8-sig')
    # Keep every selected MVC channel, the rejected candidates, and clocks distinct.
    mvc=pd.DataFrame(load(raw/'mvc_selected_candidates.json'))
    channel_map=good.groupby(['score_subject','system','muscle','raw_channel','unit'],dropna=False).agg(
        valid_trial_channels=('trial','size'),fs_min=('rate_hz','min'),fs_max=('rate_hz','max')).reset_index()
    mvc_rows=[]
    for _,r in mvc.iterrows():
        mvc_rows.append(dict(subject=r.subject,system=r.system,muscle=r.muscle,raw_channel=r.raw_channel,
            reference_path=r.path,reference_sha256=r.source_sha256,reference_value=r.reference['value'],
            reference_raw_start=r.reference['raw_start'],reference_raw_stop=r.reference['raw_stop'],unit=r.unit,
            normalization_confidence='PROVISIONAL_RAW_REFERENCE_ONLY',electrode_confidence='NAMED_CHANNEL_ONLY_PENDING_RECORD',
            synchronization_confidence='CONFIRMED_COMMON_RECORDING_AND_TASK_ZERO' if r.system=='Vicon' else 'PROVISIONAL_TRIGGER_AND_CSV_CLOCK'))
    pd.DataFrame(mvc_rows).to_csv(out/'subject_channel_mvc_sync.csv',index=False,encoding='utf-8-sig')
    channel_map.to_csv(out/'channel_rates_units.csv',index=False,encoding='utf-8-sig')
    # Post hoc amplitude flag only; never used for exclusion or re-estimation.
    logs=np.log(good.rms); centers=logs.groupby([good.subject,good.task,good.muscle]).transform('median')
    deviations=abs(logs-centers); mad=deviations.groupby([good.subject,good.task,good.muscle]).transform('median')
    good['within_person_amplitude_flag']=(deviations>3.5*1.4826*mad)&(mad>0)
    flags=good.assign(reference_ratio_gt100=good.raw_MVC_reference_ratio_percent>100).groupby(['score_subject','task','muscle']).agg(
        valid=('trial','size'),possible_flatline=('possible_flatline','sum'),high_reference_ratio=('reference_ratio_gt100','sum'),
        unusual_amplitude_flags=('within_person_amplitude_flag','sum'),zero_fraction_max=('zero_fraction','max'),peak_to_rms_max=('peak_to_rms','max'),rms_min=('rms','min'),rms_max=('rms','max')).reset_index()
    flags.to_csv(out/'signal_flags.csv',index=False,encoding='utf-8-sig')
    legacy=pd.DataFrame(load(audit/'summary_row_lineage.json'))
    old=[dict(trial=r['trial'],workbook=r['workbook'],sheet=r['sheet'],excel_row=r['excel_row'],
        comparison_status='METHOD_DIFFERENT_NOT_NUMERICALLY_VALIDATED',
        reason='Old envelope/notch/resampling/window/MVC provenance differs or unresolved; new endpoint is raw RMS')
        for r in load(audit/'summary_row_lineage.json') if r.get('metric')=='mean' and r.get('complete_numeric_trial_candidate')]
    save(out/'legacy_comparability.json',old)
    significant=overall[overall.p_bonferroni<.05]
    if len(significant): conclusion=table(significant,['task','muscle','contrast','n','geometric_ratio','ratio_ci_low','ratio_ci_high','p_bonferroni'])
    else: conclusion='<p>96 個預定 B 對比在 Bonferroni 校正後，沒有足以支持差異的結果；這不表示活動相同。下表與圖仍提供探索性方向與區間。</p>'
    angle_significant=primary[primary.p_bonferroni<.05]
    if len(angle_significant): angle_conclusion=table(angle_significant,['task','muscle','n_subjects','n_trials','percent_change_per_10deg','percent_ci_low','percent_ci_high','p_bonferroni'])
    else: angle_conclusion='<p>32 個預定角度斜率在 Bonferroni 校正後未形成明確證據。人內散點、效果量與逐人留一結果保留，不把未顯著解讀為無關聯。</p>'
    suggestive=primary[(primary.ci_low>0)|(primary.ci_high<0)]
    if len(suggestive): angle_conclusion+='<p>以下方向的未校正95%區間未跨零，僅列為後續待檢線索，均須連同上面的多重比較結果解讀：</p>'+table(suggestive,['task','muscle','n_subjects','n_trials','percent_change_per_10deg','percent_ci_low','percent_ci_high','p_bonferroni'])
    task_sections=[]
    for task in TASK_SECONDS:
        e=overall[overall.task==task]; m=primary[primary.task==task]
        # Descriptive extremes are labelled and all endpoints remain visible.
        extremes=[]
        for contrast,g in e.groupby('contrast'):
            h=g.iloc[np.argmax(abs(g.mean_log2_ratio.to_numpy()))]
            extremes.append(dict(contrast=contrast,muscle=h.muscle,n=int(h.n),ratio=h.geometric_ratio,low=h.ratio_ci_low,high=h.ratio_ci_high,corrected_p=h.p_bonferroni))
        task_sections.append(f'<h2>{task}</h2><p>下列最大方向僅為按已觀測效果挑出的描述，不能當成額外檢定或已證實改變。</p>'+table(pd.DataFrame(extremes))+
            f'<img src="figures/{task}_B_heatmap.png"><img src="figures/{task}_effects.png"><img src="figures/{task}_absolute_paired.png">'+
            '<details><summary>全部 B 對照與儀器敏感度</summary>'+table(effects[effects.task==task].drop(columns=['subjects'],errors='ignore'))+'</details>'+
            f'<h3>同一人夾角與 EMG</h3><img src="figures/{task}_angle_EMG.png">'+table(m,['muscle','n_subjects','n_trials','percent_change_per_10deg','percent_ci_low','percent_ci_high','p','p_bonferroni','unadjusted_beta','loo_min','loo_max'])+
            f'<details><summary>模型診斷</summary><img src="figures/{task}_diagnostics.png">'+table(m,['muscle','theta_partial_sd','design_condition_number','max_leverage','residual_skew','residual_df','clusters_df'])+'</details>')
    s12=versions[~versions.exact_values_equal]
    text='''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>Asymmetry 十二人 EMG 探索</title>
<style>body{font-family:"Microsoft JhengHei",sans-serif;max-width:1450px;margin:32px auto;padding:0 24px;color:#192838;line-height:1.65}h1,h2{color:#174a64}table{border-collapse:collapse;font-size:12px;display:block;overflow:auto;max-height:680px}td,th{padding:7px;border:1px solid #d8e0e5;white-space:nowrap}th{background:#e8f0f3;position:sticky;top:0}img{max-width:100%;height:auto}.notice{border-left:5px solid #d97b20;background:#fff3df;padding:14px}a{color:#006e9d}details{margin:18px 0}</style>
<h1>Asymmetry：十二人一致原始 EMG 探索</h1><p>2026-12-03；探索性再分析。研究者已確認 Vicon 第一樣本為任務起點，未指定 MVC 有效收縮時段；電極／接線紀錄待補。本輪不分析成績，也不以成績缺值排除 EMG。</p>'''
    text+=f'<h2>先回答研究問題</h2><p>已對全部 480 筆錄製、十二人、八肌群使用相同明列規格嘗試處理；有效原始振幅涵蓋 {summary["subjects_with_raw_amplitude"]} 人、{summary["valid_trials_any_channel"]} 筆至少一通道、{summary["all_8_valid_trials"]} 筆八通道皆通過。以下可用人數隨任務／肌群／比較改變，沒有為湊十二人放寬規則。</p>'
    text+='<h3>I、DA、HS 相對 B</h3>'+conclusion+'<h3>夾角的人內變化</h3>'+angle_conclusion
    text+='<div class="notice">結果是具名通道的活動模式探索，肌群名稱仍待電極紀錄核對。沒有已確認方法的正式 %MVC；raw_MVC_reference_ratio_percent 是一致原始 MVC 候選參考比值。不能將八肌群相加稱總負荷、推論肌力比例或由關聯宣稱因果。</div>'
    text+='<h2>十二人各有多少可用資料</h2><p>有效筆數以原始錄製為單位；trial_channels 是錄製×肌群，不能當作獨立受試者。B_contrast_muscle_pairs 是該人可參與的肌群×B對比數；最大24。角度缺失只影響角度關聯。</p>'+table(counts)
    text+='<p>主分析容許同條件少於預期的有效試次，列出每格試次集合與筆數；這可能受條件相關缺失影響。另做每條件全部預期試次皆有效的敏感度，不用該結果改選主分析。</p>'
    text+='<h2>方法、證據與可信度</h2><p>主振幅為原取樣率二階 Butterworth 20/.802–450/.802 Hz 雙向帶通後的整段 RMS；odd pad15，不重取樣、不加儀器特有 notch。不補零、不補時間、不截短正式窗。保留整流均值、去頭尾0.5秒及歷史 notch 的敏感度。頻帶是沿用舊程式的暫定方法，並非已核可生理標準。GridShot 150秒，其他20秒。</p>'
    text+='<p>Vicon 由 C3D 具名通道與 UNITS 讀值，與動作共用錄製時鐘且任務起點已確認。Cortex 按分期表完整檔名及原 Trial，S=(start−1)/fm、T=trigger_index/fa、EMG窗=[S−T,S−T+D)。唯一歷史觸發候選仍僅暫定，延遲／漂移未驗；各通道時間欄個別驗證。缺失／非均勻時鐘依事前 .05 sample 契約拒絕，未改用名目時鐘重建。CSV單位只有在同stem HPF具名通道的值於匯出精度內一致時採用，不能等同硬體採集完整性證明。</p>'
    text+='<p>每通道新 MVC 參考為全部有效原始 MVC 候選中最大完整0.5秒 RMS，含起訖來源；沒有指定有效收縮時段，峰值可能含假訊號，因此比值只作敏感度。選中參考的品質旗標仍需人工回查；>100%不排除。未沿用舊工作簿最後列或公式cache當正式分母。</p>'
    text+='<p>每人／任務／條件先等權平均有效試次。主B效果=mean_subject[log2(condition_RMS/B_RMS)]，95% t區間以人為單位；精確雙側sign-flip檢定依人內差異符號對稱假設，非已知隨機分派證明。96比較Bonferroni；圖示區間未作多重比較校正。儀器分層、leave-one-person範圍與完整配對值另存。</p>'
    text+='<p>夾角以封存四點三維角的相同motion hash、start及duration配對，不依成績；log(RMS) ~ subject固定截距 + condition + theta_W。theta_W為人內中心化角度，人間差異由subject截距吸收；CR1受試者cluster sandwich、t(G−1)區間，至少6人且滿秩。32主斜率Bonferroni，另列未調條件、儀器分層、逐人留一及殘差／QQ診斷。小樣本cluster區間仍近似，非確認性推論；影響點只揭露不刪除。</p>'
    text+='<p>四任務分開。儀器與受試者／批次固定混淆，固定截距可吸收水準差異但不能識別儀器、貼點、增益或批次的獨立效果，也無法完全排除條件順序／疲勞混淆。Cortex未驗同步者只能解讀為暫定同期任務窗的關聯，不做逐點或時序因果分析。</p>'
    text+='<p>通道讀值依據：<a href="https://www.c3d.org/HTML/Documents/analogscale.htm">C3D SCALE</a>、<a href="https://www.c3d.org/HTML/Documents/analogoffset.htm">OFFSET</a>；濾波API依<a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html">SciPy</a>。這些文件支持實作語意，不能替實驗方法簽核。</p>'
    text+='<h3>肌群縮寫</h3>'+table(pd.DataFrame(dict(short=SHORT,muscle=MUSCLES,chinese=ZH)))
    text+=''.join(task_sections)
    sens_summary=sensitivity[(sensitivity.system=='All')&(sensitivity.status=='EXPLORATORY')].groupby('sensitivity').agg(
        effects=('n','size'),min_n=('n','min'),max_n=('n','max'),largest_absolute_log2_change=('log2_difference_from_main',lambda x:np.max(abs(x)))).reset_index()
    text+='<h2>處理與缺失敏感度</h2><p>下列均為敏感度，不增加確認性發現。主分析沿用全正式窗；另外檢查歷史儀器notch、去頭尾0.5秒、整流均值、新MVC候選比值及完整條件試次集合。固定的受試者×肌群MVC分母在B比值與subject固定截距的log模型中抵消；這能降低主比較對分母的依賴，但不能驗證正式 %MVC 或肌群間肌力比例。</p>'+table(sens_summary)+'<p>未指定生理異常上限；振幅旗標為同人／任務／肌群 log RMS 偏離中位數 >3.5×1.4826×MAD 的事後回查線索，沒有據此排除或重估。</p>'
    text+='<h2>排除理由、訊號品質與 MVC</h2>'+table(reject)+'<details><summary>訊號旗標；無ADC rail證據不宣稱已證實截幅</summary>'+table(flags)+'</details><details><summary>十二人通道／MVC／同步對照</summary>'+table(pd.DataFrame(mvc_rows))+'</details>'
    text+='<h2>舊版本差異回查</h2><p>未選任一舊版補入新結果。相同來源、相同舊mean指標的逐肌群版本比值，另檢查是否可由固定乘數描述。固定乘數相容也只能提示分母或增益／處理倍率，不能證明MVC分母；比值隨試次改變則單一固定分母不能單獨解釋。舊版確切區段、處理路徑與分母來源未被證實，全部列METHOD_DIFFERENT，不將新RMS與舊平滑振幅作等同驗證。MedFreq未當中位頻率使用。</p>'+table(s12)
    if len(s12):
        compatible=bool(s12.constant_scale_compatible_1e_8.all())
        text+='<p>本輪實測：有差異的舊mean列'+('全部' if compatible else '並非全部')+'符合每肌群固定乘數（最大相對偏差門檻1e−8，僅數值診斷）。固定乘數若同時套用B與其他條件會在比值中抵消；不能由此確認當年分母或區段。</p>'
    if validation_ref:
        v=validation_ref['result']
        text+=f'<h2>實作與來源驗證</h2><p>合成基線六項檢查與五種錯誤突變見 <a href="synthetic_verification/CHECKS.json">CHECKS</a>；另以 ezc3d 獨立核對十二人各一個依最小檔案規則選取的來源，與 BA 濾波／區段比對，共 {v["passed"]}/{v["checks"]} 項通過。全部實際輸入重新核對hash不變。此獨立核對不是每條真實波形的第二次完整重算，也不核可同步硬體或MVC方法。<a href="../{validation.name}/independent_checks.json">獨立證據</a></p>'
    text+='<h2>可重跑與追溯檔案</h2><p>原始處理階段：<a href="../'+raw.name+'/trial_channel_results.csv">逐試次×肌群結果</a>、<a href="../'+raw.name+'/trial_lineage.json">區段與同步來源鏈</a>、<a href="../'+raw.name+'/mvc_candidates.json">全部MVC候選與拒絕</a>、<a href="../'+raw.name+'/inputs_before.json">輸入hash</a>。本階段：'
    for name in ['subject_task_availability.csv','paired_subject_contrasts.csv','paired_effects.csv','paired_sensitivity.csv','angle_sensitivity.csv','condition_cells.csv','angle_models.csv','angle_model_diagnostics.csv','angle_leave_one_out.json','subject_channel_mvc_sync.csv','channel_rates_units.csv','signal_flags.csv','exclusion_reasons.csv','legacy_version_scaling.csv','study_decisions.json','SPEC.md','run.json','code_version.json']:
        text+=f'<a href="{name}">{name}</a> · '
    text+='</p><p>重跑命令見程式庫 verification/emg_cohort/README.md；每次必須使用全新目的地。原始檔與既有成功／INCOMPLETE階段不改寫，輸入hash與上游seal前後核對。</p></html>'
    (out/'REPORT.html').write_text(text,encoding='utf-8')
    verify_archive(raw,rawseal)
    verify_archive(audit,auditseal)
    if validation_ref:verify_archive(validation,validation_ref['seal'])
    save(out/'run.json',dict(status='EXPLORATORY_REPORT_COMPLETE',raw_stage=raw.relative_to(root).as_posix(),raw_seal_sha256=rawseal,
        source_invariance=True,formal_percent_MVC=False,summary=summary,parameters=PARAMETERS,independent_validation=validation_ref))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',required=True); p.add_argument('--raw-stage',required=True);p.add_argument('--output',required=True);p.add_argument('--validation-stage');a=p.parse_args()
    root=Path(a.data_root).resolve(); out=new_archive(root,Path(a.output))
    try: run(root,source(root,a.raw_stage),out,source(root,a.validation_stage) if a.validation_stage else None);seal(out);print('SEALED_EMG_EXPLORATORY_REPORT')
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_REPORT_SEE_FAILURE');return 1
    return 0


if __name__=='__main__':sys.exit(main())
