"""Traditional Chinese audit report and PNG/SVG figures for secondary endpoints."""
from __future__ import annotations

import html
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy import stats
from PIL import Image, ImageStat
from angle_emg_score_report import matplotlib, font_manager, Figure, person_plot, tab, fmt, NAMES
from angle_emg_score import CONDITIONS, prepare_model
from emg_condition_figures import COLORS
from reproduction_io import load, sha


def figure_save(fig,folder,name):
    fig.savefig(folder/(name+'.png'),dpi=180,bbox_inches='tight',facecolor='white')
    fig.savefig(folder/(name+'.svg'),bbox_inches='tight',facecolor='white')
    fig.clear()


def panel_picture(name,caption):
    return f'<figure><a href="figures/{name}.svg"><img loading="lazy" src="figures/{name}.png" alt="{html.escape(caption)}"></a><figcaption>{html.escape(caption)}；點圖開 SVG。</figcaption></figure>'


def make_plots(out,base,frame,muscles,tables,models):
    fonts={f.name for f in font_manager.fontManager.ttflist}
    if 'Microsoft JhengHei' not in fonts:raise ValueError('TRADITIONAL_CHINESE_FONT_REQUIRED')
    matplotlib.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'font.size':9,
        'svg.fonttype':'none','axes.unicode_minus':True,'axes.spines.top':False,'axes.spines.right':False})
    folder=out/'figures';folder.mkdir();pictures=[]
    def finish(fig,name):figure_save(fig,folder,name);pictures.append(name)
    main=tables['flow_counts'];main=main[main.analysis=='A']
    fig=Figure(figsize=(14,5));ax=fig.subplots();x=np.arange(len(main));w=.24
    for offset,column,color,label in ((-w,'recording_universe','#888888','錄製母集合'),(0,'source_endpoint_valid','#009E73','端點有效'),(w,'n_observations','#0072B2','A模型納入')):
        bars=ax.bar(x+offset,main[column],w,color=color,label=label)
        ax.bar_label(bars,fontsize=8)
    ax.set_xticks(x,[f'{r.task}\n{r.endpoint}\n{r.n_subjects}人／{r.n_observations}筆' for r in main.itertuples()])
    ax.set_ylabel('錄製筆數');ax.set_title('來源與納入｜四任務分開；端點缺失互不影響；條件 B／I／DA／HS')
    ax.legend(ncol=3,frameon=False);fig.tight_layout();finish(fig,'source_flow')
    diagnostic=tables['model_diagnostics']
    for row in main.itertuples():
        task,endpoint=row.task,row.endpoint;unit='百分點' if endpoint=='accuracy' else '擊殺數'
        prefix=task+'__'+endpoint;raw=base[base.task==task]
        sub=raw.dropna(subset=['angle',endpoint])
        name=prefix+'__A_within'
        person_plot(folder,name,sub,'angle',endpoint,task+'｜中指—無名指夾角與'+endpoint,
            '夾角−個人平均（度）',endpoint+'−個人平均（'+unit+'）');pictures.append(name)
        for i,muscle in enumerate(muscles,1):
            sub=frame[(frame.task==task)&(frame.muscle==muscle)].dropna(subset=['angle','emg',endpoint])
            name=prefix+'__C_within_'+str(i)
            person_plot(folder,name,sub,'emg',endpoint,task+'｜'+NAMES[muscle]+'｜EMG與'+endpoint,
                'log₂(RMS/B)−個人平均',endpoint+'−個人平均（'+unit+'）');pictures.append(name)
        keys=[prefix+'__A__0']+[prefix+'__C__'+str(i) for i in range(1,4)]
        fig=Figure(figsize=(13,9));axes=fig.subplots(2,2).ravel()
        for ax,key in zip(axes,keys):
            model=models[key];focus='angle' if '__A__' in key else 'emg'
            d=diagnostic[diagnostic.model_key==key]
            if model['status']=='EXPLORATORY_CR1_T':
                for condition in CONDITIONS:
                    q=d[d.condition==condition]
                    ax.scatter(q[focus+'_partial'],q[focus+'_y_partial'],color=COLORS[condition],s=17,alpha=.7,label=condition)
                c=model['coefficients'][focus+'_W'];x=np.linspace(d[focus+'_partial'].min(),d[focus+'_partial'].max(),100)
                band=np.array([x*c['ci_low'],x*c['ci_high']]);ax.fill_between(x,band.min(0),band.max(0),color='#777777',alpha=.15)
                ax.plot(x,x*c['estimate'],c='#222222',lw=1)
            else:ax.text(.5,.5,'不可估計\n'+model.get('reason',''),ha='center',transform=ax.transAxes)
            ax.axhline(0,c='#cccccc',lw=.6)
            ax.set_xlabel('個人／條件調整後 '+('夾角（度）' if focus=='angle' else 'log₂(RMS/B)；另調整夾角'))
            ax.set_ylabel('調整後 '+endpoint+'（'+unit+'）')
            label='A：夾角' if focus=='angle' else 'C：'+NAMES[muscles[int(key[-1])-1]]
            ax.set_title(label+f"｜{model['n_subjects']}人／{model['n_observations']}筆")
        axes[0].legend(ncol=4,fontsize=8,frameon=False)
        fig.suptitle(task+'｜'+endpoint+'｜模型調整後部分關聯\n線只畫實際殘差範圍；帶為斜率95%區間，非個別預測區間')
        fig.tight_layout(rect=(0,0,1,.93));finish(fig,prefix+'__partial_adjusted')
        fig=Figure(figsize=(13,12));axes=fig.subplots(4,2)
        for i,key in enumerate(keys):
            d=diagnostic[diagnostic.model_key==key];model=models[key]
            if model['status']=='EXPLORATORY_CR1_T':
                for condition in CONDITIONS:
                    q=d[d.condition==condition];axes[i,0].scatter(q.fitted,q.residual,c=COLORS[condition],s=14,label=condition)
                axes[i,0].axhline(0,c='#555555',lw=.7)
                (theory,ordered),(slope,intercept,_) = stats.probplot(d.residual)
                axes[i,1].scatter(theory,ordered,s=14);axes[i,1].plot(theory,intercept+slope*theory,c='#888888')
            label='A' if i==0 else 'C '+NAMES[muscles[i-1]]
            axes[i,0].set(title=label+f"｜{model['n_subjects']}人／{model['n_observations']}筆",xlabel='樣本內擬合值（'+unit+'）',ylabel='殘差（'+unit+'）')
            axes[i,1].set(xlabel='常態理論分位',ylabel='殘差分位（'+unit+'）')
        axes[0,0].legend(ncol=4,fontsize=7,frameon=False)
        fig.suptitle(task+'｜'+endpoint+'｜殘差與QQ；QQ僅診斷，不要求端點本身常態')
        fig.tight_layout(rect=(0,0,1,.96));finish(fig,prefix+'__diagnostics')
        fig=Figure(figsize=(12,8));axes=fig.subplots(2,2).ravel()
        for ax,key in zip(axes,keys):
            l=tables['leave_one_subject_out'];l=l[l.model_key==key]
            valid=l[l.status=='EXPLORATORY_CR1_T'];factor=5 if '__A__' in key else math.log2(1.1)
            idx=np.arange(len(valid));ax.errorbar(valid.estimate*factor,idx,
                xerr=np.vstack([(valid.estimate-valid.ci_low)*factor,(valid.ci_high-valid.estimate)*factor]),fmt='o',ms=4,c='#0072B2',capsize=2)
            ax.set_yticks(idx,valid.omitted_subject);ax.axvline(0,c='#888888',lw=.7)
            model=models[key]
            ns=sorted(valid.n_subjects.unique());obs=sorted(valid.n_observations.unique())
            ax.set_title(('A' if '__A__' in key else 'C '+NAMES[muscles[int(key[-1])-1]])+
                f"｜原{model['n_subjects']}人／{model['n_observations']}筆\n移除後 {ns}人／{obs}筆",fontsize=9)
            ax.set_xlabel(('每5度' if '__A__' in key else 'RMS每增加10%')+'差（'+unit+'）')
            ax.set_ylabel('被移除受試者；重估各集合中心化')
        fig.suptitle(task+'｜'+endpoint+f'｜逐人移除95%CI；原A {row.n_subjects}人／{row.n_observations}筆\n各C及重估樣本數詳見逐人移除表；條件B／I／DA／HS')
        fig.tight_layout(rect=(0,0,1,.92));finish(fig,prefix+'__leave_one_out')
        fig=Figure(figsize=(12,4));axes=fig.subplots(1,2)
        for condition in CONDITIONS:
            q=raw[raw.condition==condition].dropna(subset=[endpoint])
            axes[0].hist(q[endpoint],bins=12,alpha=.45,color=COLORS[condition],label=condition)
            for subject,g in q.groupby('subject'):
                axes[1].scatter([condition]*len(g),g[endpoint],color=COLORS[condition],s=12,alpha=.5)
        axes[0].set(xlabel=endpoint+'（'+unit+'）',ylabel='錄製筆數');axes[0].legend(ncol=4,frameon=False)
        axes[1].set(xlabel='條件（B為參考）',ylabel=endpoint+'（'+unit+'）')
        fig.suptitle(task+'｜'+endpoint+f'｜來源描述：{raw.loc[raw[endpoint].notna(),"subject"].nunique()}人／{raw[endpoint].notna().sum()}筆；未調整')
        fig.tight_layout(rect=(0,0,1,.9));finish(fig,prefix+'__distribution')
    summary=tables['model_summary']
    for endpoint in ('accuracy','hittcount'):
        for label in ('A','C'):
            f=summary[(summary.endpoint==endpoint)&(summary.analysis==label)]
            fig=Figure(figsize=(12,max(4,len(f)*.48+2)));ax=fig.subplots()
            for i,r in enumerate(f.itertuples()):
                if r.status=='EXPLORATORY_CR1_T':
                    ax.plot([r.scaled_simultaneous_ci_low,r.scaled_simultaneous_ci_high],[i,i],c='#cccccc',lw=4)
                    ax.plot([r.scaled_ci_low,r.scaled_ci_high],[i,i],c='#0072B2',lw=2)
                    ax.scatter(r.scaled_estimate,i,c='#0072B2',s=30)
                else:ax.text(0,i,'不可估計')
            ax.set_yticks(range(len(f)),[r.task+('｜'+NAMES[r.muscle] if label=='C' else '')+f'｜{r.n_subjects}人/{r.n_observations}筆' for r in f.itertuples()])
            ax.axvline(0,c='#555555',lw=.8);ax.invert_yaxis()
            ax.set_xlabel(('每5度' if label=='A' else 'RMS每增加10%')+'差（'+('百分點' if endpoint=='accuracy' else '擊殺數')+'）')
            ax.set_title(label+'｜'+endpoint+'｜點估計與95%區間\n藍＝單項95%CI；灰＝固定家族同時95%CI；條件B／I／DA／HS')
            fig.tight_layout();finish(fig,endpoint+'__'+label+'__coefficients')
    return pictures


def result_sentences(tables):
    answers=[];summary=tables['model_summary'];loo=tables['leave_one_subject_out'];sensitivity=tables['sensitivity']
    for r in summary.itertuples():
        name=f'{r.task}／{r.endpoint}／'+('A夾角' if r.analysis=='A' else 'C'+NAMES[r.muscle])
        if r.status!='EXPLORATORY_CR1_T':answers.append(name+'：不可估計，'+str(r.reason)+'。');continue
        l=loo[(loo.model_key==r.model_key)&(loo.status=='EXPLORATORY_CR1_T')]
        s=sensitivity[(sensitivity.model_key==r.model_key)&sensitivity.status.isin(['EXPLORATORY_CR1_T','EXPLORATORY_PPML_CR1_T'])]
        same=int((~l.direction_reversed).sum());opposite=int(s.direction_reversed.sum())
        evidence=('單項95%區間不跨0' if r.ci_low*r.ci_high>0 else '單項95%區間跨0，方向及大小仍不確定')
        adjusted=('固定家族校正後仍有關聯線索' if r.p_bonferroni<.05 else '固定家族校正後證據不足')
        answers.append(name+f'：{r.effect_step}伴隨 {fmt(r.scaled_estimate)} {r.unit}差，95%CI [{fmt(r.scaled_ci_low)}, {fmt(r.scaled_ci_high)}]；'
            f'{r.n_subjects}人／{r.n_observations}筆。{evidence}；{adjusted}（Bonferroni p={fmt(r.p_bonferroni)}）。'
            f'逐人移除 {same}/{len(l)} 次保留方向；可估敏感度 {len(s)} 項中 {opposite} 項反向。')
    return answers


def make_report(out,base,frame,muscles,tables,models,stages,pictures=None):
    reused=pd.read_csv(out/'reused_score_B/model_summary.csv')
    if not {'scaled_beta','scaled_ci_low','scaled_ci_high','estimate'}.issubset(reused.columns):
        raise ValueError('REUSED_SCORE_SUMMARY_SCHEMA_UNSUPPORTED')
    pictures=make_plots(out,base,frame,muscles,tables,models) if pictures is None else pictures
    answers=result_sentences(tables);summary=tables['model_summary'];comparison=[]
    for r in summary.itertuples():
        old=reused[(reused.task==r.task)&(reused.analysis==r.analysis)&(reused.muscle==r.muscle)]
        if len(old) and r.status=='EXPLORATORY_CR1_T' and old.iloc[0].status=='EXPLORATORY_CR1_T':
            s=old.iloc[0]
            comparison.append(dict(task=r.task,analysis=r.analysis,muscle=r.muscle,endpoint=r.endpoint,
                new_estimate=r.scaled_estimate,new_ci_low=r.scaled_ci_low,new_ci_high=r.scaled_ci_high,new_unit=r.unit,
                Score_estimate=s.scaled_beta,Score_ci_low=s.scaled_ci_low,Score_ci_high=s.scaled_ci_high,
                same_direction=bool(r.estimate*s.estimate>0),new_people=r.n_subjects,new_observations=r.n_observations,
                Score_people=s.n_subjects,Score_observations=s.n_observations))
    comp=pd.DataFrame(comparison);comp.to_csv(out/'Score_comparison_descriptive.csv',index=False,encoding='utf-8-sig')
    dictionary=load(out/'endpoint_dictionary.json');coverage=pd.read_csv(out/'source_coverage.csv')
    diag_rows=[]
    for key,m in models.items():
        if '/' in key:continue
        diag_rows.append(dict(model=key,status=m['status'],rank=m.get('rank'),parameters=m.get('parameters'),
            residual_df=m.get('residual_df'),condition_number=m.get('scaled_design_condition_number'),
            angle_VIF=m.get('vif',{}).get('angle'),EMG_VIF=m.get('vif',{}).get('emg'),
            angle_nuisance_explained=m.get('ranges',{}).get('angle',{}).get('nuisance_explained_fraction'),
            angle_partial_SD=m.get('ranges',{}).get('angle',{}).get('partial_sd'),
            fitted_outside_observed_range=m.get('fitted_outside_observed_outcome_range'),max_leverage=m.get('max_leverage'),reason=m.get('reason')))
    pd.DataFrame(diag_rows).to_csv(out/'diagnostic_summary.csv',index=False,encoding='utf-8-sig')
    status=summary.groupby(['analysis','status']).size().reset_index(name='項數')
    aanswers=[a for a,r in zip(answers,summary.itertuples()) if r.analysis=='A']
    canswers=[a for a,r in zip(answers,summary.itertuples()) if r.analysis=='C']
    body=['<h1>Asymmetry：accuracy 與 hittcount 次要探索分析</h1>',
        '<div class="notice"><strong>本輪是在看過 Score 主要結果後展開的次要探索分析。</strong>四任務分開，受試者為獨立單位。'
        '以下是同人關聯，無因果識別；正式MVC、Cortex延遲／漂移與實際計分時長仍未確認。</div>',
        '<h2>先回答研究問題</h2><h3>同一人的夾角變化，是否伴隨 accuracy 或擊殺數差異？</h3>',
        '<p>以下 A 已調整個人固定截距與條件（B參考）。accuracy效果是百分點差，不是相對百分比；hittcount效果是原始擊殺數差，不是命中率或計數比。</p>',
        '<ul>'+''.join('<li>'+html.escape(a)+'</li>' for a in aanswers)+'</ul>',
        '<h3>控制夾角與條件後，哪些 EMG 指標仍有關聯？</h3>',
        '<p>C 每次僅放一個既定肌群。EMG尺度是 log₂(RMS／人內B參考)，每10%RMS增加的原單位差；不是%MVC。</p>',
        '<ul>'+''.join('<li>'+html.escape(a)+'</li>' for a in canswers)+'</ul>',
        '<h3>與既有 Score 是否一致？</h3>',
        '<p>下表只比較同任務、同問題與相同尺度步幅的方向及區間；單位和部分有效集合不同。'
        '同方向提供一致線索，反方向提示不同計分面向；未檢驗端點係數差，不能把顯著／不顯著差別視為效果不同。'
        'accuracy 分子就是擊殺數；三個成績欄位可能來自同一計分過程，不能當三份獨立佐證。</p>',
        tab(comp),'<h3>哪些完成，哪些不可估計？</h3>',tab(status),
        '<p>上方每項列出逐人移除與固定敏感度的方向穩定程度。區間寬或不跨／跨0均不能取代效果大小、缺值與方法限制；不顯著不等於沒有關聯。</p>',
        '<h2>端點定義與資料來源</h2>',
        '<p>研究者已確認四任務 accuracy＝100×擊殺數／開槍數（百分比），hittcount＝擊殺數。'
        '保留原始 hittcount 欄名，未另改成 hitcount。原始開槍總數未取得，未從四捨五入的 accuracy 反推。'
        '計分時長未確認；GridShot150秒與其他20秒只是角度／EMG分析窗，未當成成績時長或offset。</p>',
        tab(pd.DataFrame(dictionary),['task','endpoint','definition','unit','direction','denominator','scoring_time_status','column_present']),
        '<p>來源定義查核保留 Office 原始 XML 位置與文字；PDF缺解析工具、設定影片未轉錄，並未宣稱全面排除其他來源。'
        '本次公式／尺度的確認來自研究者，非由欄名猜測。<a href="document_search.json">本地文件查核與範圍</a>；'
        '<a href="researcher_supplement.json">研究者補充</a>；<a href="endpoint_cell_evidence.json">原始cell／型態／顯示格式</a>。</p>',
        '<h2>來源覆蓋、缺值與納入流程</h2>',tab(coverage),
        '<p>上表是成績來源，不是模型筆數。GridShot／SmallTrack沒有hittcount欄，不在預定6組端點內。'
        '下表按端點和肌群獨立納入；不按Score、其他端點或不需要的EMG缺值刪除。每人至少兩筆、模型至少六人。缺值未填零。</p>',
        tab(tables['flow_counts']),panel_picture('source_flow','來源及A模型納入流程；C詳細流程見上表'),
        '<p>串接沿既驗全域身分×任務×條件×capture試次，逐筆核對工作表／列與原cell，保留原分期Trial與成績試次。'
        'LargeFlick／SmallTrack B 的成績1–3沿capture1–3；GridShot重錄政策不變。'
        '原始正整數標籤保留；歧義不猜配。<a href="endpoint_join_audit.json">本輪串接稽核</a>；'
        '<a href="score_pair_failures.json">來源配對失敗</a>；<a href="unmatched_score_recordings.json">未匹配錄製</a>；'
        '<a href="exclusions.csv">逐筆端點排除</a>。</p>',
        '<h2>模型與推論尺度</h2>',
        '<p>A：端點 ~ 個人固定截距 + 條件 + 人內夾角；C：另加單一肌群的人內EMG。'
        '個人均值在各有效集合重新計算；人間差異由固定截距吸收，另存個人均值與人間描述，不混作人內效應。'
        '條件B為參考；OLS線性條件平均投影、受試者群聚CR1與t(G−1)區間，不把試次當獨立人。'
        '線性端點模型不要求accuracy本身常態，也未假設擊殺數等均變異；但條件平均線性與小群組近似仍有限制。'
        '沒有實際成功／失敗分母，不擬合二項；擊殺數另做Poisson log-mean QMLE敏感度、不設offset。'
        'Poisson敏感度的比值指錄製擊殺數條件均值比，不能混作命中率或每秒率。</p>',
        '<p>A固定家族6項，C固定18項；報單項95%CI、Bonferroni p及家族同時95%CI。不可估項不縮小家族。'
        '既有Score A=4、夾角–EMG B=12、Score C=12家族原樣保留；本輪結果不能升格為確認性。'
        '固定門檻：至少6人、每人2筆、有B與非B、滿秩、正殘差df、VIF&lt;20。沒有因p值切換模型或刪人。</p>',
        '<p>方法依據：<a href="https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_cluster.html">statsmodels 群聚協方差</a>、'
        '<a href="https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html">群組自由度與t推論</a>。'
        '實作驗收不能取代研究者的方法judge，方法維持provisional。</p>',
        tab(summary,['task','endpoint','analysis','muscle','n_subjects','n_observations','scaled_estimate','scaled_ci_low','scaled_ci_high',
                     'unit','effect_step','p','p_bonferroni','scaled_simultaneous_ci_low','scaled_simultaneous_ci_high','status','reason']),
        '<h2>效果量圖</h2>']
    for endpoint in ('accuracy','hittcount'):
        for label in ('A','C'):body.append(panel_picture(endpoint+'__'+label+'__coefficients','原單位效果；條件B參考；藍單項95%CI、灰家族同時95%CI'))
    body += ['<h2>個人內描述與調整模型圖</h2>',
        '<p>個人面板兩軸均減去同一有效集合的個人平均，只顯示原始人內描述，不覆蓋調整模型線。'
        '部分迴歸圖另行呈現個人／條件調整後座標；C再調整夾角。各人描述座標尺度可不同。</p>']
    for r in main_rows(tables):
        prefix=r.task+'__'+r.endpoint;body.append('<h3>'+r.task+'／'+r.endpoint+'</h3>')
        for suffix,caption in [('__distribution','端點原始分布與條件描述'),('__A_within','夾角—端點人內置中描述'),
            *[('__C_within_'+str(i),NAMES[m]+'—端點人內置中描述') for i,m in enumerate(muscles,1)],
            ('__partial_adjusted','調整後部分關聯；斜率區間非個別預測區間')]:body.append(panel_picture(prefix+suffix,caption))
    body += ['<h2>診斷、逐人移除與預定敏感度</h2>',tab(pd.DataFrame(diag_rows)),
        '<p>條件對角度解釋比例、部分角度SD、VIF與設計rank均按集合保存。樣本內擬合超出觀察範圍已計數，'
        '不能把線性模型用作無界外推；圖中線限於實際部分殘差範圍，沒有對不支持的個人條件組合做預測。'
        '逐人移除不依p值選人。固定敏感度包括條件格平均、儀器分層、人內秩、既有EMG notch／去邊／flatline及計數log-mean。'
        '少於六人的分層保持不可估計，原始描述與整合表仍保留。人、儀器與批次不可分離。</p>',
        tab(tables['sensitivity'],['task','endpoint','analysis','muscle','variant','status','n_subjects','n_observations','estimate','ci_low','ci_high','direction_reversed','count_ratio_scaled','count_ratio_ci_low','count_ratio_ci_high','reason']),
        '<p>C另存相同樣本不含EMG的基礎模型。訓練SSE減少或夾角係數縮小只作描述，不是中介、因果或驗證過的預測改善。</p>']
    for r in main_rows(tables):
        prefix=r.task+'__'+r.endpoint
        body.extend([panel_picture(prefix+'__diagnostics','殘差／QQ診斷'),panel_picture(prefix+'__leave_one_out','逐人移除；全部狀態與人數見CSV')])
    body += ['<h2>重用既有角度—EMG與Score主要結果</h2>',
        '<p>角度與EMG來源、錄製集合及既定候選肌群均未改變，故既有角度—EMG分析直接重用，未重新擬合。'
        'Score維持主要結果，數值表逐檔複製比對SHA256；本輪沒有以新端點改選肌群。'
        '肌群候選源於同批B對照排序，仍為探索性選擇；條件B也是各模型參考。</p>',
        '<p><a href="../'+stages['report'].name+'/REPORT.html">既有主要Score與角度—EMG完整報告</a>；'
        '<a href="../emg_condition_activity_20261203_02/REPORT.html">既有EMG主要條件對照</a>；'
        '<a href="reused_score_B/model_summary.csv">未重估的原模型摘要</a>；<a href="reuse_audit.json">逐檔重用雜湊</a>。</p>']
    for p in sorted((out/'reused_score_B/figures').glob('*.png')):
        rel=p.relative_to(out).as_posix()
        body.append(f'<details><summary>既有角度—EMG圖：{p.stem}</summary><figure><a href="{rel[:-4]}.svg"><img loading="lazy" src="{rel}" alt="既有角度與EMG人內圖"></a></figure></details>')
    body += ['<h2>限制與可追溯交付</h2>',
        '<ul><li>實際計分起迄未確認，成績可能涵蓋超出角度／EMG分析窗，不能作20秒或150秒機制推論。</li>'
        '<li>accuracy需要實際開槍分母才能正式建構成功／失敗模型；hittcount雖確認為擊殺數，未確認時長所以不能比較擊殺速率。</li>'
        '<li>正式MVC未建立，原始MVC比值不是正式%MVC；此處使用原始RMS人內B參考。</li>'
        '<li>Cortex延遲與漂移無紀錄；儀器與個人／批次混雜；練習、疲勞及順序等未測量變化仍可能相關。</li>'
        '<li>每任務最多十二人，缺值可能非隨機；群聚CR1/t區間及逐人移除只提供有限小樣本穩健性資訊。</li>'
        '<li>公式與尺度確認是研究者提供；本地文件查核不是完整影音／PDF鑑識，未排除其他原始紀錄存在。</li></ul>',
        '<p>成績檔本輪重新核對全部原cell/value/type/cache/location，不直接沿用前輪bytes變動結論。'
        '其他原始來源維持嚴格SHA256閘門，開始／結束均查核；舊封存不覆寫。</p>']
    links=[('endpoint_dictionary.json','端點定義字典'),('integrated_recordings.csv','可追溯逐錄製整合表'),
        ('integrated_trial_channels.csv','含肌群整合表'),('model_summary.csv','主模型摘要'),('models.json','模型全係數／covariance'),
        ('model_diagnostics.csv','逐列診斷'),('leave_one_subject_out.csv','逐人移除'),('sensitivity.csv','預定敏感度'),
        ('person_means.csv','人間均值'),('between_person_descriptive.csv','另列人間描述'),('Score_comparison_descriptive.csv','Score方向比較'),
        ('SPEC.md','事前規格與定義補充'),('config.json','設定'),('RUN.ps1','執行指令'),('code_version.json','程式與環境版本'),
        ('source_chain.json','來源封存鏈'),('upstream_code_audit.json','上游程式版本查核'),('source_revision_audit.json','成績bytes／cell重驗'),
        ('inputs_before.json','來源前雜湊'),('inputs_after.json','來源後雜湊'),('independent_model_replay.json','獨立模型核對'),
        ('independent_subset_membership.json','獨立集合核對'),('synthetic_checks_and_mutations.json','沿用計算合成突變'),
        ('endpoint_synthetic_checks_and_mutations.json','新端點合成突變'),('output_acceptance.json','產物驗收'),('FINAL_HASHES.json','完整封存雜湊')]
    body.append('<p>'+' · '.join(f'<a href="{p}">{label}</a>' for p,label in links)+'</p>')
    body.append('<p>subsets/包含24個獨立分析子集；code/保存通用程式與合成測試快照。重跑只能建立新目錄；失敗保留INCOMPLETE，全部驗收後才封存。</p>')
    style='body{font-family:"Microsoft JhengHei",sans-serif;max-width:1450px;margin:32px auto;padding:0 24px;color:#182a36;line-height:1.75}h1{line-height:1.4}h2{border-bottom:2px solid #d5e0e8;padding-top:24px}.notice{background:#edf5fb;border-left:5px solid #0072b2;padding:18px}table{border-collapse:collapse;font-size:12px;width:100%}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}th{background:#f0f3f6}.scroll{overflow:auto}img{max-width:100%;height:auto}figure{margin:28px 0}figcaption{font-size:13px;color:#526170}a{color:#0065a3}'
    (out/'REPORT.html').write_text('<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Asymmetry 次要端點探索</title><style>'+style+'</style><body>'+''.join(body)+'</body></html>',encoding='utf-8')
    (out/'REPORT.md').write_text('# Asymmetry accuracy／hittcount 次要探索\n\n'+ '\n\n'.join(answers)+
        '\n\naccuracy為百分點，hittcount為擊殺數差；計分時長未確認。非因果；完整圖表、來源、Score比較與限制見REPORT.html。\n',encoding='utf-8')
    return pictures


def main_rows(tables):
    return tables['flow_counts'][tables['flow_counts'].analysis=='A'].itertuples()


def validate_artifacts(out,pictures):
    checks=[];image_rows=[];glyphs=set()
    for name in pictures:
        p=out/'figures'/(name+'.png');s=out/'figures'/(name+'.svg')
        with Image.open(p) as im:ok=im.width>=600 and im.height>=300 and max(ImageStat.Stat(im.convert('RGB')).stddev)>2
        root=ET.parse(s).getroot()
        for e in root.iter():
            if e.tag.endswith('}text'):
                glyphs.update(ord(c) for c in ''.join(e.itertext()) if not c.isspace())
        image_rows.append(dict(name=name,png_valid=ok,svg_valid=root.tag.endswith('}svg')))
    from matplotlib.ft2font import FT2Font
    cmap=set()
    for family in ('Microsoft JhengHei','DejaVu Sans'):
        cmap.update(FT2Font(font_manager.findfont(family,fallback_to_default=False)).get_charmap())
    required=glyphs|set(map(ord,'繁體中文−₂'))
    checks.append(dict(check='PNG_SVG_nonblank_and_parseable',passed=all(r['png_valid'] and r['svg_valid'] for r in image_rows),pairs=len(image_rows)))
    checks.append(dict(check='CJK_minus_subscript_font_coverage',passed=not(required-cmap),missing_codepoints=sorted(required-cmap)))
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.links=[]
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('href','src') and v and not v.startswith(('http://','https://','#')):self.links.append(v)
    parser=Links();parser.feed((out/'REPORT.html').read_text(encoding='utf-8'))
    deferred={'inputs_after.json','RUN.ps1','output_acceptance.json','FINAL_HASHES.json'}
    missing=[p for p in parser.links if not(out/p).is_file() and p not in deferred]
    checks.append(dict(check='HTML_local_links_resolved',passed=not missing,missing=missing))
    hashes=load(out/'reuse_audit.json')['copied_sha256']
    checks.append(dict(check='reused_Score_B_tables_figures_byte_identical',passed=all(sha(out/'reused_score_B'/p)==s for p,s in hashes.items()),files=len(hashes)))
    return checks
