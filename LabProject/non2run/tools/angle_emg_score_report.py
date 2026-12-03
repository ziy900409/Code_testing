"""Traditional Chinese report and static figures from the audited integration."""
from __future__ import annotations

import html
import json
from html.parser import HTMLParser
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'asymmetry-angle-emg-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image, ImageStat
from scipy import stats

from angle_emg_score import TASKS, CONDITIONS, prepare_model
from emg_condition_figures import COLORS, LABELS, SHORT, ZH
from emg_cohort import MUSCLES

NAMES = dict(zip(MUSCLES, ZH))


def tab(frame, columns=None):
    f = frame if columns is None else frame[[c for c in columns if c in frame]]
    return '<div class="scroll">'+f.to_html(index=False, border=0, escape=True, na_rep='—',
                                            float_format=lambda x:f'{x:.4g}')+'</div>'


def fmt(value):
    return f'{value:.3g}' if value is not None and pd.notna(value) else '未能估計'


def picture(name, caption):
    return (f'<figure><a href="figures/{name}.svg"><img loading="lazy" src="figures/{name}.png" '
            f'alt="{html.escape(caption)}"></a><figcaption>{html.escape(caption)}；點圖開啟 SVG。</figcaption></figure>')


def finish(fig, folder, name):
    fig.savefig(folder/(name+'.png'), dpi=160, bbox_inches='tight', facecolor='white')
    fig.savefig(folder/(name+'.svg'), bbox_inches='tight', facecolor='white')
    fig.clear()


def person_plot(folder, name, frame, x, y, title, xlabel, ylabel):
    f=prepare_model(frame,y,[x])
    people=sorted(f.subject.unique())
    fig=Figure(figsize=(14, max(3,3*math.ceil(max(len(people),1)/4))))
    axes=fig.subplots(max(1,math.ceil(max(len(people),1)/4)),4,squeeze=False).ravel()
    for ax,person in zip(axes,people):
        sub=f[f.subject==person]
        yy=sub[y]-sub[y].mean()
        for condition in CONDITIONS:
            mask=sub.condition==condition
            ax.scatter(sub.loc[mask,x+'_W'],yy.loc[mask],color=COLORS[condition],s=22,alpha=.8,label=condition)
        ax.axhline(0,color='#cccccc',lw=.7);ax.axvline(0,color='#cccccc',lw=.7)
        ax.set_title(f'{person}｜n={len(sub)}',fontsize=9)
        ax.set_xlabel(xlabel,fontsize=8);ax.set_ylabel(ylabel,fontsize=8)
    for ax in axes[len(people):]:ax.set_visible(False)
    if people:axes[0].legend(ncol=4,fontsize=8,frameon=False)
    fig.suptitle(title+f'｜{len(people)}人 / {len(f)}筆\n人內置中描述；每人各自座標尺度，未疊加調整模型線',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.93));finish(fig,folder,name)


def make_figures(out,base,frame,selected,tables,models):
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font='Microsoft JhengHei' if 'Microsoft JhengHei' in fonts else 'DejaVu Sans'
    matplotlib.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':9,'svg.fonttype':'none',
                                'axes.unicode_minus':False,
                                'axes.spines.top':False,'axes.spines.right':False})
    folder=out/'figures';folder.mkdir()
    pictures=[]
    fig=Figure(figsize=(13,5));ax=fig.subplots()
    flow=tables['flow_counts'];main=flow[flow.muscle=='ALL']
    labels=[];counts=[]
    for _,r in main.iterrows():
        labels.extend([r.task+'\n全部錄製',r.task+'\n角度有效',r.task+'\n成績有效',r.task+'\nA完整'])
        counts.extend([r.recordings,r.valid_angles,r.valid_scores,r.A_observations])
    ax.bar(np.arange(len(counts)),counts,color=['#999999','#0072B2','#009E73','#D55E00']*4)
    for i,c in enumerate(counts):ax.text(i,c+1,str(int(c)),ha='center',fontsize=8)
    ax.set_xticks(np.arange(len(counts)),labels,rotation=35,ha='right');ax.set_ylabel('錄製筆數')
    ax.set_title('來源匹配與主要分析流量｜EMG 缺失不裁減 A；B、C 另按肌群計數')
    fig.tight_layout();finish(fig,folder,'source_flow');pictures.append('source_flow')
    diagnostics=tables['model_diagnostics']
    for task in TASKS:
        f=base[base.task==task]
        name=task+'_A_within'
        person_plot(folder,name,f,'angle','score_better',task+'｜M–R夾角—Score',
                    '夾角−個人平均（度）','Score−個人平均（原分數單位）');pictures.append(name)
        for n,muscle in enumerate(selected,1):
            sub=frame[(frame.task==task)&(frame.muscle==muscle)]
            for label,x,y,xx,yy in [('B','angle','emg','夾角−個人平均（度）','log₂ RMS/B−個人平均'),
                                    ('C','emg','score_better','log₂ RMS/B−個人平均','Score−個人平均（原單位）')]:
                # C figure uses exactly the three-variable complete-case set.
                if label=='C':sub=sub.dropna(subset=['angle','emg','score_better'])
                name=f'{task}_{label}_within_{n}'
                person_plot(folder,name,sub,x,y,task+'｜'+NAMES[muscle]+'｜'+('夾角—EMG' if label=='B' else 'EMG—Score'),xx,yy)
                pictures.append(name)
        fig=Figure(figsize=(15,10));axes=fig.subplots(2,4).ravel()
        keys=[task+'/A/ALL']+[task+'/'+label+'/'+m for label in ('B','C') for m in selected]
        for ax,key in zip(axes,keys):
            model=models[key];label=key.split('/')[1];muscle=key.split('/')[-1]
            focus='emg' if label=='C' else 'angle'
            d=diagnostics[diagnostics.model_key==key] if len(diagnostics) else pd.DataFrame()
            if not len(d) or focus+'_partial' not in d or 'coefficients' not in model:
                ax.text(.5,.5,'不可估計\n'+str(model.get('reason','')),ha='center',va='center',transform=ax.transAxes)
            else:
                for condition in CONDITIONS:
                    q=d[d.condition==condition]
                    ax.scatter(q[focus+'_partial'],q[focus+'_y_partial'],color=COLORS[condition],s=12,alpha=.65,label=condition)
                c=model['coefficients'][focus+'_W'];x=np.linspace(d[focus+'_partial'].min(),d[focus+'_partial'].max(),80)
                bands=np.vstack([x*c['ci_low'],x*c['ci_high']])
                ax.fill_between(x,bands.min(axis=0),bands.max(axis=0),alpha=.15,color='#0072B2')
                ax.plot(x,x*c['estimate'],color='#222222',lw=1)
                ax.axhline(0,color='#cccccc',lw=.5)
                ax.set_xlabel('條件／個人調整後 '+('log₂ RMS/B' if focus=='emg' else '夾角（度）'))
                ax.set_ylabel('調整後 '+('log₂ RMS/B' if label=='B' else 'Score'))
            ax.set_title(label+' '+('全體' if label=='A' else LABELS[muscle])+f"｜{model['n_subjects']}人/{model['n_observations']}筆",fontsize=10)
        for ax in axes[len(keys):]:ax.set_visible(False)
        axes[0].legend(ncol=4,fontsize=7)
        fig.suptitle(task+'｜模型調整後的部分關聯\nC 同時調整夾角；帶為群聚斜率95%區間，非個別預測區間；只畫實際殘差範圍')
        fig.tight_layout(rect=(0,0,1,.94));name=task+'_partial_adjusted';finish(fig,folder,name);pictures.append(name)
        fig=Figure(figsize=(15,15));axes=fig.subplots(7,2)
        for i,key in enumerate(keys):
            d=diagnostics[diagnostics.model_key==key] if len(diagnostics) else pd.DataFrame()
            if len(d) and 'residual' in d:
                for condition in CONDITIONS:
                    q=d[d.condition==condition]
                    axes[i,0].scatter(q.fitted,q.residual,c=COLORS[condition],s=10,alpha=.6)
                axes[i,0].axhline(0,color='#444444',lw=.5)
                (theoretical,ordered),(slope,intercept,r)=stats.probplot(d.residual)
                axes[i,1].scatter(theoretical,ordered,s=10)
                axes[i,1].plot(theoretical,intercept+slope*theoretical,c='#999999',lw=.8)
            axes[i,0].set(xlabel='條件擬合值',ylabel='殘差',title=key.split('/')[1]+' '+(LABELS.get(key.split('/')[-1],'ALL')))
            axes[i,1].set(xlabel='常態理論分位',ylabel='殘差分位')
        fig.suptitle(task+'｜殘差及 QQ 診斷（描述；不依此刪人）')
        fig.tight_layout(rect=(0,0,1,.97));name=task+'_diagnostics';finish(fig,folder,name);pictures.append(name)
        fig=Figure(figsize=(15,9));axes=fig.subplots(2,4).ravel()
        means=tables['person_means'];bdesc=tables['between_person_descriptive']
        for ax,key in zip(axes,keys):
            _,label,muscle=key.split('/')
            f=means[(means.task==task)&(means.analysis==label)&(means.muscle==muscle)]
            for system,color in [('Vicon','#0072B2'),('Cortex','#D55E00')]:
                q=f[f.system==system];ax.scatter(q.predictor_mean,q.outcome_mean,c=color,label=system,s=25)
            ax.set(title=label+' '+LABELS.get(muscle,'ALL')+f'｜n={len(f)}',
                   xlabel='個人平均 '+('log₂ RMS/B' if label=='C' else '夾角（度）'),
                   ylabel='個人平均 '+('log₂ RMS/B' if label=='B' else 'Score'))
        axes[0].legend(fontsize=8)
        axes[-1].set_visible(False)
        fig.suptitle(task+'｜受試者間描述（每點一人）\n與人內估計不同；儀器、個體與批次重疊，不作同人變化解讀')
        fig.tight_layout(rect=(0,0,1,.93));name=task+'_between_description';finish(fig,folder,name);pictures.append(name)
        print('FIGURES_COMPLETE '+task,flush=True)
    summary=tables['model_summary']
    for label in ('A','B','C'):
        f=summary[summary.analysis==label].copy().reset_index(drop=True)
        fig=Figure(figsize=(12,max(4,len(f)*.42+1.6)));ax=fig.subplots()
        for i,r in f.iterrows():
            if pd.notna(r.get('scaled_beta')):
                ax.errorbar(r.scaled_beta,i,xerr=[[r.scaled_beta-r.scaled_ci_low],[r.scaled_ci_high-r.scaled_beta]],fmt='o',color='#0072B2',capsize=3)
                # All omitted-subject point estimates are disclosed alongside the interval.
                q=tables['leave_one_subject_out'];q=q[(q.task==r.task)&(q.analysis==label)&(q.muscle==r.muscle)]
                scale=np.log2(1.1) if label=='C' else 5
                for estimate in q.estimate.dropna():ax.plot(estimate*scale,i,'|',color='#D55E00',alpha=.7,markersize=9)
            else:ax.text(0,i,'不可估計',fontsize=8)
        labels=[r.task+' '+LABELS.get(r.muscle,'')+f'｜{r.n_subjects}人/{r.n_observations}筆' for r in f.itertuples()]
        ax.set_yticks(range(len(f)),labels);ax.axvline(0,color='#666666',lw=.8);ax.invert_yaxis()
        ax.set_xlabel('Score 差／EMG RMS增加10%' if label=='C' else 'log₂ RMS 比值差／增加5度' if label=='B' else 'Score 差／增加5度')
        ax.set_title(label+'｜條件調整後的人內關聯係數與點對點95%群聚區間\n橘色短線：逐人移除點估計；家族校正另見表；不是因果效果')
        fig.tight_layout();name='coefficients_'+label;finish(fig,folder,name);pictures.append(name)
    return pictures


def translated_results(f):
    columns=['task','analysis','muscle','n_subjects','n_observations','scaled_beta','scaled_ci_low','scaled_ci_high',
             'p_bonferroni','status']
    t=f[[c for c in columns if c in f]].copy()
    t['muscle']=t.muscle.map(lambda x:NAMES.get(x,'全體'))
    return t.rename(columns=dict(task='任務',analysis='分析',muscle='肌群',n_subjects='有效人數',n_observations='觀察筆數',
        scaled_beta='關聯係數',scaled_ci_low='95%下限',scaled_ci_high='95%上限',p_bonferroni='家族校正p',status='估計狀態'))


def write_report(out,base,frame,selected,tables,models,pictures):
    summary=tables['model_summary'];loo=tables['leave_one_subject_out'];sens=tables['sensitivity']
    signals={}
    for label in ('B','C'):
        parts=[]
        f=summary[summary.analysis==label]
        for r in f.itertuples():
            if pd.notna(r.scaled_ci_low) and r.scaled_ci_low*r.scaled_ci_high>0:
                scale=(f'每5度RMS為 {fmt(r.RMS_ratio_per_5deg)}倍，95%區間 [{fmt(r.RMS_ratio_ci_low)}, {fmt(r.RMS_ratio_ci_high)}]' if label=='B'
                       else f'RMS增加10%時Score差 {fmt(r.scaled_beta)}，95%區間 [{fmt(r.scaled_ci_low)}, {fmt(r.scaled_ci_high)}]')
                parts.append(r.task+' '+NAMES[r.muscle]+'：'+scale+'；家族校正p='+fmt(r.p_bonferroni))
        hits=int((f.p_bonferroni<.05).sum())
        signals[label]=('<p>'+str(hits)+'／12項達家族校正門檻。'+
            ('點對點95%區間未跨零的探索線索如下；仍須合併多重比較與敏感度判讀。' if parts else '所有點對點區間均跨零；不代表沒有關聯。')+'</p>'+
            ('<ul>'+''.join('<li>'+html.escape(t)+'</li>' for t in parts)+'</ul>' if parts else ''))
    lead=['<h1>Asymmetry：中指—無名指夾角、EMG 與成績</h1>',
        '<p>2026-12-03｜四任務分開｜B 為條件參考｜探索性關聯分析｜繁體中文</p>',
        '<div class="notice"><strong>已完成可稽核的來源串接與三組關聯分析。正式 %MVC 與 Cortex 硬體同步仍未建立。</strong>'
        '<p>使用十二人一致重算的原始 RMS，不使用八人舊摘要，不把原始 MVC 參考比值升格為 %MVC。'
        '四任務 Score 越高越好由研究者本輪確認；計分公式、單位細節與成績實際涵蓋時間尚未確認。'
        '以下回答同次錄製層級的關聯，不能直接說明指定20秒或150秒內的表現機制，更不能解讀成因果或中介。</p></div>',
        '<h2>先回答研究問題</h2>']
    answers=[]
    for task in TASKS:
        r=summary[(summary.task==task)&(summary.analysis=='A')].iloc[0]
        if pd.notna(r.get('scaled_beta')):
            line=f"{task}：同一人的夾角增加5度，控制條件後 Score 差 {fmt(r.scaled_beta)}，95%區間 [{fmt(r.scaled_ci_low)}, {fmt(r.scaled_ci_high)}]；{r.n_subjects}人、{r.n_observations}筆。"
            q=loo[(loo.task==task)&(loo.analysis=='A')]
            line+=f"逐人移除有 {int((q.direction_reversed==True).sum())} 次翻向。"
        else:line=task+'：條件調整後人內關聯不可估計；原因 '+str(r.reason)+'。'
        answers.append(line)
    lead+=['<h3>同一人的夾角變化，是否伴隨表現差異？</h3>','<ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in answers)+'</ul>',
           '<p>正係數表示同一人角度較大時 Score 較高，負係數相反；區間寬或跨零表示證據仍不精確，不能直接說沒有關聯。</p>']
    names='、'.join(LABELS[m]+'（'+NAMES[m]+'）' for m in selected)
    lead+=['<h3>夾角變化與哪些肌群活動相關？</h3>',
        '<p>沿前階段 B 對照排序只分析 '+html.escape(names)+'，一律使用任務 RMS。候選由同批資料的覆蓋與穩定性選出，並非獨立驗證。'
        '下表 B 係數為夾角增加5度時 log₂(RMS/B) 的差；完整資料另有相應 RMS 倍數。不同肌群不相加，也不比較其未正規化絕對大小。</p>',
        signals['B'],
        tab(translated_results(summary[summary.analysis=='B'])),
        '<h3>控制夾角與條件後，EMG 是否仍與成績相關？</h3>',
        '<p>每次一肌群，另調整夾角、條件與個人固定截距。下表 C 係數為同一人 RMS 增加10%時的 Score 差。'
        '其95%區間與逐人移除結果一起判讀；不能以加入 EMG 後夾角係數變小作為中介證據。</p>',
        signals['C'],
        tab(translated_results(summary[summary.analysis=='C'])),
        '<h3>哪些較穩定？是否能再評估加入 EMG 的解釋增益？</h3>']
    robustness=[]
    for r in summary.itertuples():
        q=loo[(loo.task==r.task)&(loo.analysis==r.analysis)&(loo.muscle==r.muscle)]
        v=sens[(sens.task==r.task)&(sens.analysis==r.analysis)&(sens.muscle==r.muscle)]
        robustness.append(dict(任務=r.task,分析=r.analysis,肌群=LABELS.get(r.muscle,'全體'),
            逐人移除可估次數=int(q.estimate.notna().sum()),逐人移除翻向=int((q.direction_reversed==True).sum()),
            留一最小=q.estimate.min(),留一最大=q.estimate.max(),敏感度翻向=int((v.direction_reversed==True).sum()),
            條件平均狀態=';'.join(v[v.variant=='condition_cell_mean'].status),
            限制='小樣本；MVC未確認；Cortex同步暫定；成績時間未知'))
    robust=pd.DataFrame(robustness)
    lead+=['<p>留一最小／最大為原始係數：A 是 Score／度、B 是 log₂ RMS比／度、C 是 Score／log₂ RMS比；'
           '主要係數圖另縮放為每5度或RMS增加10%。翻向數只評估方向穩定性，不是排除受試者的依據。</p>',
           tab(robust),'<p><strong>已有進一步評估的資料基礎，但尚未證實加入 EMG 能改善解釋或預測。</strong>'
        '三者完整資料已按任務／肌群分開提供，且同一完整樣本估計有／無EMG模型；訓練集 SSE 下降只作描述。'
        '後續增益評估須固定少數指標、以受試者為切分單位做外部或交叉驗證，並先補計分時間範圍與同步依據。'
        '本輪沒有用相同資料先選指標再宣稱獨立預測成功，也沒有執行正式因果中介。</p>']
    body=lead+['<h2>來源、串接與缺值流程</h2>',picture('source_flow','四任務來源與 A 分析流量'),
        '<p><strong>成績版本查核：</strong>目前指定的 All_Score.xlsx bytes SHA256 與上游角度階段不同；'
        f'已獨立重讀並逐一比較全部{len(json.loads((out/"score_cells.json").read_text(encoding="utf-8-sig")))}列的原始值、公式型態、cache、工作表與儲存格位置，完全相同。'
        '本輪讀取目前工作簿並保存其新SHA256；沿用配對證據的依據為儲存格完全一致，不是日期。'
        '檔案層級改變原因未知，不推定為格式或其他編輯。<a href="source_revision_audit.json">完整版本稽核</a>；'
        '<a href="source_conflicts.json">其他來源衝突清單</a>。</p>',
        '<p>整合主鍵為全域身分×任務×條件×capture_trial；錄製ID另與完整來源路徑、SHA256、起點與時長交叉核對。'
        '原成績試次、分期 Trial、檔名 capture 試次各自保留；不按列序或別名猜配。'
        'Cortex 分頁身分與0327來源沿用已驗對照，LargeFlick／SmallTrack B 的成績1、2、3對capture1、2、3，'
        'GridShot唯一任務重錄沿原分期政策；所有差異均留原值。</p>',
        '<p>All_Score 實際具有逐試次 trial 欄，本輪以錄製為觀察列、以受試者為獨立單位。'
        '每筆分數只連一次；條件層敏感度先把同一完整錄製集合的所有變數等權平均，沒有複製條件分數。'
        'A不要求EMG、B不要求Score、C才要求三者；各肌群 B 參考取全體有效B錄製，不以成績篩選。</p>',
        tab(tables['flow_counts']),
        '<p>ALL列為A；各肌群列為B/C。表中的 people 是來源全集，A/B/C_people 才是完整關聯集合人數；'
        '模型另要求每人至少兩筆、至少6人、條件與殘餘變異可辨識，因此以模型表有效人數為準。</p>',
        '<p><a href="join_uniqueness.csv">唯一性與多重鍵查核</a> · <a href="angle_join_audit.json">角度完整外連稽核</a> · '
        '<a href="emg_join_audit.json">EMG完整外連稽核</a> · <a href="score_pair_failures.json">成績配對失敗</a> · '
        '<a href="unmatched_score_recordings.json">未匹配錄製</a> · <a href="exclusions.csv">逐筆排除理由</a></p>',
        '<h2>方法、單位與推論範圍</h2>',
        '<p>夾角採已驗四標記三維向量時間平均：u=M2−M1，v=R2−R1，θ=acos(clip(u·v/(||u||||v||)))，單位度、範圍0–180。'
        '不是單一關節純外展。既有 Kinematic_function.included_angle 的四點分支之後被三點向量覆寫，故不執行該函式；'
        '本輪重用有獨立 atan2 與原C3D索引驗證的M–R產物。GridShot正式窗150秒，其餘20秒，所有起點／索引原樣保留。</p>',
        '<p>EMG RMS = √mean(filtered²)。沿十二人一致原fs二階Butterworth [20/.802,450/.802] Hz雙向、odd pad15與完整正式窗；'
        'e=log₂(RMS／同人同任務同肌群有效B的平均RMS)。原RMS、儀器、單位、具名通道、時段與旗標全部保留。'
        'e不是%MVC；個人內固定增益與單位倍率會在比值抵消，但不保證電極／動作偽影等問題消失。</p>',
        '<p>每個分析集合分別計算個人平均與人內偏離。主要模型：</p>'
        '<pre>A: Score = 個人固定截距 + θW + 條件(I/DA/HS；B參考)\n'
        'B: log₂(RMS/B) = 個人固定截距 + θW + 條件\n'
        'C: Score = 個人固定截距 + θW + eW + 條件</pre>',
        '<p>選固定截距是為直接隔開人間固定差異，避免十二人隨機截距變異估計與收斂問題；'
        '個人均值與固定截距共線，故不在同一模型硬估人間係數。人間描述另以每人一點／個人均值加儀器項呈現，'
        '不能代替人內問題。儀器完全固定於個人，批次缺獨立紀錄，不能說已分離儀器與批次效應。</p>',
        '<p>區間採受試者群聚CR1，小樣本因子G/(G−1)×(N−1)/(N−K)，t(G−1)分布。'
        '群組少時仍為近似，區間可能不穩；本輪以效果量、區間、資料支撐及逐人移除為主。'
        '至少6人、滿秩、正殘差自由度、VIF&lt;20才估計。Vicon/Cortex分層不足6人者只描述。'
        'A、B、C家族分別4、12、12項；表列Bonferroni校正p，models.json另列家族同時95%區間；'
        '不可估項不縮小家族。次要敏感度與人間描述不作新的成功機會。</p>',
        '<p>實作參考：<a href="https://www.statsmodels.org/v0.14.1/generated/statsmodels.stats.sandwich_covariance.cov_cluster.html">statsmodels 群聚協方差</a>、'
        '<a href="https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html">群組自由度與t推論</a>。方法狀態維持探索性／provisional。</p>',
        '<h2>主要係數與逐人移除</h2>',tab(translated_results(summary))]
    for label in ('A','B','C'):body.append(picture('coefficients_'+label,'主要係數與逐人移除；A每5度Score差、B每5度log₂振幅比、C每10%RMS的Score差'))
    for task in TASKS:
        body += [f'<h2 id="{task}">{task}：個人內描述與模型調整</h2>',
            picture(task+'_A_within',task+' A；座標為各人該集合數值減個人平均，顏色B/I/DA/HS')]
        for i,m in enumerate(selected,1):
            body += [picture(f'{task}_B_within_{i}',task+' '+NAMES[m]+' B；log₂振幅比與夾角皆按個人置中，未調整條件'),
                     picture(f'{task}_C_within_{i}',task+' '+NAMES[m]+' C；三者完整集合的原始人內EMG—Score描述，未調整夾角／條件')]
        body += [picture(task+'_partial_adjusted',task+' 調整後部分關聯；先移除個人／條件，C再移除另一個預測變數'),
                 picture(task+'_diagnostics',task+' 殘差與QQ；不依p或殘差刪除受試者'),
                 picture(task+'_between_description',task+' 個人間描述；每點一人，顏色為儀器')]
    body += ['<h2>完整診斷與敏感度</h2>',
        '<p>逐人移除、條件平均、儀器分層、歷史notch、去頭尾0.5秒及既有flatline旗標敏感度皆固定執行。'
        '完整列出不可估狀態，不依p換模型／刪人；成員改變與處理值改變分欄記錄。'
        '條件與角度的重疊以調整VIF及剩餘角度SD/範圍記在models.json；模型診斷逐列保存fitted、residual、leverage及partial座標。</p>',
        '<p><a href="sensitivity.csv">全部敏感度</a> · <a href="leave_one_subject_out.csv">全部逐人移除</a> · '
        '<a href="models.json">完整係數／協方差／共線性</a> · <a href="model_diagnostics.csv">逐列診斷與繪圖數據</a> · '
        '<a href="between_person_descriptive.csv">人間描述斜率</a> · <a href="person_means.csv">每人均值</a></p>',
        '<h2>限制與下一步</h2>',
        '<ul><li>三個EMG通道的選擇來自同批B對照排序，相關證據需新資料或預先固定方案再驗證。</li>'
        '<li>正式MVC有效收縮區間／分母未確認。所有EMG結論限原始RMS人內相對變化，不是正規化肌肉負荷。</li>'
        '<li>B振幅噪音下限與ADC截幅界線未取得；正的B參考可算比值，不代表已排除低振幅噪音或截幅。原始QC旗標與敏感度保留。</li>'
        '<li>Vicon共錄製與第一樣本起點已有研究者確認；Cortex沿trigger時間映射，延遲／漂移無紀錄，不能稱硬體同步完成。</li>'
        '<li>Score雖確認越高越好，但演算法、單位細節、實際計分起迄仍未確認；同錄製配對不等於確知Score只涵蓋分析窗。</li>'
        '<li>每任務最多十二人，缺值與指標品質影響實際集合。小樣本群聚區間、偏態殘差及單人影響均限制精確度。</li>'
        '<li>條件調整可能移除大量角度變異；估計的是條件內剩餘關聯。殘餘範圍不足或共線時不可強行作機制解釋。</li>'
        '<li>未量測的練習、疲勞、順序或電極變化仍可能相關；無因果識別，不做正式中介，也不由係數縮小推論中介。</li></ul>',
        '<h2>交付、重跑與驗收</h2>',
        '<p><a href="integrated_recordings.csv">逐錄製整合表</a> · <a href="integrated_trial_channels.csv">含肌群整合表</a> · '
        '<a href="model_summary.csv">主要模型摘要</a> · <a href="selected_muscles.csv">預選指標依據</a> · '
        '<a href="SPEC.md">計算前規格</a> · <a href="config.json">設定</a> · <a href="RUN.ps1">報告重跑命令</a> · '
        + ('<a href="RUN_ANALYSIS.ps1">從來源重跑整合與模型</a> · ' if (out/'RUN_ANALYSIS.ps1').exists() else '') +
        '<a href="code_version.json">程式／環境版本</a> · <a href="input_archives.json">來源封存鏈</a> · '
        '<a href="inputs_before.json">輸入前SHA256</a> · <a href="inputs_after.json">輸入後SHA256</a> · '
        '<a href="synthetic_checks_and_mutations.json">合成已知答案／獨立oracle／M0與突變</a> · '
        '<a href="output_acceptance.json">產物驗收</a> · <a href="FINAL_HASHES.json">本階段完整雜湊</a></p>',
        '<p>subsets/ 提供每任務A、每肌群B與C的獨立資料。code/保存執行時工具快照。'
        '重跑須指定6.Reproducibility下尚不存在的新目錄；失敗保留INCOMPLETE，成功才封存。'
        '所有真實來源、個人數值與產物只存研究根；原始資料與舊封存不改。</p>']
    style='''body{font-family:"Microsoft JhengHei",sans-serif;max-width:1450px;margin:32px auto;padding:0 24px;color:#17212b;line-height:1.75}h1{line-height:1.4}h2{border-bottom:2px solid #d5e0e8;padding-top:24px}.notice{background:#edf5fb;border-left:5px solid #0072b2;padding:18px}table{border-collapse:collapse;font-size:13px;width:100%}td,th{padding:7px 10px;border-bottom:1px solid #ddd;text-align:left}th{background:#f0f3f6}.scroll{overflow:auto}img{max-width:100%;height:auto}figure{margin:28px 0}figcaption{font-size:13px;color:#526170}pre{background:#f5f7f9;padding:16px;overflow:auto}a{color:#0065a3}'''
    content='<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Asymmetry 夾角、EMG 與成績</title><style>'+style+'</style><body>'+''.join(body)+'</body></html>'
    (out/'REPORT.html').write_text(content,encoding='utf-8')
    # Machine-readable summary avoids transcription from plots.
    (out/'REPORT.md').write_text('# Asymmetry 夾角、EMG 與成績\n\n'+ '\n\n'.join(answers)+
        '\n\nEMG與三者完整結果、肌群解讀、全部圖表及限制請見 REPORT.html。'
        '\n\nScore越高越好已確認；正式%MVC、Cortex延遲漂移與實際計分時間仍未確認。無因果或中介結論。\n',encoding='utf-8')


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src') and v and not v.startswith(('https://','http://','#')):self.links.append(v)


def validate_outputs(out,base,frame,tables,models,pictures):
    checks=[]
    def check(name,passed,**details):checks.append(dict(check=name,passed=bool(passed),**details))
    check('master_recording_key_unique',not base.duplicated(list(('subject','task','condition','capture_trial'))).any())
    check('channel_key_unique',not frame.duplicated(['subject','task','condition','capture_trial','muscle']).any())
    check('no_channel_join_row_inflation',len(frame)==len(base)*3,master_rows=len(base),channel_rows=len(frame))
    # Scalar recomputation of B references and ratios, independent of production helper.
    errors=[]
    for _,g in frame.groupby(['subject','task','muscle']):
        b=[r.rms for r in g.itertuples() if r.condition=='B' and pd.notna(r.rms) and r.rms>0]
        if not b:continue
        baseline=math.fsum(b)/len(b)
        for r in g.itertuples():
            if pd.notna(r.emg):errors.append(abs(r.emg-math.log(r.rms/baseline,2)))
    check('independent_scalar_B_ratio',max(errors,default=0)<1e-10,checked=len(errors),max_error=max(errors,default=0))
    d=tables['model_diagnostics'];centering=[]
    if len(d):
        for key,g in d.groupby('model_key'):
            for c in ('angle','emg'):
                if c+'_W' in g and g[c+'_W'].notna().any():
                    centering.extend(abs(g.groupby('subject')[c+'_W'].sum()).tolist())
    check('within_person_centering',max(centering,default=0)<1e-8,max_abs_sum=max(centering,default=0))
    check('score_direction_identity',np.allclose(base.Score,base.score_better,equal_nan=True))
    # Independently replay design and cluster covariance on every accepted main fit.
    import statsmodels.api as sm
    oracle_errors=[]
    for key,m in models.items():
        if '/same_sample_' in key or m['status']!='EXPLORATORY_CR1_T':continue
        f=d[d.model_key==key].reset_index(drop=True)
        subjects=sorted(f.subject.unique())
        arrays=[np.ones(len(f)),*[(f.subject==s).to_numpy(float) for s in subjects[1:]],
                *[(f.condition==c).to_numpy(float) for c in CONDITIONS[1:] if c in set(f.condition)],
                *[(f[c]-f.groupby('subject')[c].transform('mean')).to_numpy() for c in m['predictors']]]
        X=np.column_stack(arrays)
        fit=sm.OLS(f[m['outcome']].to_numpy(),X).fit(cov_type='cluster',
            cov_kwds={'groups':f.subject.to_numpy(),'use_correction':True},use_t=True)
        for c in m['predictors']:
            idx=m['design_columns'].index(c+'_W');v=m['coefficients'][c+'_W']
            oracle_errors.extend([abs(fit.params[idx]-v['estimate']),abs(fit.bse[idx]-v['se'])])
    check('independent_statsmodels_all_main_models',max(oracle_errors,default=0)<1e-6,
          checked_coefficient_and_se_values=len(oracle_errors),max_error=max(oracle_errors,default=0))
    image_checks=[]
    for name in pictures:
        p=out/'figures'/(name+'.png');s=out/'figures'/(name+'.svg')
        with Image.open(p) as im:
            passed=im.width>=600 and im.height>=300 and max(ImageStat.Stat(im.convert('RGB')).stddev)>2
        image_checks.append(dict(name=name,passed=passed,svg=s.exists() and '<svg' in s.read_text(encoding='utf-8')))
    check('PNG_SVG_dimensions_and_nonblank',all(c['passed'] and c['svg'] for c in image_checks),pairs=len(image_checks))
    parser=Links();parser.feed((out/'REPORT.html').read_text(encoding='utf-8'))
    deferred={'inputs_after.json','RUN.ps1','output_acceptance.json','FINAL_HASHES.json'}
    missing=[p for p in parser.links if not (out/p).is_file() and p not in deferred]
    check('HTML_local_links_resolved',not missing,missing=missing)
    check('fixed_comparison_families',all(tables['model_summary'].groupby('analysis').family.first().reindex(['A','B','C'])==[4,12,12]))
    return checks
