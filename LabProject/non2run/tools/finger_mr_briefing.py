"""Slide-ready MR figures and readable internal briefing from sealed numerical results."""
import argparse
import html
from pathlib import Path
import traceback
import warnings

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from PIL import Image
import numpy as np
import pandas as pd
from scipy import stats

from finger_angle_statistics import decompose,CONDITIONS
from finger_mr_plot_stats import effect_band
from heading_analysis import cousineau_morey
from finger_angle_score_run import dump_channel_metadata
from reproduction_io import UNIT,load,new_archive,provenance,seal,sha,source,verify_archive
from reproduction_synthetic import jsonable

COLORS=dict(zip(CONDITIONS,('#0072B2','#D55E00','#009E73','#CC79A7')))
INK='#172D46'


def save(path,value):dump_channel_metadata(path,jsonable(value))


def style():
    font=Path('C:/Windows/Fonts/msjh.ttc')
    if not font.is_file():raise ValueError('Required installed Chinese font unavailable; no automatic installation.')
    name=FontProperties(fname=str(font)).get_name()
    mpl.rcParams.update({'font.family':name,'font.size':16,'axes.labelsize':17,'axes.titlesize':19,
        'xtick.labelsize':14,'ytick.labelsize':14,'axes.spines.top':False,'axes.spines.right':False,
        'axes.unicode_minus':False,'pdf.fonttype':42,'figure.facecolor':'white','axes.labelcolor':INK,
        'text.color':INK,'axes.edgecolor':'#718096','savefig.facecolor':'white'})
    return dict(font_file=str(font),font_sha256=sha(font),family=name)


def canvas(title,subtitle,footnote):
    fig=Figure(figsize=(16,9),dpi=100)
    fig.text(.05,.94,title,fontsize=25,fontweight='bold',color=INK,va='top')
    fig.text(.05,.865,subtitle,fontsize=16,color='#50627A',va='top')
    fig.text(.05,.065,footnote,fontsize=12,color='#50627A',va='top')
    return fig


def decorate(ax):
    ax.grid(axis='y',color='#DDE4EC',lw=.8,alpha=.7);ax.set_axisbelow(True)
    ax.tick_params(length=3,pad=6)


def ptext(value):return 'p < .001' if value<.001 else 'p = '+format(value,'.3f')


def write_figure(fig,out,name,render_records):
    targets=[out/(name+'.png'),out/(name+'.pdf')]
    if any(p.exists() for p in targets):raise FileExistsError('Refuse to overwrite figure.')
    # Inspect rendered bounds and missing-glyph warnings, without console data output.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');fig.canvas.draw();renderer=fig.canvas.get_renderer()
        overflow=[]
        for text in fig.findobj(match=Text):
            if not text.get_visible() or not text.get_text():continue
            if text.get_clip_on():continue
            box=text.get_window_extent(renderer)
            if box.x0 < -2 or box.y0 < -2 or box.x1>fig.bbox.width+2 or box.y1>fig.bbox.height+2:
                overflow.append(dict(text=text.get_text(),bbox=list(box.extents)))
        fig.savefig(targets[0],dpi=300);fig.savefig(targets[1])
    warning_text=[str(w.message) for w in caught]
    with Image.open(targets[0]) as image:
        size=list(image.size)
        if abs(size[0]/size[1]-16/9)>1e-6:raise AssertionError('Figure aspect ratio differs from 16:9.')
    render_records.append(dict(figure=name,png_size=size,warnings=warning_text,text_outside_canvas=overflow))
    save(out/('render_checks_'+name+'.json'),render_records[-1])
    if overflow or any('Glyph' in w and 'missing' in w for w in warning_text):
        raise ValueError('Figure rendering QC failed; retain incomplete stage and retry in a new directory.')
    fig.clear()


def slope_dots(ax,frame,y):
    for c in CONDITIONS:
        g=frame[frame.condition==c]
        ax.scatter(g.theta_W,y[g.index],s=64,color=COLORS[c],label=c,alpha=.8,edgecolors='white',linewidth=.6)
    ax.axhline(0,color='#9CAABB',lw=.9);ax.axvline(0,color='#9CAABB',lw=.9)
    ax.set_xlabel('M–R 角度相對個人平均（°）');decorate(ax)


def draw_association(out,frame,models,n,trials,render,data):
    r=models['primary'];c=r.get('coefficients',{}).get('theta_W')
    headline='M–R 角度與 SmallFlick Score：人內關聯'
    if r['status']=='SUCCESS':
        headline=('同一人 M–R 角度較大時，Score 較高' if c['ci95'][0]>0 else
                  '同一人 M–R 角度較大時，Score 較低' if c['ci95'][1]<0 else
                  'M–R 角度與 Score：目前關聯仍不明確')
    fig=canvas(headline,f'正式 20 秒平均｜{n} 人 × 4 條件｜{trials} 個有效配對試次',
        '每點＝一人一條件；人內中心化移除個人平均差異。陰影＝斜率 95% 信賴帶，非個別預測區間。\n定義更正後再分析；相同資料、非獨立重複研究；關聯不代表增加角度會改善表現。')
    ax=fig.add_axes([.09,.20,.48,.59]);y=frame.Score-frame.groupby('subject').Score.transform('mean')
    slope_dots(ax,frame,y);ax.set_ylabel('Score 相對個人平均（分）')
    ax.legend(title='產品條件',ncol=4,loc='upper left',fontsize=12,title_fontsize=12,frameon=False)
    if r['status'] in ('SUCCESS','BOUNDARY'):
        grid=np.linspace(frame.theta_W.min(),frame.theta_W.max(),201);band=effect_band(grid,c['estimate'],c['se'])
        ax.plot(grid,band['estimate'],color=INK,lw=2.3);ax.fill_between(grid,band['lower'],band['upper'],color=INK,alpha=.13)
        data['primary_band']=dict(x=grid.tolist(),**band)
    ax=fig.add_axes([.72,.35,.24,.31]);ax.axvline(0,color='#8A99AA',ls='--',lw=1)
    plotted=[]
    for pos,name,label in ((1,'primary','主模型'),(0,'condition_adjusted','加入產品條件')):
        model=models[name];coefficient=model.get('coefficients',{}).get('theta_W')
        if model['status'] in ('SUCCESS','BOUNDARY'):
            b=coefficient['estimate'];lo,hi=coefficient['ci95']
            ax.errorbar(b,pos,xerr=[[b-lo],[hi-b]],fmt='o',ms=10,capsize=6,color=INK,
                markerfacecolor=INK if name=='primary' else 'white',lw=2)
            plotted.append(dict(model=name,estimate=b,ci95=[lo,hi],p=coefficient['p']))
        else:ax.text(.5,pos,model['status'],transform=ax.get_yaxis_transform(),ha='center',fontsize=12)
    ax.set_yticks([1,0],['主模型','加入產品條件']);ax.set_ylim(-.6,1.6)
    ax.set_xlabel('Score 差／每增加 1°');ax.set_title('產品調整敏感度',pad=18);decorate(ax)
    if c:
        fig.text(.66,.22,f'主模型：{c["estimate"]:.1f} 分／°\n95% CI [{c["ci95"][0]:.1f}, {c["ci95"][1]:.1f}]；{ptext(c["p"])}',fontsize=15)
    data['primary_effect_forest']=plotted
    write_figure(fig,out,'MR_01_angle_score',render)


def draw_conditions(out,frame,condition,n,render,data):
    matrix=frame.pivot(index='subject',columns='condition',values='mean_angle').loc[:,list(CONDITIONS)].to_numpy()
    means,half=cousineau_morey(matrix)
    normalized=matrix-matrix.mean(axis=1,keepdims=True)+matrix.mean()
    manual=normalized.std(axis=0,ddof=1)*np.sqrt(4/3)*stats.t.ppf(.975,n-1)/np.sqrt(n)
    np.testing.assert_allclose(half,manual,atol=1e-10)
    effect=condition['anova']['table'][0];p=effect[condition['anova']['selected_p']]
    fig=canvas('四產品條件的 M–R 平均角度與配對差值',f'{n} 人完整配對｜整體條件比較 {ptext(p)}',
        '左：每條細線＝同一人；黑點與誤差棒＝條件平均及人內 95% CI（Cousineau–Morey）。\n右：六個差值的 Bonferroni 家族同時 95% CI；跨 0 表示該比較的不確定性包含無差異。條件排列不代表測試順序。')
    ax=fig.add_axes([.09,.20,.38,.59])
    for row in matrix:ax.plot(range(4),row,color='#B6C1CF',lw=1.2,alpha=.7,zorder=1)
    for j,c in enumerate(CONDITIONS):ax.scatter(np.full(n,j),matrix[:,j],color=COLORS[c],s=35,alpha=.7,zorder=2)
    ax.errorbar(range(4),means,yerr=half,fmt='o-',color=INK,lw=2.5,ms=9,capsize=6,zorder=4)
    ax.set_xticks(range(4),CONDITIONS);ax.set_ylabel('M–R 20 秒平均角度（°）');ax.set_xlabel('產品條件');decorate(ax)
    ax=fig.add_axes([.66,.22,.29,.55]);ax.axvline(0,color='#8A99AA',ls='--',lw=1)
    for i,r in enumerate(condition['contrasts']):
        b=r['difference'];lo,hi=r['simultaneous_ci'];y=5-i
        ax.errorbar(b,y,xerr=[[b-lo],[hi-b]],fmt='o',color=INK,lw=2,ms=7,capsize=5)
    ax.set_yticks(range(5,-1,-1),[r['A']+' - '+r['B'] for r in condition['contrasts']]);ax.set_ylim(-.6,5.6)
    ax.set_xlabel('配對平均角度差（°）');ax.set_title('六比較校正後 CI',pad=16);decorate(ax)
    data['condition_means']=means;data['condition_CM95_halfwidth']=half;data['condition_contrasts']=condition['contrasts']
    write_figure(fig,out,'MR_02_conditions',render)


def draw_secondary(out,frame,models,n,render,data):
    fig=canvas('次要分析：Accuracy、Hitcount 與 Heading',f'{n} 人；三個人內關聯作同一家族，多重比較 Bonferroni ×3',
        '各面板單位與尺度不同，不比較視覺斜率；陰影為家族同時 95% 的斜率信賴帶（單項區間 98.33%）。\nAccuracy／hitcount 可能構成 Score，不視為獨立佐證；heading 的方法與殘差限制保留，皆不代表因果。')
    for i,(name,title,unit) in enumerate((('accuracy','Accuracy','百分點'),('hitcount','Hitcount','次'),('heading_area','Heading 面積','mm²'))):
        ax=fig.add_axes([.085+i*.317,.23,.245,.49]);y=frame[name]-frame.groupby('subject')[name].transform('mean')
        slope_dots(ax,frame,y);ax.set_ylabel('相對個人平均（'+unit+'）',fontsize=15)
        r=models[name];c=r.get('coefficients',{}).get('theta_W')
        if r['status'] in ('SUCCESS','BOUNDARY'):
            grid=np.linspace(frame.theta_W.min(),frame.theta_W.max(),201);band=effect_band(grid,c['estimate'],c['se'],3)
            ax.plot(grid,band['estimate'],color=INK,lw=2);ax.fill_between(grid,band['lower'],band['upper'],color=INK,alpha=.13)
            np.testing.assert_allclose(effect_band([1],c['estimate'],c['se'],3)['lower'][0],r['ci_family3'][0],atol=1e-10)
            subtitle=f'β={c["estimate"]:.2f} {unit}／°\n校正後 {ptext(r["p_bonf3"])}'
            data['secondary_'+name]=dict(x=grid.tolist(),**band,coefficient=c,family_ci=r['ci_family3'])
        else:subtitle='模型狀態：'+r['status']
        ax.set_title(title+'\n'+subtitle,fontsize=17,pad=17);ax.set_xlabel('人內角度偏差（°）',fontsize=15)
    write_figure(fig,out,'MR_03_secondary',render)


def draw_people(out,frame,render,data):
    people=sorted(frame.subject.unique());aliases={s:'P'+str(i+1).zfill(2) for i,s in enumerate(people)}
    fig=canvas('附圖：每位受試者的 M–R 角度與 Score','每面板一人、四個條件；僅呈現配對點，不新增逐人檢定',
        '面板軸域各自設定，供觀察個別變化；不要以畫面的斜率大小比較不同人。圖中 P 編號僅為此簡報匿名代碼。')
    columns=4;rows=math_ceil(len(people)/columns)
    for i,s in enumerate(people):
        x=.07+(i%columns)*.24;y=.15+(rows-1-i//columns)*(.64/rows)
        ax=fig.add_axes([x,y,.18,.64/rows-.075]);g=frame[frame.subject==s]
        for _,r in g.iterrows():ax.scatter(r.mean_angle,r.Score,color=COLORS[r.condition],s=43);ax.annotate(r.condition,(r.mean_angle,r.Score),xytext=(4,3),textcoords='offset points',fontsize=9)
        ax.set_title(aliases[s],fontsize=13,pad=3);ax.tick_params(labelsize=9);ax.set_xlabel('M–R（°）',fontsize=10);ax.set_ylabel('Score',fontsize=10);decorate(ax)
    data['presentation_subject_aliases']=aliases
    write_figure(fig,out,'MR_A1_individuals',render)


def math_ceil(value):return int(np.ceil(value))


def draw_diagnostics(out,models,render):
    for name in ('primary','condition_adjusted','accuracy','hitcount','heading_area'):
        r=models[name]
        if r['status'] not in ('SUCCESS','BOUNDARY'):continue
        fig=canvas('模型診斷：'+name,'診斷用圖，不依結果刪值或更換已凍結模型','左：條件殘差與擬合值；右：常態 Q–Q。小樣本診斷與原始資料完整性一併解讀。')
        ax=fig.add_axes([.09,.20,.36,.56]);ax.scatter(r['fitted'],r['residuals'],color=INK,s=35);ax.axhline(0,color='#8A99AA');ax.set(xlabel='條件擬合值',ylabel='條件殘差');decorate(ax)
        ax=fig.add_axes([.59,.20,.35,.56]);stats.probplot(r['residuals'],plot=ax);ax.set(title='Normal Q–Q',xlabel='理論分位數',ylabel='排序殘差');decorate(ax)
        write_figure(fig,out,'MR_A2_diagnostic_'+name,render)


def briefing_report(out,stage,verify,pref,run,models,condition,sets,render):
    n=len(run['included_subjects']);trials=len(run['included_trials']);r=models['primary'];c=r.get('coefficients',{}).get('theta_W')
    if r['status']=='SUCCESS':
        lo,hi=c['ci95'];claim='支持正向人內關聯' if lo>0 else '方向為負向人內關聯' if hi<0 else '尚未提供明確的人內關聯證據'
        answer=f'M–R 主模型：每增加 1°，Score 差 {c["estimate"]:.2f} 分，95% CI [{lo:.2f}, {hi:.2f}]，{ptext(c["p"])}；{claim}。'
    else:answer='主模型 '+r['status']+'：'+r.get('reason','boundary variance')+'；不以另一模型取代正式結果。'
    summaries=[]
    for name,m in models.items():
        w=m.get('coefficients',{}).get('theta_W',{});b=m.get('coefficients',{}).get('theta_B',{})
        summaries.append(dict(model=name,status=m['status'],within=w.get('estimate'),CI95=w.get('ci95'),
            p=w.get('p'),p_Bonf3=m.get('p_bonf3'),CI_family3=m.get('ci_family3'),between=b.get('estimate'),between_CI95=b.get('ci95')))
    body=['# 中指–無名指 M–R 與 SmallFlick：內部簡報',answer,
        '定義更正：u=R.M.Finger2−R.M.Finger1，v=R.R.Finger2−R.R.Finger1。三維節段夾角，不稱純外展。先前I–M結果保留為歷史，不能代表本輪M–R。',
        f'原來源 {len(run["selected_subjects"])} 人、{len(run["selected_trials"])} 試次；M–R角度成功 {len(run["angle_success_trials"])}；主分析 {n} 人、{len(sets["table"])} 人×條件、{trials} 配對試次。',
        '固定20秒、start−1，不重扣first_frame；截窗後濾四點座標（二階Butterworth 10/.802Hz、SOS雙向odd pad9），再建向量及角度；主時間mean、次時間SD(ddof=0)。',
        '同一有效角度–Score試次等權平均；每格至少一試次且四條件完整才納入。整人無Score亦明列排除；來源/分數cells/兩套trial與原index/hash不變。',
        '## 主要、敏感度及次要',pd.DataFrame(summaries).to_html(index=False),
        f'實際 {n} 個受試者群組，Gaussian隨機截距、REML/BFGS與雙側normal Wald95% CI；小群組漸近推論可能低估不確定性，無小樣本df校正。',
        '主模型分開人內角度偏差與人間平均；產品調整為額外關聯敏感度，不當作獨立研究驗證。兩者皆非因果；不依p值更換角度摘要、檢定、切點或刪高值。',
        '次要accuracy/hitcount/heading三項Bonferroni×3，條件六比較另×6。Score算法未確認，accuracy/hitcount可能構成Score，不作獨立佐證。',
        '## 簡報主圖','![人內關聯](MR_01_angle_score.png)','![條件與差值](MR_02_conditions.png)','![次要分析](MR_03_secondary.png)',
        '## 納入與排除',pd.DataFrame(sets['subject_audit']).to_html(index=False),
        '所有原選定受試者都有一列INCLUDED/EXCLUDED；原I–M報告的漏列與固定12人文字在本輪均以實際集合替代，舊封存不改。',
        '## 條件統計','<pre>'+html.escape(__import__('json').dumps(condition,ensure_ascii=True,indent=2))+'</pre>',
        '## 附圖','![逐人圖](MR_A1_individuals.png)',
        '## 檔案與方法判定',
        '實作層：新M–R已知答案、第四點/角色/來源拒絕、M0/mutation/trace/impact；兩儀器代表先驗再全批，全部成功試次由獨立C3D/BA/scalar核對；統計另由Decimal/profile REML/GLS核對。',
        '檔案層：來源配對/分數cells/原index可追溯；Score沒有獨立時間戳或duration，不能由hash證明實驗計分起訖；貼點到生理意義仍有限。',
        '方法層：本次看過舊I–M結果後更正為M–R，屬同一資料再分析；研究者定義已更正，KB judge未提升。此資料的模型適切性/系統可比性/缺失非隨機等限制保留。',
        'Heading只按同motion SHA及原窗連既封存primary，按新有效配對集合等權平均。EMG/MVC沿用同來源儲存QC，通道貼點、完整逐試次同步/延遲/漂移、正式RMS處理及可用分母仍未決；不產正式RMS/%MVC。',
        '因果層：角度、heading、EMG與Score的關聯不能直接稱改善效果或中介機制。',
        '## 可追溯資料',
        f'[每試次CSV](../{stage.name}/trial_metrics.csv)',f'[每人每條件CSV](../{stage.name}/subject_condition.csv)',
        f'[完整納入/排除CSV](../{stage.name}/subject_audit.csv)',f'[四標記與無效原索引](../{pref.name}/four_marker_qc.json)',
        f'[配對與分數cells來源](../{pref.name}/pairs.json)',f'[模型/CI/診斷](../{stage.name}/models.json)',
        f'[角度失敗](../{stage.name}/failures.json)',f'[缺分數拒絕](../{stage.name}/score_rejections.json)',
        f'[獨立統計驗證](../{verify.name}/checks.json)','[圖表資料與CI](plot_data.json)','[簡報講稿](speaker_notes.md)']
    (out/'REPORT.md').write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    html_blocks=[]
    for line in body:
        if line.startswith('#'):html_blocks.append('<h2>'+html.escape(line.lstrip('# '))+'</h2>')
        elif line.startswith('!'):html_blocks.append('<img src="'+line.split('](')[1][:-1]+'">')
        elif line.startswith('['):
            label,url=line[1:].split('](');html_blocks.append('<p><a href="'+url[:-1]+'">'+html.escape(label)+'</a></p>')
        elif line.startswith('<'):html_blocks.append(line)
        else:html_blocks.append('<p>'+html.escape(line)+'</p>')
    (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font-family:Microsoft JhengHei,Arial;max-width:1400px;margin:32px auto;line-height:1.6}img{max-width:100%}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #bbb;padding:6px}pre{white-space:pre-wrap}</style>'+''.join(html_blocks),encoding='utf-8')
    notes=['# 內部簡報講稿',answer,
        '第一張：先交代這是中指–無名指四點3D角，不是先前I–M；每點是一人一條件，中心化回答同一人角度變化是否伴隨Score變化。右側條件調整模型估計的意義另說明。',
        '第二張：灰線看同人條件差，平均誤差棒不是獨立四組的標準差；右側六比較同時CI才用來解讀校正後配對差，不把接近門檻稱成已證明差異。',
        '第三張：accuracy/hitcount與Score可能有算式重疊，不把三張圖當三份獨立支持；heading是相同窗下的探索關聯，不是機制證明。',
        f'結尾：本次實際{n}人、{trials}配對試次；人數、缺值與方法限制照實交代。EMG未產正式RMS/%MVC，不能用來補因果故事。']
    (out/'speaker_notes.md').write_text('\n\n'.join(notes)+'\n',encoding='utf-8')


def build(root,stage,verify,out):
    verify_archive(stage);verify_archive(verify)
    checked=load(verify/'checks.json')
    if not checked['all_passed'] or checked['stage']['seal_sha256']!=sha(stage/'FINAL_HASHES.json'):raise ValueError('Independent verifier is not linked to this analysis.')
    run=load(stage/'run.json')
    if run['definition']!='M-R':raise ValueError('Refuse to present I-M as M-R.')
    frame=decompose(load(stage/'subject_condition.json'));models=load(stage/'models.json');condition=load(stage/'condition_statistics.json');sets=load(stage/'cohort_sets.json')
    font=style();render=[];data=dict(definition='M-R',source_analysis_sha256=sha(stage/'FINAL_HASHES.json'),
        point_rows=frame.to_dict('records'),main_CI='marginal95',secondary_CI='family95_Bonferroni3',
        paired_contrast_CI='family95_Bonferroni6',condition_errorbars='within95_CousineauMorey',individual_prediction_interval=False)
    n=len(run['included_subjects']);trials=len(run['included_trials'])
    draw_association(out,frame,models,n,trials,render,data);draw_conditions(out,frame,condition,n,render,data)
    draw_secondary(out,frame,models,n,render,data);draw_people(out,frame,render,data);draw_diagnostics(out,models,render)
    save(out/'plot_data.json',data);save(out/'render_checks.json',render)
    pref=source(root,run['preflight']['path']);verify_archive(pref,run['preflight']['seal_sha256'])
    briefing_report(out,stage,verify,pref,run,models,condition,sets,render)
    save(out/'run.json',dict(definition='M-R',purpose='internal presentation',font=font,provenance=provenance(),
        analysis=dict(path=stage.relative_to(root).as_posix(),seal_sha256=sha(stage/'FINAL_HASHES.json')),
        independent=dict(path=verify.relative_to(root).as_posix(),seal_sha256=sha(verify/'FINAL_HASHES.json')),
        figure_count=len(render),render_passed=True,method_judge='PROVISIONAL',formal_EMG=False))


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--independent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        build(root,source(root,str(a.stage.absolute().relative_to(root))),source(root,str(a.independent.absolute().relative_to(root))),out)
        seal(out);print('MR_INTERNAL_BRIEFING_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_MR_BRIEFING');return 1


if __name__=='__main__':raise SystemExit(main())
