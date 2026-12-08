"""Traditional Chinese report: paired condition responses and unpaired trial distributions."""
import html
from pathlib import Path
import re
import warnings

import matplotlib
from matplotlib import font_manager, ft2font
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image, ImageStat

from personal_condition_response import TASKS, METRICS, COMPARATORS, UNITS
from reproduction_io import dump

LABELS={'heading_area':'heading 面積','mr_angle_sd':'M–R 角度時間 SD'}
SELECT={'available':'可用試次（主描述）','complete':'兩條件完整試次（敏感度）'}
COLORS={'B':'#0072B2','I':'#D55E00','DA':'#009E73','HS':'#CC79A7'}


def tab(rows):
    return pd.DataFrame(rows).to_html(index=False,escape=True,float_format=lambda x:f'{x:.5g}',na_rep='不可估')


def write_report(out, records, result, references):
    folder=out/'figures';folder.mkdir()
    available={f.name for f in font_manager.fontManager.ttflist}
    font=next((v for v in ('Microsoft JhengHei','Noto Sans CJK TC','Microsoft YaHei') if v in available),None)
    assert font is not None, 'TRADITIONAL_CHINESE_FONT_REQUIRED'
    matplotlib.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':10,
        'svg.fonttype':'none','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    accepted=[]; figure_data=[]
    parts=['<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>個人條件反應</title>',
        '<style>body{font-family:"Microsoft JhengHei",sans-serif;max-width:1600px;margin:2em auto;padding:0 20px;line-height:1.65;color:#18232b}table{border-collapse:collapse;font-size:.88em}td,th{border:1px solid #ccc;padding:.4em}th{background:#edf3f6}img{width:100%;height:auto}details{margin:1em 0}a{color:#00689c}.notice{background:#eef4f7;padding:1em}section{border-top:2px solid #dce5eb;margin-top:3em}</style>',
        '<h1>個人條件反應：B 相對其他條件的動作與 Score 變化</h1>',
        '<p class="notice">本報告描述：不同受試者的 Δ動作 是否伴隨不同的 ΔScore。每點是一位受試者，每個任務、指標與比較對象各自建立集合。'
        '這是個人條件平均差的聯合分布；不能冒稱原有人內斜率，亦未估相關係數、顯著性或因果作用。方法判定維持 PROVISIONAL。</p>',
        '<p>Δ動作＝mean(B)−mean(C)；ΔScore＝mean(B)−mean(C)。每條件只使用 Score 與該動作皆有效且來源相符的錄製，試次等權平均。'
        '群體摘要再以受試者等權計算。B−I、B−DA、B−HS 分開；同一人可以出現在不同對比，不能把三個對比當成更多獨立受試者。</p>',
        '<p>散點的橫／縱軸零線區分本次差值方向；動作增加或減少不預設優劣。圖上數字標籤對應該對比下的受試者名單。'
        '逐試次分布的小點為錄製，橫短線為條件平均，括號為 n_B／n_C。橫向排列只供展示，不代表時間；沒有跨條件逐試次配對。</p>',
        '<p><a href="summaries.csv">摘要計算表</a> · <a href="points.csv">個人差值</a> · <a href="cells.csv">條件均值／SD／次數</a> · '
        '<a href="audit.csv">逐錄製納入／排除</a> · <a href="recordings.json">逐試次原值及來源</a> · '
        '<a href="figure_sets.json">每圖集合與排除名單</a> · <a href="independent_checks.json">分析內獨立核對</a> · '
        '<a href="references.json">固定來源 seal</a> · <a href="METHODS.md">來源／方法／限制</a> · <a href="RUN.ps1">重播命令</a></p>']

    primary=[s for s in result['summaries'] if s['selection']=='available']
    mixed=[s for s in primary if (s['motion_up_Score_up'] and s['motion_up_Score_down'])
           or (s['motion_down_Score_up'] and s['motion_down_Score_down'])]
    answer=(f'在 {len(primary)} 個分開的任務×指標×對比中，{len(mixed)} 個在同一動作差值方向下同時出現 Score 上升與下降。'
            '這些分布顯示本次個人條件反應存在差異，動作變化不能直接等同一致的成績變化。'
            '各組的方向、人數與資料量見下表及散點；這個組數是結果展示數，不是獨立受試者數。'
            '此輪只描述，不以視覺分布判定關聯強度、顯著性或個人反應的穩定性。')
    parts.append('<h2>描述性回答</h2><p>'+answer+'</p>')
    (out/'ANSWER.md').write_text('# 描述性回答\n\n'+answer+'\n',encoding='utf-8')

    def save(fig,name,sets):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for ext in ('png','svg'):fig.savefig(folder/(name+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
        glyph=[str(w.message) for w in caught if 'Glyph' in str(w.message) and 'missing' in str(w.message)]
        assert not glyph, 'MISSING_FIGURE_GLYPHS'
        pic=Image.open(folder/(name+'.png')).convert('RGB')
        assert pic.width>=1000 and sum(ImageStat.Stat(pic).var)>1,'EMPTY_FIGURE'
        svg=(folder/(name+'.svg')).read_text(encoding='utf-8')
        assert '<svg' in svg and name
        accepted.append(dict(figure=name,png_size=[pic.width,pic.height],nonempty=True,no_missing_glyphs=True))
        figure_data.append(dict(figure=name,panels=sets))
        return (f'<p><a href="figures/{name}.svg">SVG</a> · <a href="figures/{name}.png">PNG</a></p>'
                f'<a href="figures/{name}.svg"><img src="figures/{name}.png" alt="{html.escape(name)}" loading="lazy"></a>')

    for task in TASKS:
        for metric in METRICS:
            pp=[p for p in result['points'] if p['task']==task and p['metric']==metric]
            ss=[s for s in result['summaries'] if s['task']==task and s['metric']==metric]
            parts.append(f'<section><h2>{task} · {LABELS[metric]}（{UNITS[metric]}）</h2>')
            fig=Figure(figsize=(18,10),layout='constrained');axes=fig.subplots(2,3,squeeze=False)
            panel_sets=[]
            xs=[p['delta_motion'] for p in pp]+[0];ys=[p['delta_Score'] for p in pp]+[0]
            def bounds(v):
                a,b=min(v),max(v);pad=(b-a)*.12 if b>a else max(abs(a)*.1,1.)
                return a-pad,b+pad
            names=[]
            for row,selection in enumerate(('available','complete')):
                for col,c in enumerate(COMPARATORS):
                    selected=[p for p in pp if p['comparator']==c and (selection=='available' or p['complete'])]
                    ax=axes[row,col];ax.axhline(0,color='#777',lw=.8);ax.axvline(0,color='#777',lw=.8)
                    ax.scatter([p['delta_motion'] for p in selected],[p['delta_Score'] for p in selected],
                               s=42,color=COLORS[c],edgecolor='black',linewidth=.4,zorder=3)
                    subjects=[p['subject'] for p in selected]
                    for i,p in enumerate(selected,1):ax.annotate(str(i),(p['delta_motion'],p['delta_Score']),xytext=(4,4),textcoords='offset points',fontsize=8)
                    ax.set(xlabel=f'Δ{LABELS[metric]}（{UNITS[metric]}）',ylabel='ΔScore（原單位）',
                           title=f'B−{c} · {SELECT[selection]}\nn = {len(selected)}',xlim=bounds(xs),ylim=bounds(ys))
                    if not selected:ax.text(.5,.6,'無可用受試者',transform=ax.transAxes,ha='center')
                    fs=next(s for s in result['figure_sets'] if (s['task'],s['metric'],s['comparator'],s['selection'])==(task,metric,c,selection))
                    panel_sets.append(fs)
                    names.extend(dict(集合=SELECT[selection],對比='B−'+c,圖中標籤=i,受試者=s) for i,s in enumerate(subjects,1))
            fig.suptitle(f'{task} · 個人條件反應 · 一點一人；兩種集合共用座標尺度')
            parts.append(save(fig,f'{task}_{metric}_responses',panel_sets))
            parts.append('<details><summary>散點標籤與各面板名單</summary>'+tab(names)+'</details>')
            summary=[]
            for s in ss:
                summary.append(dict(對比='B−'+s['comparator'],集合=SELECT[s['selection']],人數=s['n'],
                    平均Δ動作=s['mean_delta_motion'],平均ΔScore=s['mean_delta_Score'],
                    動作增且Score增=s['motion_up_Score_up'],動作增且Score減=s['motion_up_Score_down'],
                    動作減且Score增=s['motion_down_Score_up'],動作減且Score減=s['motion_down_Score_down'],零軸上=s['on_axis']))
            parts.append(tab(summary))
            for selection in ('available','complete'):
                fig=Figure(figsize=(19,10),layout='constrained');axes=fig.subplots(2,3,squeeze=False);panel_sets=[]
                for col,c in enumerate(COMPARATORS):
                    selected=[p for p in pp if p['comparator']==c and (selection=='available' or p['complete'])]
                    for row,(column,label,unit) in enumerate(((metric,LABELS[metric],UNITS[metric]),('Score','Score','原單位'))):
                        ax=axes[row,col]
                        for i,p in enumerate(selected):
                            for condition,offset,marker,ids in (('B',-.15,'o',p['B_rows']),(c,.15,'^',p['C_rows'])):
                                values=[records[j][column] for j in ids]
                                xx=i+offset+np.linspace(-.045,.045,len(values))
                                ax.scatter(xx,values,s=26,c=COLORS[condition],marker=marker,alpha=.8,label=condition if i==0 else None)
                                ax.plot([i+offset-.09,i+offset+.09],[np.mean(values)]*2,color='black',lw=1.5)
                        labels=[p['subject']+f"\n({p['n_B']}/{p['n_C']})" for p in selected]
                        ax.set_xticks(range(len(labels)),labels,rotation=70,ha='right',fontsize=8)
                        ax.set(ylabel=f'{label}（{unit}）',title=f'B−{c} · n={len(selected)} 人',xlabel='受試者（n_B／n_C）；展示順序無時間意義')
                        if selected:ax.legend(frameon=False,ncol=2)
                        else:ax.text(.5,.5,'無可用受試者',transform=ax.transAxes,ha='center')
                    fs=next(s for s in result['figure_sets'] if (s['task'],s['metric'],s['comparator'],s['selection'])==(task,metric,c,selection))
                    panel_sets.append(fs)
                fig.suptitle(f'{task} · {LABELS[metric]} 與同集合 Score · {SELECT[selection]} · 點為試次、橫短線為平均')
                parts.append('<details><summary>'+SELECT[selection]+'：逐試次分布與條件平均</summary>'+save(fig,f'{task}_{metric}_trials_{selection}',panel_sets)+'</details>')
            relevant=[p for p in result['points'] if p['task']==task and p['metric']==metric]
            parts.append('<details><summary>個人差值、兩條件均值、試次數與 sample SD</summary>'+tab(relevant)+'</details></section>')
    parts += ['<section><h2>來源、方法與限制</h2>',
        '<p>數值承接已 PASS 並固定 seal 的四任務主分析；不使用 SmallFlick M2 重建值。原來源 hash、上游 seal、原 Score cells 及本次聚合集合另行核對。'
        '新增獨立核對以 statistics 重算本次條件均值、sample SD、差值、受試者等權摘要及每圖名單；動作的原始訊號演算法驗證沿固定的既有外部 PASS，沒有宣稱重新獨立實作所有訊號處理。</p>',
        '<p>各任務與指標／對比的集合不同，摘要不可當成同一批人的跨指標比較。每條件不足兩次時 sample SD 留空；GridShot 預期單次，無跨試次 SD。'
        '試次變異、量測誤差及缺失選擇均可能影響個人差值；主描述與完整敏感度並列，但完整者亦可能有選擇偏差。未自動為少次試驗產生精確的個人差值 95%CI。</p>',
        '<p>四象限數量只描述本次差值的方向分布，不將個人標記為穩定「受益者／不受益者」。不作因果或中介解釋；動作增減無優劣預設。'
        '此輪未用相關檢定或回歸線判定方向一致性；散點的視覺分布不能支持顯著相關或預測的結論。不同任務的原始 Score 不合併。</p>',
        '<p>封存與驗證狀態見本階段 run.json、FINAL_HASHES.json 及另建的封存後獨立驗證階段；重播必須指定新目錄。'
        '來源、版本與方法詳見 <a href="METHODS.md">METHODS.md</a>、<a href="code_version.json">code_version.json</a>、<a href="references.json">references.json</a>。</p></section></html>']
    text='\n'.join(parts)
    assert '\ufffd' not in text
    (out/'REPORT.html').write_text(text,encoding='utf-8')
    links=re.findall(r'(?:href|src)="([^"]+)"',text)
    for link in links:assert (out/link).is_file(),link
    dump(out/'figure_manifest.json',figure_data)
    dump(out/'report_acceptance.json',dict(passed=True,font=font,figures=accepted,links_checked=len(links),figure_pairs=len(accepted)))
