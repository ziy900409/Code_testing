"""Read-only standalone A plot: angle and kill count, no EMG complete-case filter."""
import argparse
from datetime import datetime
import math
from pathlib import Path
import shutil
import sys
import traceback
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image,ImageStat
from angle_emg_score_report import matplotlib,Figure,Links
from emg_condition_figures import COLORS
from reproduction_io import UNIT,source,sha,load,verify_archive,new_archive,seal,provenance
from angle_emg_score_run import save
from repro_audit import validate_destination

SPEC=UNIT/'verification/accuracy_hittcount/ANGLE_HITTCOUNT_GROUP_PLOT_SPEC.md'
CONDITIONS=('B','I','DA','HS')
NAME='angle_hittcount_group_no_EMG'


def slope_band(x,estimate,low,high):
    x=np.asarray(x,float);bounds=np.array([x*low,x*high])
    return x*estimate,bounds.min(axis=0),bounds.max(axis=0)


def make_figure(out,f,model,task):
    matplotlib.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'font.size':12,
        'svg.fonttype':'none','axes.unicode_minus':True,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig=Figure(figsize=(15,6.6));axes=fig.subplots(1,2)
    for condition in CONDITIONS:
        q=f[f.condition==condition]
        axes[0].scatter(q.angle,q.hittcount,c=COLORS[condition],s=36,alpha=.72,label=condition)
        axes[1].scatter(q.angle_partial,q.angle_y_partial,c=COLORS[condition],s=36,alpha=.72,label=condition)
    axes[0].set(title='原始描述｜未調整',xlabel='中指—無名指平均夾角（度）',ylabel='hittcount：錄製擊殺數')
    axes[1].set(title='A 模型｜調整個人與滑鼠條件，不含 EMG',xlabel='調整個人／條件後的夾角（度）',ylabel='調整個人／條件後的擊殺數（差值）')
    coefficient=model['coefficients']['angle_W']
    x=np.linspace(f.angle_partial.min(),f.angle_partial.max(),200)
    line,lower,upper=slope_band(x,coefficient['estimate'],coefficient['ci_low'],coefficient['ci_high'])
    axes[1].fill_between(x,lower,upper,color='#777777',alpha=.18,zorder=1)
    axes[1].plot(x,line,c='#222222',lw=1.8,zorder=3)
    axes[1].axhline(0,c='#aaaaaa',lw=.8);axes[1].axvline(0,c='#dddddd',lw=.8)
    for ax in axes:
        ax.legend(title='滑鼠條件',ncol=4,frameon=False,fontsize=10)
        ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True)
    n=f.subject.nunique();obs=len(f)
    fig.suptitle(f'{task}｜夾角與擊殺數（hittcount）\n群體合併：{n}人、{obs}筆｜不拆個人面板｜模型沒有 EMG',fontsize=18,y=.98)
    effect=5*coefficient['estimate'];lo=5*coefficient['ci_low'];hi=5*coefficient['ci_high']
    fig.text(.5,.015,f'A模型：夾角每增加5度，擊殺數差 {effect:+.2f}，95%區間 [{lo:.2f}, {hi:.2f}]。\n'
        '左圖僅原始描述，未加調整模型線；右圖陰影為群聚斜率的單項95%區間，非個別預測區間。\n'
        '每點一筆錄製，推論以受試者群聚；計分涵蓋時長未確認，結果為次要探索、非因果。',ha='center',va='bottom',fontsize=10)
    fig.tight_layout(rect=(0,.15,1,.91))
    for ext in ('png','svg','pdf'):fig.savefig(out/(NAME+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
    fig.clear()


def run(a):
    root=a.data_root.absolute();validate_destination(root,a.output);out=new_archive(root,a.output)
    try:
        checks=[]
        def check(name,passed,**details):checks.append(dict(check=name,passed=bool(passed),**details))
        shutil.copyfile(__file__,out/Path(__file__).name);shutil.copyfile(SPEC,out/'SPEC.md');save(out/'code_version.json',provenance())
        validation=source(root,a.validation);verify_archive(validation);v=load(validation/'run.json')
        if v['status']!='PASS':raise ValueError('INDEPENDENT_VALIDATION_NOT_PASS')
        report=source(root,v['report']);verify_archive(report,v['report_seal_sha256'])
        key=a.task+'__hittcount__A__0';subset=report/'subsets'/(key+'.csv')
        before={'report_seal':sha(report/'FINAL_HASHES.json'),'validation_seal':sha(validation/'FINAL_HASHES.json'),
            'models':sha(report/'models.json'),'diagnostics':sha(report/'model_diagnostics.csv'),'A_subset':sha(subset),
            'script':sha(Path(__file__)),'spec':sha(SPEC)}
        save(out/'inputs_before.json',before)
        save(out/'source_chain.json',dict(validation=a.validation,validation_seal_sha256=before['validation_seal'],
            report=v['report'],report_seal_sha256=before['report_seal'],model_key=key))
        model=load(report/'models.json')[key]
        if model['status']!='EXPLORATORY_CR1_T' or model['predictors']!=['angle'] or model['outcome']!='hittcount':
            raise ValueError('ACCEPTED_ANGLE_ONLY_MODEL_REQUIRED')
        cols=['subject','task','condition','trial','angle','hittcount','angle_W','angle_partial','angle_y_partial','model_key']
        diagnostic=pd.read_csv(report/'model_diagnostics.csv',usecols=cols,float_precision='round_trip')
        f=diagnostic[diagnostic.model_key==key].copy().reset_index(drop=True)
        original=pd.read_csv(subset,usecols=['subject','condition','trial','angle','hittcount'],float_precision='round_trip').set_index('trial')
        check('A_subset_not_EMG_filtered',set(f.trial)==set(original.index) and not f.trial.duplicated().any() and
            len(f)==model['n_observations'] and f.subject.nunique()==model['n_subjects'])
        aligned=original.loc[f.trial]
        check('source_raw_values_and_identity_exact',np.array_equal(aligned.angle.to_numpy(),f.angle.to_numpy()) and
            np.array_equal(aligned.hittcount.to_numpy(),f.hittcount.to_numpy()) and
            np.array_equal(aligned.subject.to_numpy(),f.subject.to_numpy()) and
            np.array_equal(aligned.condition.to_numpy(),f.condition.to_numpy()))
        people=sorted(f.subject.unique())
        nuisance=np.column_stack([np.ones(len(f)),*[(f.subject==p).to_numpy(float) for p in people[1:]],
            *[(f.condition==c).to_numpy(float) for c in ('I','DA','HS') if c in set(f.condition)]])
        x=f.angle.to_numpy();y=f.hittcount.to_numpy()
        xp=x-nuisance@np.linalg.lstsq(nuisance,x,rcond=None)[0]
        yp=y-nuisance@np.linalg.lstsq(nuisance,y,rcond=None)[0]
        error=max(float(np.max(np.abs(xp-f.angle_partial))),float(np.max(np.abs(yp-f.angle_y_partial))))
        check('independent_nuisance_projection_replay',error<1e-8,max_error=error)
        coefficient=model['coefficients']['angle_W']
        check('independent_partial_slope_matches_sealed_A',abs(float(xp@yp/(xp@xp))-coefficient['estimate'])<1e-8)
        line,lo,hi=slope_band([-2,0,2],2,1,3)
        check('synthetic_line_and_negative_x_interval_bounds',np.allclose(line,[-4,0,4]) and np.allclose(lo,[-6,0,2]) and np.allclose(hi,[-2,0,6]))
        save(out/'model.json',model);f.to_csv(out/'figure_data.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
        shutil.copyfile(subset,out/'source_A_subset.csv')
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always');make_figure(out,f,model,a.task)
        save(out/'render_warnings.json',[dict(category=w.category.__name__,message=str(w.message)) for w in captured])
        check('no_missing_glyphs',not any('Glyph' in str(w.message) and 'missing' in str(w.message) for w in captured))
        with Image.open(out/(NAME+'.png')) as im:
            check('PNG_large_nonblank',im.width>=2000 and im.height>=1000 and max(ImageStat.Stat(im.convert('RGB')).stddev)>2)
        check('SVG_parseable',ET.parse(out/(NAME+'.svg')).getroot().tag.endswith('}svg'))
        check('PDF_header',(out/(NAME+'.pdf')).read_bytes().startswith(b'%PDF-'))
        c=coefficient;conclusion='區間跨0，尚無明確角度—擊殺數關聯證據。' if c['ci_low']<=0<=c['ci_high'] else '單項區間不跨0；仍須依原家族校正與探索性限制解讀。'
        content='<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>夾角與擊殺數：不含EMG</title><body style="font-family:Microsoft JhengHei,sans-serif;max-width:1450px;margin:32px auto;line-height:1.75">'
        content+=f'<h1>{a.task}：夾角—hittcount，不含EMG</h1><p>{f.subject.nunique()}人／{len(f)}筆。使用原A集合，不因EMG缺失裁減。'+conclusion+'</p>'
        content+=f'<a href="{NAME}.svg"><img style="width:100%" src="{NAME}.png" alt="全體合併原始夾角擊殺數散點及不含EMG的A模型調整圖"></a>'
        content+='<p>左圖為原始描述，沒有模型線。右圖調整個人差異與滑鼠條件，x／y都是調整後殘差，單位仍為度／擊殺數差；不含EMG。陰影是群聚斜率95%區間，非個別預測區間。原A家族6項維持，未因重出此圖縮小；不重估模型、訊號或重新選資料。計分時長未知，不能解讀成分析窗內的每秒擊殺率。看過Score後的次要探索，不作因果。</p>'
        content+=f'<p>每5度效果 {5*c["estimate"]:.4g}，95%區間 [{5*c["ci_low"]:.4g}, {5*c["ci_high"]:.4g}]；Bonferroni p={c["p_bonferroni"]:.4g}。</p>'
        links=[(NAME+'.png','PNG'),(NAME+'.svg','SVG'),(NAME+'.pdf','PDF'),('figure_data.csv','繪圖資料'),('model.json','原模型'),('SPEC.md','繪圖規格'),('checks.json','驗收'),('RUN.ps1','重跑指令'),('FINAL_HASHES.json','封存雜湊')]
        content+='<p>'+' · '.join(f'<a href="{p}">{label}</a>' for p,label in links)+'</p></body></html>'
        (out/'REPORT.html').write_text(content,encoding='utf-8')
        verify_archive(report,before['report_seal']);verify_archive(validation,before['validation_seal'])
        after={'report_seal':sha(report/'FINAL_HASHES.json'),'validation_seal':sha(validation/'FINAL_HASHES.json'),
            'models':sha(report/'models.json'),'diagnostics':sha(report/'model_diagnostics.csv'),'A_subset':sha(subset),
            'script':sha(Path(__file__)),'spec':sha(SPEC)}
        save(out/'inputs_after.json',after);check('source_archives_and_code_unchanged',before==after)
        parser=Links();parser.feed(content);missing=[p for p in parser.links if not (out/p).is_file() and p not in ('checks.json','RUN.ps1','FINAL_HASHES.json')]
        check('HTML_local_links_resolve',not missing,missing=missing)
        save(out/'checks.json',checks)
        if not all(c['passed'] for c in checks):raise ValueError('ANGLE_HITTCOUNT_GROUP_ACCEPTANCE_FAILED')
        (out/'RUN.ps1').write_text(f"& '{sys.executable}' -B '{Path(__file__).absolute()}' --data-root '{root}' --validation '{a.validation}' --task '{a.task}' --output (Join-Path '{root}' '6.Reproducibility/angle_hittcount_group_NEW_UNIQUE_NAME')\n",encoding='utf-8-sig')
        save(out/'run.json',dict(status='PASS_ANGLE_HITTCOUNT_GROUP_PRESENTATION_ONLY',task=a.task,
            completed_at=datetime.now().astimezone().isoformat(),n_subjects=int(f.subject.nunique()),n_observations=len(f),
            EMG_in_model=False,individual_panels=False,new_model_fit=False,checks_passed=len(checks),source_invariance=True))
        seal(out);print('SEALED_ANGLE_HITTCOUNT_GROUP_PLOT_PASS',flush=True);return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_ANGLE_HITTCOUNT_GROUP_PLOT',flush=True);return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--validation',required=True)
    p.add_argument('--task',choices=('LargeFlick','SmallFlick'),default='LargeFlick');p.add_argument('--output',type=Path,required=True)
    return run(p.parse_args())


if __name__=='__main__':raise SystemExit(main())
