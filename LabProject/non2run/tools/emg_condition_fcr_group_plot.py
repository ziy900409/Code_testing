"""Group panels of sealed B-reference EMG contrasts; no new model or selection."""
from __future__ import annotations

import argparse
from datetime import datetime
import html
from html.parser import HTMLParser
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
from angle_emg_score_report import matplotlib,font_manager,Figure
from reproduction_io import UNIT,source,sha,load,verify_archive,new_archive,seal,provenance
from angle_emg_score_run import save
from repro_audit import validate_destination

TASKS=('GridShot','LargeFlick','SmallFlick','SmallTrack')
CONTRASTS=('I-B','HS-B','DA-B')
MUSCLE='Flexor Carpi Radialis'
SPEC=UNIT/'verification/emg_condition_activity/GROUP_PLOT_SPEC.md'
REVERSE_SPEC=UNIT/'verification/emg_condition_activity/GROUP_PLOT_REVERSE_SPEC.md'
NAME='FCR_B_reference_group_four_tasks'


def convert_ratios(values):
    values=np.asarray(values,float)
    if not np.isfinite(values).all() or np.any(values<=0):raise ValueError('INVALID_POSITIVE_RATIO')
    return 100*(values-1)


def orient_ratios(ratios,lower,upper,orientation='others-over-B'):
    """Invert a ratio and swap its interval limits; retain the old display option."""
    ratios,lower,upper=(np.asarray(v,float) for v in (ratios,lower,upper))
    for v in (ratios,lower,upper):convert_ratios(v)
    if not(ratios.shape==lower.shape==upper.shape) or np.any(lower>ratios) or np.any(ratios>upper):
        raise ValueError('INVALID_RATIO_INTERVAL')
    if orientation=='others-over-B':return ratios.copy(),lower.copy(),upper.copy()
    if orientation=='B-over-others':return 1/ratios,1/upper,1/lower
    raise ValueError('UNKNOWN_CONTRAST_ORIENTATION')


def figure(out,table,orientation='others-over-B'):
    matplotlib.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'font.size':11,
        'svg.fonttype':'none','axes.unicode_minus':True,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42})
    fig=Figure(figsize=(14,9));axes=fig.subplots(2,2,sharey=True).ravel()
    colors=('#0072B2','#009E73','#D55E00');markers=('o','s','^')
    lower=min(-10,float(table.change_ci_low.min()));upper=max(10,float(table.change_ci_high.max()))
    span=upper-lower;limits=(lower-.16*span,upper+.13*span)
    for ax,task in zip(axes,TASKS):
        f=table[table.task==task].set_index('contrast').loc[list(CONTRASTS)]
        ax.axhline(0,color='#444444',lw=1.3,ls='--',zorder=1)
        ax.text(.98,.96,'虛線：B＝對比條件' if orientation=='B-over-others' else '虛線：B＝0% 基準',
                ha='right',va='top',transform=ax.transAxes,fontsize=10,color='#444444')
        for i,(r,color,marker) in enumerate(zip(f.itertuples(),colors,markers)):
            ax.errorbar(i,r.change_percent,yerr=np.array([[r.change_percent-r.change_ci_low],
                [r.change_ci_high-r.change_percent]]),fmt=marker,color=color,ms=9,lw=2.1,capsize=6,zorder=3)
            ax.annotate(f'{r.change_percent:+.1f}%',(i,r.change_percent),xytext=(14,0),textcoords='offset points',
                        va='center',color=color,fontsize=12,fontweight='bold',
                        bbox=dict(facecolor='white',alpha=.92,edgecolor='none',pad=1.5))
        ax.set_xticks(range(3),[(f'B 相對 {c[:-2]}' if orientation=='B-over-others' else f'{c[:-2]} 相對 B')+
            f'\n配對 n={int(n)}人' for c,n in zip(CONTRASTS,f.n)])
        ax.set_xlim(-.45,2.7);ax.set_ylim(limits);ax.set_title(task,fontsize=15,fontweight='bold',pad=12)
        ax.set_ylabel('B 的橈側屈腕肌 RMS 相對對比條件的差異（%）' if orientation=='B-over-others' else '橈側屈腕肌 RMS 相對 B 的變化（%）')
        ax.yaxis.grid(True,alpha=.16);ax.set_axisbelow(True)
    fig.suptitle('橈側屈腕肌｜'+('B 相對 I、HS、DA' if orientation=='B-over-others' else '四項任務的 B 條件對照')+
        '\n四任務群體摘要：先做同人比較，再彙整；不拆個人面板',fontsize=18,y=.98)
    fig.text(.5,.015,'點＝人內比值幾何平均的相對變化；誤差棒＝單項95%區間（未作同時區間校正）。\n'
        '原始名冊12人；各對比依有效資料納入，缺值不補零。這是RMS相對變化，不是%MVC；原96項檢定家族不變。',
        ha='center',va='bottom',fontsize=10)
    fig.tight_layout(rect=(0,.10,1,.97))
    for ext in ('png','svg','pdf'):
        fig.savefig(out/(NAME+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
    fig.clear()


def run(a):
    root=a.data_root.absolute();validate_destination(root,a.output)
    out=new_archive(root,a.output)
    try:
        checks=[]
        def check(name,passed,**details):checks.append(dict(check=name,passed=bool(passed),**details))
        shutil.copyfile(__file__,out/Path(__file__).name);shutil.copyfile(SPEC,out/'SPEC.md')
        reverse=a.orientation=='B-over-others'
        if reverse:shutil.copyfile(REVERSE_SPEC,out/'REVERSE_SPEC.md')
        save(out/'code_version.json',provenance())
        validation=source(root,a.validation);verify_archive(validation)
        vr=load(validation/'run.json')
        if vr['status']!='PASS':raise ValueError('UPSTREAM_INDEPENDENT_VALIDATION_NOT_PASS')
        report=source(root,vr['report']);verify_archive(report,vr['report_seal_sha256'])
        before={'report_seal':sha(report/'FINAL_HASHES.json'),'validation_seal':sha(validation/'FINAL_HASHES.json'),
                'paired_effects':sha(report/'paired_effects.csv'),'paired_subject_contrasts':sha(report/'paired_subject_contrasts.csv'),
                'script':sha(Path(__file__)),'spec':sha(SPEC)}
        if reverse:before['reverse_spec']=sha(REVERSE_SPEC)
        save(out/'inputs_before.json',before)
        save(out/'source_chain.json',dict(validation=a.validation,validation_seal_sha256=before['validation_seal'],
            report=vr['report'],report_seal_sha256=before['report_seal'],selection='PASS verification and exact report seal; no latest-date selection',
            orientation=a.orientation))
        save(out/'display_definition.json',dict(orientation=a.orientation,
            formula='100 * (B / comparison_condition - 1)' if reverse else '100 * (comparison_condition / B - 1)',
            interval='100*(1/old_upper-1), 100*(1/old_lower-1)' if reverse else '100*(old_lower-1), 100*(old_upper-1)',
            aggregate='Geometric mean of same-person ratios',unit='Relative RMS percent; not percent MVC',
            model_refitted=False,original_p_values_retained=True))
        raw=pd.read_csv(report/'paired_effects.csv',float_precision='round_trip')
        table=raw[(raw.muscle==MUSCLE)&(raw.system=='All')].copy()
        if len(table)!=len(TASKS)*len(CONTRASTS) or table.duplicated(['task','contrast']).any():
            raise ValueError('GROUP_CONTRAST_SET_INCOMPLETE_OR_DUPLICATED')
        if set(zip(table.task,table.contrast))!={(t,c) for t in TASKS for c in CONTRASTS}:
            raise ValueError('GROUP_CONTRAST_MEMBERSHIP_MISMATCH')
        ratios,low,high=orient_ratios(table.geometric_ratio,table.ratio_ci_low,table.ratio_ci_high,a.orientation)
        table['display_contrast']=table.contrast.map(lambda c:'B-'+c[:-2] if reverse else c)
        table['display_ratio']=ratios;table['display_ratio_ci_low']=low;table['display_ratio_ci_high']=high
        table['display_mean_log2_ratio']=-table.mean_log2_ratio if reverse else table.mean_log2_ratio
        table['display_increased']=table.decreased if reverse else table.increased
        table['display_decreased']=table.increased if reverse else table.decreased
        table['orientation']=a.orientation
        table['change_percent']=convert_ratios(ratios)
        table['change_ci_low']=convert_ratios(low)
        table['change_ci_high']=convert_ratios(high)
        check('synthetic_ratio_to_relative_percent_known_answers',np.allclose(convert_ratios([.5,1,2]),[-50,0,100],rtol=0,atol=1e-12))
        check('direction_counts_and_missingness',bool(((table.increased+table.decreased+table.exact_equal)==table.n).all()
            and ((table.n+table.missing_n)==table.expected_n).all()))
        scalar_errors=[]
        from decimal import Decimal,localcontext
        for r in table.itertuples():
            with localcontext() as ctx:
                ctx.prec=50
                source_values=(r.geometric_ratio,r.ratio_ci_high,r.ratio_ci_low) if reverse else (r.geometric_ratio,r.ratio_ci_low,r.ratio_ci_high)
                scalar_values=[float(100*((1/Decimal(str(v)) if reverse else Decimal(str(v)))-1)) for v in source_values]
            scalar_errors.extend(abs(x-y) for x,y in zip((r.change_percent,r.change_ci_low,r.change_ci_high),scalar_values))
        check('independent_scalar_percent_conversion',max(scalar_errors)<1e-10,max_error=max(scalar_errors))
        check('sealed_log_mean_matches_geometric_ratio',np.allclose(np.exp2(table.mean_log2_ratio),table.geometric_ratio,rtol=1e-12,atol=1e-12))
        check('oriented_log_mean_matches_display_ratio',np.allclose(np.exp2(table.display_mean_log2_ratio),table.display_ratio,rtol=1e-12,atol=1e-12))
        known=orient_ratios([.5,1,2],[.5,1,2],[.5,1,2],'B-over-others')[0]
        check('reverse_ratio_known_answers',np.allclose(convert_ratios(known),[100,0,-50],rtol=0,atol=1e-12))
        known,lo,hi=orient_ratios([.8],[.5],[1.],'B-over-others')
        check('reverse_interval_bounds_and_non_symmetric_percent',np.allclose(known,[1.25]) and np.allclose(lo,[1]) and
            np.allclose(hi,[2]) and np.allclose(convert_ratios(known),[25]))
        paired=pd.read_csv(report/'paired_subject_contrasts.csv',float_precision='round_trip')
        save(out/'paired_source_schema.json',dict(columns=paired.columns.tolist()))
        member_checks=[];mean_errors=[];oriented_errors=[];direction_checks=[]
        for r in table.itertuples():
            people=paired[(paired.muscle==MUSCLE)&(paired.task==r.task)&(paired.contrast==r.contrast)&paired.log2_ratio.notna()]
            expected=set(r.subjects.split('|'))
            member_checks.append(dict(task=r.task,contrast=r.contrast,n=len(people),
                passed=len(people)==int(r.n) and people.subject.nunique()==len(people) and set(people.subject)==expected))
            mean_errors.append(abs(math.fsum(people.log2_ratio)/len(people)-r.mean_log2_ratio))
            original_logs=[math.log2(float(c)/float(b)) for b,c in zip(people.B_activity,people.C_activity)]
            display_logs=[math.log2(float(b)/float(c)) if reverse else value for b,c,value in zip(people.B_activity,people.C_activity,original_logs)]
            oriented_errors.append(abs(math.fsum(display_logs)/len(display_logs)-r.display_mean_log2_ratio))
            direction_checks.append(sum(v>0 for v in display_logs)==int(r.display_increased) and
                                    sum(v<0 for v in display_logs)==int(r.display_decreased))
        save(out/'membership_checks.json',member_checks)
        check('independent_paired_people_and_log_means',all(r['passed'] for r in member_checks) and max(mean_errors)<1e-10,
              max_mean_error=max(mean_errors),contrasts=len(member_checks))
        check('independent_activity_values_oriented_means_and_directions',max(oriented_errors)<1e-10 and all(direction_checks),
              max_mean_error=max(oriented_errors))
        shutil.copyfile(report/'paired_effects.csv',out/'source_paired_effects.csv')
        shutil.copyfile(report/'paired_subject_contrasts.csv',out/'source_paired_subject_contrasts.csv')
        table.to_csv(out/'figure_data.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always');figure(out,table,a.orientation)
        glyph_warnings=[str(w.message) for w in captured if 'Glyph' in str(w.message) and 'missing' in str(w.message)]
        save(out/'render_warnings.json',[dict(category=w.category.__name__,message=str(w.message)) for w in captured])
        check('no_missing_glyph_warnings',not glyph_warnings,count=len(glyph_warnings))
        with Image.open(out/(NAME+'.png')) as im:
            check('PNG_large_and_nonblank',im.width>=2000 and im.height>=1200 and max(ImageStat.Stat(im.convert('RGB')).stddev)>2,width=im.width,height=im.height)
        svg=ET.parse(out/(NAME+'.svg'));check('SVG_parseable',svg.getroot().tag.endswith('}svg'))
        check('PDF_header',(out/(NAME+'.pdf')).read_bytes().startswith(b'%PDF-'))
        show=table[['task','display_contrast','n','missing_n','change_percent','change_ci_low','change_ci_high','display_increased','display_decreased','p_sign_bonferroni']].copy()
        content='<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>橈側屈腕肌：四任務B對照群體圖</title>'
        content+='<style>body{font-family:Microsoft JhengHei,sans-serif;max-width:1450px;margin:32px auto;padding:0 20px;line-height:1.75}img{width:100%}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border-bottom:1px solid #ddd}.scroll{overflow:auto}</style><body>'
        content+='<h1>橈側屈腕肌：四項任務的B條件對照</h1><p>群體摘要，不拆個人面板。原始名冊12人，實際配對依資料可用性，缺值不補零。'
        content+=('先平均每人各條件有效試次，再計算該人的B／對比條件（I、HS或DA）；群體使用幾何平均比值。' if reverse else
                  '先平均每人各條件有效試次，再比較該人的條件與自己的B；群體使用幾何平均比值。')+'原始跨人微伏振幅沒有直接平均。</p>'
        content+=f'<a href="{NAME}.svg"><img src="{NAME}.png" alt="四任務群體RMS相對B變化與單項95%區間"></a>'
        content+=('<p>正值表示B高於對比條件，負值表示B較低；虛線0%表示B等於對比條件。公式100×(B／對比條件−1)，分母是各對比條件；不是將原百分比只乘−1。' if reverse else
                   '<p>負值表示相對B較低，正值表示較高；虛線B=0%。')+'這是RMS相對百分比，不是%MVC或百分點。'
        content+='誤差棒為原封存平均log比值的單項95%區間，不是個人預測區間，也未校正成同時區間。'
        content+='原定96項比較家族保留；表列校正p來自精確符號檢定，與平均log比值區間的估計對象不同，不能混作同一檢定。</p>'
        content+='<div class="scroll">'+show.to_html(index=False,float_format=lambda x:f'{x:.3g}',escape=True)+'</div>'
        content+='<p>本輪只改群體呈現，不重算原訊號或模型、不按結果挑人。正式MVC未建立、Cortex延遲／漂移無紀錄與小樣本等限制沿原分析保留。活動差不能推論成績改善或因果。</p>'
        links=[(NAME+'.png','PNG'),(NAME+'.svg','SVG'),(NAME+'.pdf','PDF'),('figure_data.csv','繪圖數值'),('source_chain.json','來源鏈'),('SPEC.md','繪圖規格'),('checks.json','驗收'),('RUN.ps1','重跑指令'),('FINAL_HASHES.json','封存雜湊')]
        if reverse:links.insert(6,('REVERSE_SPEC.md','B相對其他條件的反向規格'))
        content+='<p>'+' · '.join(f'<a href="{p}">{label}</a>' for p,label in links)+'</p></body></html>'
        (out/'REPORT.html').write_text(content,encoding='utf-8')
        # Only the display ratio denominator changes; no model/p-value/recording is changed.
        after={'report_seal':sha(report/'FINAL_HASHES.json'),'validation_seal':sha(validation/'FINAL_HASHES.json'),
               'paired_effects':sha(report/'paired_effects.csv'),'paired_subject_contrasts':sha(report/'paired_subject_contrasts.csv'),
               'script':sha(Path(__file__)),'spec':sha(SPEC)}
        if reverse:after['reverse_spec']=sha(REVERSE_SPEC)
        verify_archive(report,before['report_seal']);verify_archive(validation,before['validation_seal'])
        save(out/'inputs_after.json',after);check('sealed_inputs_code_and_spec_unchanged',before==after)
        check('copied_tables_byte_identical',sha(out/'source_paired_effects.csv')==before['paired_effects'] and
              sha(out/'source_paired_subject_contrasts.csv')==before['paired_subject_contrasts'])
        class Links(HTMLParser):
            def __init__(self):super().__init__();self.links=[]
            def handle_starttag(self,tag,attrs):
                for k,v in attrs:
                    if k in ('href','src') and v:self.links.append(v)
        parser=Links();parser.feed(content)
        deferred={'checks.json','RUN.ps1','FINAL_HASHES.json'}
        missing=[s for s in parser.links if not (out/s).is_file() and s not in deferred]
        check('HTML_local_links_resolve',not missing,missing=missing)
        save(out/'checks.json',checks)
        if not all(c['passed'] for c in checks):raise ValueError('GROUP_FIGURE_ACCEPTANCE_FAILED')
        (out/'RUN.ps1').write_text(f"& '{sys.executable}' -B '{Path(__file__).absolute()}' --data-root '{root}' --validation '{a.validation}' --orientation '{a.orientation}' --output (Join-Path '{root}' '6.Reproducibility/FCR_group_B_NEW_UNIQUE_NAME')\n",encoding='utf-8-sig')
        save(out/'run.json',dict(status='PASS_GROUP_PRESENTATION_ONLY',completed_at=datetime.now().astimezone().isoformat(),
            muscle=MUSCLE,task_panels=4,individual_panels=False,all_valid_paired_people_included=True,
            twelve_people_not_assumed_for_missing_pairs=True,new_model_or_signal_processing=False,
            pointwise_intervals=True,original_comparison_family=96,formal_percent_MVC=False,orientation=a.orientation,
            source_invariance=True,checks_passed=len(checks)))
        seal(out);print('SEALED_FCR_GROUP_FOUR_TASK_FIGURE_PASS',flush=True);return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_FCR_GROUP_FIGURE_SEE_RESEARCH_FAILURE_LOG',flush=True);return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--validation',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--orientation',choices=('others-over-B','B-over-others'),default='others-over-B')
    return run(p.parse_args())


if __name__=='__main__':raise SystemExit(main())
