"""New report stage: verify an analysis seal, correct semantics, preserve all model numbers."""
import argparse
import html
from pathlib import Path
import re
import shutil
import subprocess
import traceback

import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy import stats

from asymmetry_emg_semantics import correct_labels, quality_flags, numbers
from asymmetry_exploration import TASK_SECONDS
from asymmetry_exploration import joint_score_model, numeric_cell
from asymmetry_exploration_run import MUSCLES, save, coefficient
from reproduction_io import UNIT, REPO, load, new_archive, seal, sha, verify_archive, source, snapshot
from repro_audit import validate_destination


NOTE=('EMG欄位覆核：MedFreq保存的是中位頻率趨勢斜率（median_frequency_slope），'
      'iMVCslope保存的是振幅趨勢斜率（amplitude_slope）；兩者均以資料列索引回歸，'
      '不直接解讀成每秒斜率，也不將負斜率當作負振幅。此標示由固定候選程式來源支持，'
      '歷史處理窗／同步／MVC仍未驗證。所有已擬合模型的數值保持不變，原分析封存不改。')


def emg_heatmap(out,frame):
    matplotlib.rcParams.update({'font.family':'Microsoft JhengHei','axes.unicode_minus':False,'pdf.fonttype':42})
    fig=Figure(figsize=(16,8),layout='constrained');axes=fig.subplots(1,2)
    for ax,metric,title in zip(axes,('mean','median_frequency_slope'),
                               ('舊表平均振幅','舊表中位頻率趨勢斜率')):
        matrix=np.full((8,4),np.nan)
        for i,muscle in enumerate(MUSCLES):
            for j,task in enumerate(TASK_SECONDS):
                row=frame[(frame.muscle==muscle)&(frame.task==task)&(frame.metric==metric)]
                if len(row):matrix[i,j]=row.iloc[0].angle_emg_beta_sd_per_degree
        limit=max(.05,float(np.nanmax(abs(matrix))) if np.isfinite(matrix).any() else .05)
        im=ax.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set(xticks=range(4),xticklabels=list(TASK_SECONDS),yticks=range(8),yticklabels=MUSCLES,title=title)
        ax.tick_params(axis='x',rotation=30)
        for i in range(8):
            for j in range(4):
                ax.text(j,i,f'{matrix[i,j]:.2f}' if np.isfinite(matrix[i,j]) else '未估',
                        ha='center',va='center',fontsize=9)
        fig.colorbar(im,ax=ax,label='舊表指標 cell SD / 角度1°；已調整產品')
    fig.suptitle('EMG探索｜未驗證舊處理與同步；顏色不代表顯著、疲勞診斷或因果',fontsize=15)
    fig.savefig(out/'emg_heatmap.png',dpi=180);fig.savefig(out/'emg_heatmap.pdf');fig.clear()


def diagnostics(out):
    models=load(out/'performance_models.json');rows=[]
    fig=Figure(figsize=(14,14),layout='constrained');axes=fig.subplots(4,2)
    for pair,task in zip(axes,TASK_SECONDS):
        model=models.get(task+'/Score/unadjusted',{})
        residual=np.asarray(model.get('residuals',[]));fitted=np.asarray(model.get('fitted',[]))
        if len(residual):
            pair[0].scatter(fitted,residual,s=25,alpha=.7);pair[0].axhline(0,color='black',lw=1)
            pair[0].set(title=task+'：條件殘差',xlabel='模型擬合分數',ylabel='殘差')
            (x,y),(slope,intercept,_)=stats.probplot(residual,dist='norm')
            pair[1].scatter(x,y,s=25,alpha=.7);pair[1].plot(x,intercept+slope*x,c='black',lw=1)
            pair[1].set(title=task+'：常態Q–Q',xlabel='常態理論分位',ylabel='殘差分位')
        else:
            for ax in pair:ax.set_title(task+'：模型未成功')
        for kind in ('unadjusted','condition_adjusted'):
            m=models.get(task+'/Score/'+kind,{})
            rows.append(dict(task=task,model=kind,status=m.get('status'),
                shapiro_p=m.get('residual_shapiro',{}).get('p'),
                design_condition_number=m.get('condition_number'),variance_ratio=m.get('variance_ratio')))
    fig.suptitle('表現主模型診斷｜常態檢查為描述，不據此刪除受試者或選模型',fontsize=16)
    fig.savefig(out/'model_diagnostics.png',dpi=150);fig.savefig(out/'model_diagnostics.pdf');fig.clear()
    frame=pd.DataFrame(rows);frame.to_csv(out/'model_diagnostics.csv',index=False,encoding='utf-8-sig')
    loso=pd.DataFrame(load(out/'leave_one_subject_out.json')) if (out/'leave_one_subject_out.json').exists() else pd.DataFrame()
    if not loso.empty:
        counts=loso.groupby('task').agg(successful_fits=('beta','count'),
            beta_min=('beta','min'),beta_max=('beta','max')).reset_index()
        counts.to_csv(out/'leave_one_subject_out_summary.csv',index=False,encoding='utf-8-sig')
    else:counts=pd.DataFrame()
    return frame,counts


def signal_sensitivity(out):
    frame=pd.read_csv(out/'emg_summary.csv')
    needed={'joint_emg_p_bonf160','angle_emg_p_bonf160'}
    if not needed.issubset(frame):return pd.DataFrame()
    signals=frame[(frame.joint_emg_p_bonf160<.05)|(frame.angle_emg_p_bonf160<.05)]
    cohorts=load(out/'emg_cohorts.json');models=load(out/'emg_models.json');rows=[]
    for r in signals.to_dict('records'):
        key=r['task']+'/'+r['metric']+'/'+r['muscle'];c=cohorts[key]
        table=[x for x in c['all_available_cells'] if x['subject'] in c['included_subjects']]
        replay=joint_score_model(table)
        expected=coefficient(models[key]['score_joint'],'emg_W');actual=coefficient(replay,'emg_W')
        if expected and actual:
            np.testing.assert_allclose(actual['estimate'],expected['estimate'],atol=1e-7,rtol=1e-8)
        for subject in c['included_subjects']:
            result=joint_score_model([x for x in table if x['subject']!=subject]);e=coefficient(result,'emg_W')
            rows.append(dict(task=r['task'],metric=r['metric'],muscle=r['muscle'],left_out=subject,
                n_subjects=len(c['included_subjects'])-1,status=result['status'],
                beta=e.get('estimate'),ci_low=e.get('ci95',[None,None])[0],
                ci_high=e.get('ci95',[None,None])[1],p=e.get('p'),
                p_bonf160=min(1.,160*e['p']) if e else None,
                interpretation='POST_HOC_DESCRIPTIVE_SENSITIVITY_NOT_INDEPENDENT_CONFIRMATION'))
    save(out/'emg_signal_sensitivity.json',rows)
    result=pd.DataFrame(rows)
    result.to_csv(out/'emg_signal_sensitivity.csv',index=False,encoding='utf-8-sig')
    return result


def source_quality(out):
    metrics=load(out/'trial_metrics.json')
    if not isinstance(metrics,list):return pd.DataFrame()
    cohorts=load(out/'cohorts.json')
    pairs=load(out/'pair_failures.json');raw=load(out/'score_cells.json');rows=[]
    linked=load(out/'pairs.json') if (out/'pairs.json').exists() else []
    for task in TASK_SECONDS:
        c=cohorts[task+'/Score'];subjects=set(c['included_subjects'])
        systems={r['subject']:r['system'] for r in metrics if r['task']==task}
        rejected=[r for r in pairs if r['score']['task']==task]
        rows.append(dict(task=task,n_subjects=len(subjects),
            Vicon=sum(systems[s]=='Vicon' for s in subjects),Cortex=sum(systems[s]=='Cortex' for s in subjects),
            label_conflict_rows=sum(r['reason']=='CAPTURE_STAGING_CONFLICT' for r in rejected),
            retained_capture_staging_differences=sum(
                p['motion']['task']==task and p['motion']['system']=='Cortex'
                and str(p['motion']['capture_trial'])!=str(p['motion']['staging_trial']) for p in linked),
            unmatched_rows=sum(r['reason']=='DUPLICATE_OR_UNMATCHED_KEY' for r in rejected),
            invalid_score_rows=sum(numeric_cell(r['cells'].get('Score')) is None
                for r in raw if {'SamllFlick':'SmallFlick'}.get(r['sheet'],r['sheet'])==task)))
    result=pd.DataFrame(rows);result.to_csv(out/'source_quality_summary.csv',index=False,encoding='utf-8-sig')
    return result


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--analysis',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args(argv);root=a.data_root.absolute()
    try:
        validate_destination(root,a.output)
        upstream=source(root,str(a.analysis.absolute().relative_to(root)));verify_archive(upstream)
        pin=sha(upstream/'FINAL_HASHES.json');out=new_archive(root,a.output)
    except Exception:print('REPORT_REJECTED_BEFORE_START');return 2
    try:
        checked=[]
        omitted={'REPORT.md','REPORT.html','FINAL_HASHES.json','run.json','SPEC.md','emg_heatmap.png','emg_heatmap.pdf'}
        for path in sorted(upstream.iterdir()):
            if not path.is_file() or path.name in omitted or path.suffix=='.py':continue
            target=out/path.name
            if path.suffix=='.json':
                old=load(path);new=correct_labels(old)
                if numbers(old)!=numbers(new):raise AssertionError('Numeric payload changed during relabeling')
                save(target,new);checked.append(dict(file=path.name,numeric_invariance=True))
            elif path.suffix=='.csv':
                target.write_text(correct_labels(path.read_text(encoding='utf-8-sig')),encoding='utf-8-sig')
            else:shutil.copyfile(path,target)
        # Flags are metadata, recomputed with slope signs treated correctly. Values/models are unchanged.
        (out/'legacy_emg_quality_flags.json').unlink()
        flags=quality_flags(load(out/'legacy_emg_trial_values.json'))
        save(out/'legacy_emg_quality_flags.json',flags)
        frame=pd.read_csv(out/'emg_summary.csv');emg_heatmap(out,frame)
        diagnostic_table,loso=diagnostics(out)
        sensitivity=signal_sensitivity(out)
        quality=source_quality(out)
        limited=quality[(quality.Cortex==0)&(quality.label_conflict_rows>0)].task.tolist() if not quality.empty else []
        coverage_note=('／'.join(limited)+'的完整集合目前僅含Vicon；Cortex錄製與分期標籤衝突未自行重標。') if limited else \
            '各任務納入來源依上表；Cortex依指定分期表的分頁對應受試者，錄製、分期與成績編號分欄保存，配對政策見run.json及pairs.json。'
        for name in ('REPORT.md','REPORT.html'):
            text=correct_labels((upstream/name).read_text(encoding='utf-8'))
            text=re.sub(r'舊EMG儲存品質flags共 \d+ 個',f'舊EMG儲存品質flags共 {len(flags)} 個',text)
            if name.endswith('.md'):
                text=text.replace('## 範圍與可解讀性','## EMG欄位來源覆核\n\n'+NOTE+'\n\n## 範圍與可解讀性',1)
                text+='\n\n## 模型診斷與逐人留一敏感度\n\n'+diagnostic_table.to_html(index=False)+\
                    '\n\n![模型診斷](model_diagnostics.png)\n\n產品調整模型逐人留一的斜率範圍如下；每次皆重擬合，不據此排除個人。\n\n'+loso.to_html(index=False)+'\n'
                text+='\n\n## 來源配對與儀器覆蓋\n\n'+quality.to_html(index=False)+\
                    '\n\n'+coverage_note+'\n\n## EMG線索的事後敏感度\n\n'+\
                    '此為看過結果後的逐人留一描述，不能作為獨立確認；標準化SD隨子樣本重新計算。\n\n'+sensitivity.to_html(index=False)+'\n'
            else:
                text=text.replace('<h2>範圍與可解讀性</h2>','<h2>EMG欄位來源覆核</h2><p>'+html.escape(NOTE)+'</p><h2>範圍與可解讀性</h2>',1)
                text=text.replace('</html>','<h2>模型診斷與逐人留一敏感度</h2>'+diagnostic_table.to_html(index=False)+
                    '<img src="model_diagnostics.png" alt="模型診斷"><p>產品調整模型逐人留一的斜率範圍；不據此排除個人。</p>'+loso.to_html(index=False)+'</html>')
                text=re.sub(r'\[([^\[\]]+)\]\(([^)]+)\)',r'<a href="\2">\1</a>',text)
                text=text.replace('</html>','<h2>來源配對與儀器覆蓋</h2>'+quality.to_html(index=False)+
                    '<p>'+html.escape(coverage_note)+'</p>'+
                    '<h2>EMG線索的事後敏感度</h2><p>此為看過結果後的逐人留一描述，不能作為獨立確認；標準化SD隨子樣本重新計算。</p>'+
                    sensitivity.to_html(index=False)+'</html>')
            (out/name).write_text(text,encoding='utf-8')
        shutil.copyfile(upstream/'SPEC.md' if (upstream/'SPEC.md').exists() else UNIT/'verification/asymmetry_exploration/SPEC.md',out/'SPEC.md')
        shutil.copyfile(UNIT/'verification/asymmetry_exploration/SEMANTICS.md',out/'SEMANTICS.md')
        staging=[]
        run=load(upstream/'run.json') if (upstream/'run.json').exists() else {}
        for ref in run.get('prior_archives',[]):
            if ref['path'].endswith('/finger_mr_score_preflight_20261202_01'):
                previous=source(root,ref['path']);verify_archive(previous,ref['seal_sha256'])
                for name,expected in load(previous/'run.json')['source_snapshots'].items():
                    if name.lower().endswith('.xlsx') and '1.motion' in name.lower():
                        current=snapshot(source(root,name))
                        if current!=expected:raise AssertionError('Archived staging source has changed')
                        staging.append(dict(path=name,before=expected,after=current,unchanged=True))
        already={r['path'] for r in staging}
        if (upstream/'inputs_before.json').exists():
            for name,expected in load(upstream/'inputs_before.json').items():
                if name not in already and name.lower().endswith('.xlsx') and '1.motion' in name.lower():
                    current=snapshot(source(root,name))
                    if current!=expected:raise AssertionError('Analysis staging source changed')
                    staging.append(dict(path=name,before=expected,after=current,unchanged=True))
        save(out/'staging_source_revalidation.json',staging)
        code=subprocess.check_output(['git','show','2ec841e:LabProject/non2run/non3run_LargeFlick.py'],cwd=REPO)
        excerpts=[]
        for i,line in enumerate(code.decode('utf-8-sig').splitlines(),1):
            if any(k in line for k in ('median_frquency','iMVC_plot','all_slope_data.to_excel','all_emg_slope_data.to_excel')):
                excerpts.append(dict(line=i,source=line))
        save(out/'legacy_semantics_source.json',dict(candidate='2ec841e',
            file='LabProject/non2run/non3run_LargeFlick.py',lines=excerpts,
            static_candidate_is_not_runtime_proof=True))
        for filename in ('performance_models.json','trial_metrics.json','emg_models.json'):
            if numbers(load(upstream/filename))!=numbers(load(out/filename)):
                raise AssertionError('Core model numbers changed')
        for filename in ('within_subject.png','paired_angles.png'):
            if sha(out/filename)!=sha(upstream/filename):raise AssertionError('Angle figure bytes changed')
        report=(out/'REPORT.md').read_text(encoding='utf-8')
        for name in re.findall(r'\]\(([^)]+)\)',report):
            if not (out/name).is_file():raise AssertionError('Missing report artifact')
        verify_archive(upstream,pin)
        save(out/'CHECKS.json',dict(all_passed=True,json_numeric_invariance=checked,
            angle_figures_unchanged=True,local_report_links_valid=True,upstream_seal_unchanged=True,
            slope_sign_flags_corrected=True))
        save(out/'run.json',dict(status='EXPLORATORY_REPORT_WITH_VERIFIED_LABEL_CORRECTION',
            upstream=dict(path=upstream.relative_to(root).as_posix(),seal_sha256=pin),
            primary_models_recomputed=False,all_upstream_model_numbers_unchanged=True,
            post_hoc_signal_leave_one_out_computed=True,
            legacy_emg_limitations='Unverified units, historical recipe, windows, electrode provenance and sync.',
            method_judge='PROVISIONAL',causal_claim='NOT_SUPPORTED',
            report_code_sha256=sha(Path(__file__)),semantics_code_sha256=sha(UNIT/'tools/asymmetry_emg_semantics.py')))
        seal(out);print('CORRECTED_EXPLORATORY_REPORT_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_CORRECTED_REPORT');return 1


if __name__=='__main__':raise SystemExit(main())
