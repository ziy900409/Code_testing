"""Independent downstream audit of sealed endpoint delivery, without changing analysis."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

UNIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import new_archive,seal,verify_archive,source,sha,load,provenance
from angle_emg_score_run import save


def run(a):
    root=a.data_root.absolute();report=source(root,a.report);verify_archive(report)
    report_sha=sha(report/'FINAL_HASHES.json');out=new_archive(root,a.output)
    try:
        checks=[]
        def check(name,passed,**details):checks.append(dict(check=name,passed=bool(passed),**details))
        state=load(report/'run.json')
        check('sealed_report_pass_status',state['status'] in ('PASS_SECONDARY_EXPLORATORY_ACCURACY_HITTCOUNT','PASS_SECONDARY_EXPLORATORY_REPORT'))
        refs=load(report/'source_chain.json');roles={r['role']:r for r in refs}
        for r in refs:verify_archive(source(root,r['path']),r['seal_sha256'])
        condition=source(root,roles['upstream_condition']['path']);raw_stage=source(root,roles['upstream_raw']['path'])
        ranking=pd.read_csv(condition/'candidate_ranking.csv').sort_values('rank')
        selected=ranking[ranking.candidate].head(3).muscle.tolist()
        check('actual_candidate_ranking_and_source_match',selected==load(report/'source_selection.json')['selected_muscles'],
              condition_seal=roles['upstream_condition']['seal_sha256'])
        base=load(report/'integrated_recordings.json');channels=load(report/'integrated_trial_channels.json')
        original=source(root,roles['analysis']['path']);old_base={r['trial']:r for r in load(original/'integrated_recordings.json')}
        old_channels={(r['trial'],r['muscle']):r for r in load(original/'integrated_trial_channels.json')}
        invariant_base=all(all(r[k]==old_base[r['trial']][k] for k in ('subject','task','condition','capture_trial','staging_trial','score_trial','angle','motion_path','motion_sha256','analysis_seconds')) for r in base)
        invariant_channels=all(all(r[k]==old_channels[(r['trial'],r['muscle'])][k] for k in ('rms','emg','B_reference_rms','unit','emg_source_path','emg_source_sha256','emg_raw_start','emg_raw_stop')) for r in channels)
        check('exact_reuse_original_angles_recording_sets_and_EMG',invariant_base and invariant_channels and len(base)==len(old_base) and len(channels)==len(old_channels))
        # Independently map raw EMG keys; no production join helper.
        raw=load(raw_stage/'trial_channel_results.json')
        def key(r):return (r['subject'],r['task'],r['condition'],int(r['capture_trial']))
        raw_by={(*key(r),r['muscle']):r for r in raw}
        errors=[]
        for r in channels:
            old=raw_by[(*key(r),r['muscle'])]
            if old['source_path']!=r['emg_source_path'] or old['source_sha256']!=r['emg_source_sha256']:
                errors.append((r['trial'],r['muscle'],'SOURCE'))
            if r['rms'] is not None and r['rms']!=old['rms']:errors.append((r['trial'],r['muscle'],'RMS'))
        check('independent_full_EMG_key_and_amplitude',not errors,errors=errors)
        check('independent_no_duplicate_or_expanded_keys',max(Counter(map(key,base)).values())==1 and
            max(Counter((*key(r),r['muscle']) for r in channels).values())==1 and len(channels)==3*len(base))
        ratio_errors=[]
        for _,g in pd.DataFrame(channels).groupby(['subject','task','muscle']):
            b=[r.rms for r in g.itertuples() if r.condition=='B' and pd.notna(r.rms) and r.rms>0]
            if not b:continue
            baseline=math.fsum(b)/len(b)
            for r in g.itertuples():
                if pd.notna(r.emg):ratio_errors.append(abs(r.emg-math.log(r.rms/baseline,2)))
        check('independent_B_reference_log_ratio',max(ratio_errors,default=0)<1e-10,max_error=max(ratio_errors,default=0))
        # Direct XML-independent workbook API replay of values, labels and locations.
        import openpyxl
        wb=openpyxl.load_workbook(root/'All_Score.xlsx',read_only=True,data_only=False)
        errors=[]
        for r in base:
            evidence=r['score_source']
            if evidence is None:continue
            ws=wb[evidence['sheet']]
            for endpoint in ('accuracy','hittcount'):
                cell=evidence['cells'].get(endpoint)
                value=ws[cell['cell']].value if cell else None
                expected=float(value) if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) else None
                if expected!=r[endpoint]:errors.append(dict(trial=r['trial'],endpoint=endpoint))
            for field in ('subject','task','mouse','trial'):
                c=evidence['cells'][field]
                if ws[c['cell']].value!=c['value']:errors.append(dict(trial=r['trial'],field=field))
        wb.close();check('independent_raw_workbook_endpoint_and_identity_cells',not errors,errors=errors)
        summary=pd.read_csv(report/'model_summary.csv');diagnostic=pd.read_csv(report/'model_diagnostics.csv',float_precision='round_trip')
        models=load(report/'models.json');replay=[]
        for r in summary.itertuples():
            subset=pd.read_csv(report/'subsets'/(r.model_key+'.csv'),float_precision='round_trip')
            universe=base if r.analysis=='A' else [v for v in channels if v['muscle']==r.muscle]
            needed=['angle',r.endpoint]+(['emg'] if r.analysis=='C' else [])
            valid=[v for v in universe if v['task']==r.task and all(v[c] is not None for c in needed)]
            count=Counter(v['subject'] for v in valid);expected={v['trial'] for v in valid if count[v['subject']]>=2}
            check('independent_subset_'+r.model_key,expected==set(subset.trial),people=subset.subject.nunique(),observations=len(subset))
            m=models[r.model_key]
            if m['status']!='EXPLORATORY_CR1_T':continue
            f=subset;people=sorted(f.subject.unique())
            columns=[np.ones(len(f)),*[(f.subject==p).to_numpy(float) for p in people[1:]],
                     *[(f.condition==c).to_numpy(float) for c in ('I','DA','HS') if c in set(f.condition)]]
            for p in m['predictors']:
                means={s:math.fsum(f[f.subject==s][p])/sum(f.subject==s) for s in people}
                columns.append(np.array([v-means[s] for s,v in zip(f.subject,f[p])]))
            X=np.column_stack(columns)
            fit=sm.OLS(f[r.endpoint].to_numpy(),X).fit(cov_type='cluster',cov_kwds={'groups':f.subject.to_numpy(),'use_correction':True},use_t=True)
            diffs=[]
            for p in m['predictors']:
                idx=m['design_columns'].index(p+'_W');c=m['coefficients'][p+'_W']
                diffs.extend([abs(fit.params[idx]-c['estimate']),abs(fit.bse[idx]-c['se']),abs(fit.conf_int()[idx,0]-c['ci_low']),
                    abs(min(1,fit.pvalues[idx]*m['family'])-c['p_bonferroni'])])
            replay.append(dict(model=r.model_key,max_error=max(diffs),passed=max(diffs)<1e-6))
        save(out/'model_replay.json',replay)
        check('independent_all_main_model_replay',all(r['passed'] for r in replay),models=len(replay),max_error=max(r['max_error'] for r in replay))
        check('all_original_output_acceptance_pass',all(c['passed'] for c in load(report/'output_acceptance.json')))
        check('source_snapshots_before_after_identical',load(report/'inputs_before.json')==load(report/'inputs_after.json'))
        check('current_score_bytes_equal_report_source',sha(root/'All_Score.xlsx')==load(report/'inputs_after.json')['All_Score.xlsx']['sha256'])
        from angle_emg_score_report import Links
        parser=Links();parser.feed((report/'REPORT.html').read_text(encoding='utf-8'))
        missing=[s for s in parser.links if not (report/s).is_file()]
        check('all_final_HTML_local_links_resolve',not missing,missing=missing)
        if a.visual_reviewed:
            reviewed=[]
            for name in a.visual_reviewed:
                path=source(report,'figures/'+name)
                reviewed.append(dict(file='figures/'+name,sha256=sha(path),
                    assessment='Assistant visually inspected the identical PNG: readable Traditional Chinese, minus/subscript, units, n, condition and separated raw/adjusted presentation'))
            save(out/'visual_review.json',reviewed)
        trace_tool=Path(a.trace_tool)
        commands=[
            [sys.executable,'-B',str(trace_tool),'run','--target','accuracy_hittcount:endpoint_subset','--target','accuracy_hittcount:scale_effect',
             '--inputs',str(Path(__file__).with_name('inputs.py')),'--out',str(out/'trace_synthetic.json'),'--path',str(UNIT/'tools')],
            [sys.executable,'-B',str(trace_tool),'render',str(out/'trace_synthetic.json'),'--vars','required,valid,enough,factor,converted',
             '--predict','factor,converted','--doc-dir',str(out)]]
        for i,command in enumerate(commands):
            result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',timeout=120,
                env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUTF8='1'))
            (out/f'trace_command_{i}.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
            check('synthetic_line_trace_'+str(i),result.returncode==0,exit_code=result.returncode)
        verify_archive(report,report_sha)
        save(out/'checks.json',checks);save(out/'code_version.json',provenance())
        for p in (__file__,Path(__file__).with_name('inputs.py')):shutil.copyfile(p,out/Path(p).name)
        save(out/'run.json',dict(status='PASS' if all(c['passed'] for c in checks) else 'FAIL',report=a.report,report_seal_sha256=report_sha,
            checked=len(checks),passed=sum(c['passed'] for c in checks),completed_at=datetime.now().astimezone().isoformat(),method_judge='PROVISIONAL_NOT_GRANTED'))
        lines='\n'.join('| '+c['check']+' | '+('PASS' if c['passed'] else 'FAIL')+' |' for c in checks)
        (out/'VERIFY.md').write_text('# 次要端點獨立實作驗收\n\n| 執行檢查 | 結果 |\n|---|---|\n'+lines+
            '\n\n數值由checks.json與model_replay.json產生；合成trace及逐行render另檔。實作PASS不授予方法judge。\n\n'
            '| 方法項 | 判定 |\n|---|---|\n| 小群組CR1/t與界限端點線性投影 | provisional |\n'
            '| 計數均值log模型 | 固定敏感度；非單位時間率 |\n| 計分時長、MVC、Cortex延遲／漂移 | 未建立／未確認，限制保留 |\n'
            '| 研究者方法判定 | 留白，不代簽核 |\n',encoding='utf-8')
        (out/'REPORT.html').write_text('<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>次要端點獨立驗證</title>'
            '<body style="font-family:Microsoft JhengHei,sans-serif;max-width:1100px;margin:40px auto"><h1>accuracy／hittcount：獨立驗證</h1>'
            '<p>候選排序、原角度與EMG、逐筆原cell、集合、模型與群聚區間獨立查核；只驗實作，方法仍provisional。</p>'+
            '<table>'+''.join('<tr><td>'+c['check']+'</td><td>'+('PASS' if c['passed'] else 'FAIL')+'</td></tr>' for c in checks)+
            '</table><p><a href="checks.json">完整檢查</a> · <a href="model_replay.json">模型重播</a> · <a href="trace_synthetic.json">合成trace</a></p></body></html>',encoding='utf-8')
        if not all(c['passed'] for c in checks):raise ValueError('INDEPENDENT_ENDPOINT_VALIDATION_FAILURE')
        seal(out);print('SEALED_INDEPENDENT_ENDPOINT_VALIDATION_PASS',flush=True);return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_INDEPENDENT_ENDPOINT_VALIDATION',flush=True);return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--report',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--trace-tool',required=True)
    p.add_argument('--visual-reviewed',nargs='*')
    return run(p.parse_args())


if __name__=='__main__':raise SystemExit(main())
