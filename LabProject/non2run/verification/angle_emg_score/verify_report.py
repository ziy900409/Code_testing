"""Independent source-cell/array/FE replay in a NEW research validation archive."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import html
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
import openpyxl
import pandas as pd
import statsmodels.api as sm
from scipy import stats

UNIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import new_archive,seal,verify_archive,source,sha,load,provenance
from angle_emg_score_report import Links


def save(path,value):
    def scalar(v):
        if isinstance(v,np.generic):return v.item()
        raise TypeError('UNSUPPORTED_AUDIT_VALUE')
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=scalar),encoding='utf-8')


def run(a):
    root=a.data_root.absolute();report=source(root,a.report)
    verify_archive(report);report_sha=sha(report/'FINAL_HASHES.json')
    out=new_archive(root,a.output)
    try:
        checks=[]
        def check(name,passed,**details):checks.append(dict(check=name,passed=bool(passed),**details))
        base=load(report/'integrated_recordings.json');channels=load(report/'integrated_trial_channels.json')
        refs={r['role']:r for r in load(report/'input_archives.json')}
        if a.prior_attempt:
            prior=source(root,a.prior_attempt)
            if not (prior/'INCOMPLETE').exists():raise ValueError('PRIOR_VALIDATION_NOT_INCOMPLETE')
            save(out/'prior_validation_attempt.json',dict(path=a.prior_attempt,
                files={p.relative_to(prior).as_posix():sha(p) for p in prior.rglob('*') if p.is_file()},
                resolution='Convert numpy scalars to JSON scalars when recording independent check results; no calculation change'))
        angle_stage=source(root,refs['angles']['path']);raw_stage=source(root,refs['raw']['path'])
        check('current_score_workbook_hash_matches_analysis_input',sha(root/'All_Score.xlsx')==load(report/'inputs_after.json')['All_Score.xlsx']['sha256'])
        # Source worksheet read with a different library path than the integration reader.
        wb=openpyxl.load_workbook(root/'All_Score.xlsx',read_only=True,data_only=False)
        cell_errors=[]
        for r in base:
            s=r['score_source']
            if s is None:continue
            ws=wb[s['sheet']]
            cell=s['cells']['Score']['cell'];value=ws[cell].value
            if value is None:passed=r['Score'] is None
            elif isinstance(value,(int,float)) and not isinstance(value,bool):passed=r['Score']==value
            else:passed=r['Score'] is None
            if not passed:cell_errors.append(dict(trial=r['trial'],cell=cell))
        wb.close()
        check('independent_original_score_cell_values',not cell_errors,errors=cell_errors,recordings=len(base))
        # Independently recompute angle mean from sealed arrays; do not call production angle code.
        reuse={r['trial']:r for r in load(angle_stage/'reuse_checks.json')}
        array_errors=[];checked=0
        for r in base:
            if r['angle'] is None:continue
            if r['trial'] in reuse:
                pin=reuse[r['trial']]['prior_archive'];folder=source(root,pin['path'])/'signals'
            else:folder=angle_stage/'new_angles/signals'
            with np.load(folder/(r['trial']+'.npz')) as z:
                values=z['angles'];mean=math.fsum(float(v) for v in values)/len(values)
                err=abs(mean-r['angle']);array_errors.append(err);checked+=1
        check('independent_sealed_angle_array_mean',max(array_errors,default=0)<1e-8,
              checked=checked,max_absolute_error=max(array_errors,default=0))
        raw=load(raw_stage/'trial_channel_results.json')
        raw_by={(r['subject'],r['task'],r['condition'],str(r['capture_trial']),r['muscle']):r for r in raw}
        raw_errors=0
        for r in channels:
            k=(r['subject'],r['task'],r['condition'],str(r['capture_trial']),r['muscle']);old=raw_by[k]
            raw_errors+=old['source_path']!=r['emg_source_path'] or old['source_sha256']!=r['emg_source_sha256']
            if r['rms'] is not None:raw_errors+=r['rms']!=old['rms'] or old['status']!='VALID_RAW_AMPLITUDE'
        check('independent_raw_EMG_values_and_exact_source_key',raw_errors==0,errors=raw_errors)
        key=lambda r:(r['subject'],r['task'],r['condition'],str(r['capture_trial']))
        counts=Counter(map(key,base));cc=Counter((*key(r),r['muscle']) for r in channels)
        check('independent_unique_keys_no_expansion',all(v==1 for v in counts.values()) and all(v==1 for v in cc.values())
              and len(channels)==3*len(base),master=len(base),channels=len(channels))
        # Model replay uses raw, NOT centered columns; dummy reference independently constructed.
        d=pd.read_csv(report/'model_diagnostics.csv');models=load(report/'models.json')
        replay=[];max_error=0.
        for name,m in models.items():
            if m['status']!='EXPLORATORY_CR1_T' or name.endswith('/same_sample_without_EMG'):continue
            f=d[d.model_key==name].reset_index(drop=True)
            people=sorted(f.subject.unique())
            columns=[np.ones(len(f))]
            columns += [(f.subject==p).to_numpy(float) for p in people[1:]]
            columns += [(f.condition==c).to_numpy(float) for c in ('I','DA','HS') if c in set(f.condition)]
            for c in m['predictors']:
                averages={p:math.fsum(f[f.subject==p][c])/sum(f.subject==p) for p in people}
                columns.append(np.array([v-averages[p] for p,v in zip(f.subject,f[c])]))
            X=np.column_stack(columns)
            fitted=sm.OLS(f[m['outcome']].to_numpy(),X).fit(cov_type='cluster',
                cov_kwds={'groups':f.subject.to_numpy(),'use_correction':True},use_t=True)
            for i,c in enumerate(m['predictors']):
                idx=len(columns)-len(m['predictors'])+i;expected=m['coefficients'][c+'_W']
                errors=[abs(fitted.params[idx]-expected['estimate']),abs(fitted.bse[idx]-expected['se']),
                    abs(fitted.params[idx]-stats.t.ppf(.975,len(people)-1)*fitted.bse[idx]-expected['ci_low'])]
                max_error=max(max_error,*errors)
                replay.append(dict(model=name,predictor=c,max_error=max(errors),passed=max(errors)<1e-6))
        check('independent_main_model_coefficients_SE_and_t_intervals',all(r['passed'] for r in replay),
              checked=len(replay),max_absolute_error=max_error)
        save(out/'model_replay.json',replay)
        # Independently enumerate subset membership without using production subset selectors.
        membership=[]
        for task in ('GridShot','LargeFlick','SmallFlick','SmallTrack'):
            expected={r['trial'] for r in base if r['task']==task and r['angle'] is not None and r['Score'] is not None}
            actual=pd.read_csv(report/'subsets'/(task+'_A_angle_score.csv'))
            membership.append(dict(task=task,analysis='A',passed=expected==set(actual.trial),observations=len(expected)))
            selected=load(report/'source_selection.json')['selected_muscles']
            for n,muscle in enumerate(selected,1):
                rows=[r for r in channels if r['task']==task and r['muscle']==muscle]
                for label in ('B','C'):
                    expected={r['trial'] for r in rows if r['angle'] is not None and r['emg'] is not None and (label=='B' or r['Score'] is not None)}
                    file=task+('_B_angle_emg_' if label=='B' else '_C_complete_')+str(n)+'.csv'
                    actual=pd.read_csv(report/'subsets'/file)
                    membership.append(dict(task=task,analysis=label,muscle=muscle,passed=expected==set(actual.trial),observations=len(expected)))
        save(out/'subset_membership.json',membership)
        check('independent_A_B_C_membership_no_cross_endpoint_filtering',all(r['passed'] for r in membership),sets=len(membership))
        # Trace only synthetic inputs. Data-bearing traces never enter the code repository.
        trace_tool=Path(a.trace_tool)
        commands=[
            [sys.executable,'-B',str(trace_tool),'run','--target','angle_emg_score:center','--target','angle_emg_score:unit_ratio',
             '--inputs',str(Path(__file__).with_name('inputs.py')),'--out',str(out/'trace_synthetic.json'),'--path',str(UNIT/'tools')],
            [sys.executable,'-B',str(trace_tool),'render',str(out/'trace_synthetic.json'),'--vars','columns,c,a,baseline,f',
             '--predict','f,a','--doc-dir',str(out)]]
        for n,command in enumerate(commands):
            p=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',timeout=180,
                env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUTF8='1'))
            (out/f'trace_command_{n}.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
            check('synthetic_trace_'+str(n),p.returncode==0,exit_code=p.returncode)
        parser=Links();parser.feed((report/'REPORT.html').read_text(encoding='utf-8'))
        missing=[s for s in parser.links if not (report/s).is_file()]
        check('all_final_HTML_local_links_exist',not missing,missing=missing)
        verify_archive(report,report_sha)
        check('integration_archive_unchanged',sha(report/'FINAL_HASHES.json')==report_sha)
        save(out/'checks.json',checks);save(out/'code_version.json',provenance())
        shutil.copyfile(__file__,out/'verify_report.py');shutil.copyfile(Path(__file__).with_name('inputs.py'),out/'inputs.py')
        save(out/'run.json',dict(status='PASS' if all(c['passed'] for c in checks) else 'FAIL',
            report=a.report,report_seal_sha256=report_sha,checked=len(checks),passed=sum(c['passed'] for c in checks),
            completed_at=datetime.now().astimezone().isoformat(),method_judge='NOT_GRANTED_BY_IMPLEMENTATION_CHECKS'))
        rows=''.join('<tr><td>'+html.escape(c['check'])+'</td><td>'+('PASS' if c['passed'] else 'FAIL')+'</td></tr>' for c in checks)
        (out/'VERIFY.md').write_text('# 夾角、EMG與成績 · 獨立實作驗收\n\n'
            '> 以本目錄run.json記載的報告seal與code_version.json為準。只驗實作，方法judge未授予。\n\n'
            '| 執行檢查 | 結果 |\n|---|---|\n'+
            '\n'.join('| '+c['check']+' | '+('PASS' if c['passed'] else 'FAIL')+' |' for c in checks)+
            '\n\n完整量測值逐項見checks.json、model_replay.json、subset_membership.json；不手抄科學數值。\n'
            '\n合成trace與逐行render在trace_synthetic.json、trace_command_1.txt；正式M0／突變見來源報告的synthetic_checks_and_mutations.json。\n'
            '\n| 方法項 | 判定 |\n|---|---|\n| 小群組CR1/t區間 | provisional，實作oracle不能取代小樣本適切性判定 |\n'
            '| 條件調整後的關聯估計對象 | 依研究問題執行；不作因果解讀 |\n| 指標同批資料選擇 | 探索性，非獨立確認 |\n'
            '| MVC與Cortex同步 | 正式分母未建立、延遲漂移無紀錄 |\n| Score方向 | 研究者確認越高越好；時長／演算法仍未確認 |\n'
            '\n研究者判定欄保持空白；實作通過不替研究者簽核。\n',encoding='utf-8')
        (out/'REPORT.html').write_text('<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>整合獨立驗證</title>'
            '<body style="font-family:Microsoft JhengHei,sans-serif;max-width:1000px;margin:40px auto"><h1>夾角、EMG與成績：獨立驗證</h1>'
            '<p>來源儲存格、封存角度陣列、原始EMG來源鍵、分析集合、模型與區間獨立重算。實作通過不替代方法核可。</p><table>'+rows+
            '</table><p><a href="checks.json">完整驗證數據</a> · <a href="model_replay.json">模型重播</a> · <a href="trace_synthetic.json">合成trace</a></p></body></html>',encoding='utf-8')
        if not all(c['passed'] for c in checks):raise ValueError('INDEPENDENT_VALIDATION_FAILED')
        seal(out);print('SEALED_INDEPENDENT_INTEGRATION_VALIDATION_PASS',flush=True);return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_INDEPENDENT_VALIDATION',flush=True);return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--report',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trace-tool',required=True);p.add_argument('--prior-attempt');a=p.parse_args()
    return run(a)


if __name__=='__main__':raise SystemExit(main())
