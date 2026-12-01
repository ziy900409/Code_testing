"""Seal research evidence with independent rereads; no official conversion claimed."""
import argparse
from datetime import datetime, timezone
import difflib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

HERE=Path(__file__).resolve().parent; UNIT=HERE.parents[1]; REPO=UNIT.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from official_reexport import file_hash,check_manifest,launch_verdict
from prepare import write


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module); return module


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();root=a.data_root.resolve();report=a.report.resolve()
    if not report.is_relative_to(root/'6.Reproducibility') or report.is_relative_to(REPO): raise ValueError('Unsafe destination')
    if (report/'FINAL_HASHES.json').exists(): raise ValueError('Already sealed')
    load=lambda name:json.loads((report/name).read_text(encoding='utf-8-sig'))
    baseline=Path(load('baseline_verification.json')['old_report'])
    try:
        native=load_module('official_native_oracle',UNIT/'verification/native_origin/verify_report.py')
        document_differences=[]
        for row in load('documents_to_review.json')['documents']:
            path=root/row['path']; current=file_hash(path) if path.is_file() else None
            if current!=row['before_sha256']:
                document_differences.append(dict(path=row['path'],old_extraction_sha256=row['before_sha256'],
                    current_sha256=current,previous_status=row['status'],
                    stage_start_sha256=load('sources_before.json').get(row['path'],{}).get('sha256')))
        write(report/'baseline_source_differences.json',dict(documents=document_differences,
            previous_full_verifier='FAIL_DOCUMENT_HASH_ASSERTION_RETAINED' if (report/'finalize_failure.txt').exists() else 'NOT_RERUN_IF_KNOWN_DOCUMENT_DRIFT',
            note='Old artifact seal still passes. External document bytes differ from the old extraction; no replacement or source restoration.'))
        core_report=baseline
        if document_differences:
            core_report=report/'native_core_view';core_report.mkdir()
            original_manifest=json.loads((baseline/'output_hashes.json').read_text(encoding='utf-8'))
            assert check_manifest(baseline,original_manifest)['passed']
            for name in [*original_manifest,'output_hashes.json']:
                destination=core_report/name;destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(baseline/name,destination)
            assert check_manifest(core_report,original_manifest)['passed']
            write(core_report/'CORE_SCOPE.json',dict(source=str(baseline),copied_manifest_sha256=file_hash(baseline/'output_hashes.json'),
                excluded='Supplemental record_review document source guard; baseline_source_differences retains the full-verifier failure.',
                scientific_evidence='All original output_hashes entries copied byte-identically; no science tokens or indices changed.'))
        native_result=native.verify(root,core_report)
        native_result['scope']='Original core manifest only; supplemental document hash guard excluded explicitly' if document_differences else 'Original full verifier'
        native_result['legacy_document_source_verification']='FAILED_SOURCE_DRIFT' if document_differences else 'PASSED'
        native_result['baseline_source_difference_count']=len(document_differences)
        clock=load_module('official_clock_oracle',UNIT/'verification/clock_export/verify_report.py')
        clock.verify(root,root/'6.Reproducibility/export_clock_20261130_01')
        native_result['previous_full_scalar_signal_and_time_reread']=True
        write(report/'independent_verification.json',native_result)
        after={}
        for name,before in load('sources_before.json').items():
            path=root/name;stat=path.stat()
            after[name]=dict(sha256=file_hash(path),size=stat.st_size,mtime_ns=stat.st_mtime_ns,ctime_ns=stat.st_ctime_ns)
        write(report/'sources_after.json',after)
        assert after==load('sources_before.json')
        chain=load('acquisition_chain/evidence.json')
        for row in chain['chain']:
            assert row['sha256']==row['after_sha256']==file_hash(root/row['path'])==file_hash(report/'acquisition_chain'/row['copy'])
        for row in chain['candidates']+chain['documents']:
            assert row['sha256']==row['after_sha256']==file_hash(root/row['path'])
        backup_diffs=[]
        for row in chain['chain']:
            backup=next((c for c in chain['candidates'] if c['path']==row['path']+'.bak' and 'lines' in c),None)
            if backup:
                diff=list(difflib.unified_diff([l['text'] for l in backup['lines']],[l['text'] for l in row['lines']],fromfile=backup['path'],tofile=row['path'],lineterm=''))
                backup_diffs.append(dict(current=row['path'],backup=backup['path'],current_sha256=row['sha256'],backup_sha256=backup['sha256'],same_bytes=row['sha256']==backup['sha256'],diff=diff,
                    conclusion='Current/backup file comparison only; neither copy is proven trial-active or immutable.'))
        write(report/'acquisition_chain/backup_comparisons.json',backup_diffs)
        old_tools=json.loads((baseline/'installed_tools.json').read_text(encoding='utf-8-sig'))
        env=load('startup/environment.json');now={Path(r['path']).name:r for r in env['files']}
        integrity=[]
        for row in old_tools['files']:
            current=now.get(Path(row['path']).name)
            assert current is not None
            integrity.append(dict(path=row['path'],same_sha256=row['sha256']==current['sha256'],
                previous_sha256=row['sha256'],current_sha256=current['sha256'],
                previous_version=row['file_version'],current_version=current['file_version'],
                previous_signature=row['signature_status'],current_signature=current['signature_status']))
        assert all(r['same_sha256'] for r in integrity)
        write(report/'official_tool_integrity.json',integrity)
        launch=load('startup/launch.json');closed=load('ui_08_close_owned/owned_close.json')
        controls=load('ui_06_import_types/controls.json')
        types=[r['name'] for r in controls if r['control_type']=='ControlType.ListItem' and r['name'].startswith('Delsys files')]
        assert types and all('.hpf' not in t.lower() for t in types)
        hypotheses=[
            dict(rank=1,cause='Historical execution identity/session/desktop differed',prediction='Matched user Console WinSta0 Default can enter main UI; historical records needed to attribute change',evidence='Current main UI reached under saved environment; historical desktop not captured',verdict='plausible_historical_cause_unresolved'),
            dict(rank=2,cause='Transient initialization/dependency failure',prediction='Failure run has correlated loader/runtime/log evidence; successful run need not fail',evidence='Current runtime list/config and main UI; no spontaneous failure reproduced',verdict='unresolved_not_reproduced'),
            dict(rank=3,cause='Process/window observation missed a transition',prediction='Frequent same-PID controls show splash then main window; old PID absence alone insufficient',evidence='Current timestamped controls show transition; no proof about previous exit',verdict='current_transition_observed_historical_unresolved'),
            dict(rank=4,cause='Application-specific state/licensing error',prediction='Explicit app message or correlated diagnostic identifies state or licensing',evidence='No licensing error observed in current main/Review UI; no activation action',verdict='no_positive_licensing_evidence_not_excluded_for_history')]
        write(report/'startup/hypotheses.json',hypotheses)
        result=dict(status='NOT_EXPORTED',startup_observation=launch_verdict(launch),main_and_review_ui_observed=True,
            startup_failure_reproduced=False,diagnosis='Historical startup failure not reproduced; cause unresolved. No vendor software fix applied.',
            input=load('official_reexport/input_provenance.json'),import_filter=types,
            official_support='https://support.delsys.com/support/trigno-discover-database-management',
            blocker='Installed Discover Review Import File lists only DELSYS/SHPF. No supported legacy HPF input entry verified; separate documented EMGworks File Utility not found in inspected installed scope.',
            options={name:'UNKNOWN_NOT_REACHED' for name in ['time_column','precision','channels','full_range','segmentation','filtering','resampling','native_rate']},
            comparisons={name:'NOT_RUN_NO_OFFICIAL_EXPORT' for name in ['time_origin','written_precision_and_tokens','blank_nonfinite_positions','sample_count_and_identity','signal_values_and_hpf_bytes']},
            not_run=['HPF import','official CSV export','five per-channel new/old comparisons'],
            no_internal_api_conversion=True,no_rename_bypass=True,no_acquisition=True,owned_normal_close=closed,
            sources_unchanged=True,method_approval='NONE')
        assert file_hash(report/'official_reexport/input.hpf')==result['input']['sha256']
        write(report/'official_reexport/ATTEMPT_RESULT.json',result)
        write(report/'official_reexport/STATUS.json',dict(status='NOT_EXPORTED',reason=result['blocker'],input_sha256=result['input']['sha256']))
        write(report/'visual_review.json',dict(basis='Agent visual inspection of local Windows.Data.Pdf output, not OCR; only listed pages inspected.',
            reviewed=[dict(render='pdf_visual_review_04',pages=[5,6,7],contents='Printed slides 8/9/10: motion markers, EMG placement anatomy, analysis concepts; no visible trial-specific wiring/trigger/settings screenshot.'),
                      dict(render='pdf_visual_review_03',pages=[8,9],contents='Printed slides 11/12: MVC/fatigue illustration and task table; planned descriptions, not acquisition-state records.')],
            not_reviewed='Other saved PDF renders, pypdf image tiles/contact sheets, other document images and participant photos remain unreviewed. PDF page number differs from printed slide number.',
            failures=[dict(folder='pdf_visual_review',error='WinRT AsTask overload unresolved'),dict(folder='pdf_visual_review_02',error='COM-to-IAsyncAction cast failed'),dict(folder='ui_01_review',error='Path slash comparison guard rejected before UI action; normalized on retry')],
            screenshot_limitation='Early screen capture contained desktop context; later bounding-rectangle/DPI crops may be occluded. UI Automation records are authoritative for import filter; screenshots alone are not control-state proof.',
            pypdf_limitation='Mask-size warnings during image extraction; extracted tiles are not full-page evidence. Successful Windows.Data.Pdf render used for listed visual findings.',
            frozen_trial_settings='NOT_ESTABLISHED',wiring_polarity_threshold_duration_multievent_latency='UNRESOLVED'))
        # Repo content contains only general status; actual settings/diffs stay here.
        report_text=['# 官方入口診斷與採集設定來源鏈','',
            '## 四層判定','實作：見本階段 CHECKS／GUARDS；檔案：來源 hash、原文與 locator 已核對。',
            '因果：本次成功啟動，歷史失敗未重現；沒有歷史根因結論。方法：沒有新增研究者核可。','',
            '## 啟動與官方入口',
            f"啟動時間 {launch['start_utc']}；觀察至 {launch['observation_end_utc']}；{launch_verdict(launch)}。",
            f"帳戶 {env['identity']}；session {env['session_id']}；{env['process_window_station']} / {env['thread_desktop']}。",
            '先 splash、後 main 與 Review；startup/launch.json 保留每次採樣。stdout／stderr 已保存；Application 精確時間窗無匹配事件，查詢結果／錯誤原文保存。',
            '官方捷徑與本次 exe／cwd 相符；runtimeconfig 與 runtime 清單保存。先前工具 hashes 與本次相同，簽章／版本分列。',
            '本次正常 UI 關閉的退出碼另存 owned_close；它不是啟動自發退出碼，不能用來解釋歷史失敗。',
            result['blocker'],f"本機檔案類型清單：{types!r}。",
            '同一 HPF 工作副本前後 hash 相同；從未匯入。不使用內部 DLL、自製 CSV 或改副檔名繞過。','',
            '## 五項比較與未執行',*['- '+k+': '+v for k,v in result['comparisons'].items()],
            '匯出選項均 UNKNOWN_NOT_REACHED。沒有輸出檔、匯出執行時間或匯出退出碼可報。','',
            '## 採集來源鏈',
            'acquisition_chain/evidence.json 保存 CAP 引用行、CAL／marker 原文、writer、mtime/ctime 與 hash；source_* 為逐 bytes 副本。',
            'backup_comparisons.json 保存現存備份與對應檔案的完整文字差異；不同不證明哪份為錄製當時使用版。',
            '來源 mtime 是檔案系統 metadata，不是可認證的採集時鐘；ctime 為目前檔案建立／複製時間資訊，非實驗發生時間。',
            'visual_review.json 明列實際檢視頁、未讀圖片與失敗呈現輪次；提案圖支持研究計畫／貼點描述，沒有新增同試次凍結設定或接線證據。',
            '僅直接盤點選定 motion／EMG 及既有文件資料夾；設定候選原文保存但語意未驗證。未命中不作不存在證據。',
            '沒有取得經來源鏈認證的同試次採集狀態、封包／裝置計數器、不可變設定或接線紀錄。未解析的資料仍未決。','',
            '## 獨立核對與限制',json.dumps(native_result,ensure_ascii=False,indent=2),
            '既有 native 核心 byte/CSV token 與 clock_export scalar／float32 表示法重讀通過；舊報告產物逐 hash 不變。',
            '原完整 native verifier 在補充文件來源 hash assertion 失敗，原 traceback 留 finalize_failure.txt。baseline_source_differences.json 列舊擷取 hash、目前 hash 與本階段起始 hash。',
            '核心重驗使用 native_core_view：舊 output_hashes 列出的檔案逐 bytes 複製，明示排除補充 record_review 文件來源 assertion；這不授予舊文件來源通過。',
            '新階段文件 bytes 已重新擷取，與本階段 sources_before／sources_after 相同；無法由此解釋或回復上一階段至本階段的修改。舊擷取內容與新內容分開保存。',
            'zero／blank 不能區分採集佔位、真實零、exporter 規則與硬體問題；event/index/ANB 不解碼。',
            'start-1、analog 相對 index/fs、t_EMG=t_C3D-T 不變；未改正式窗／重取樣／目標頻率，沒有完整 12 人分析或統計。','',
            '## 下一步必要證據',
            '在已授權、已有可用 EMGworks File Utility 的機器操作同一 HPF，或取得同一 HPF 的既存官方重新匯出；附工具 hash／版本、全選項與來源／輸出 hash。',
            '若需要新增軟體，須另行取得安裝授權；本次沒有安裝。取得原採集 log／裝置計數器、同試次凍結設定及接線紀錄，不能要求研究者猜測。',
            '一般官方格式來源： https://support.delsys.com/support/trigno-discover-database-management ； https://delsys.com/downloads/USERSGUIDE/emgworks/HTMLDocuments/delsysfileutility.htm','']
        with (report/'REPORT.md').open('x',encoding='utf-8') as stream:stream.write('\n'.join(report_text))
        assert check_manifest(baseline,load('previous_evidence_manifest.json'))['passed']
        checks=json.loads((HERE/'CHECKS.json').read_text(encoding='utf-8'))
        assert checks['all_discriminated'] and check_manifest(UNIT,checks['sources'])['passed']
        paths=[p for folder in ['tools','tests','verification/official_reexport'] for p in (UNIT/folder).rglob('*') if p.is_file() and p.suffix in {'.py','.ps1','.md','.cs','.json'}]
        paths += [UNIT/n for n in ['PROGRESS.md','ANALYSIS_ENVIRONMENT.md','CORTEX_TIMING_DECISIONS.md']]
        write(report/'run.json',dict(utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
            source_hashes={str(p.relative_to(UNIT)):file_hash(p) for p in paths},sources_stable=True,
            old_evidence_unchanged=True,official_export_executed=False))
        (report/'INCOMPLETE').unlink()
        write(report/'FINAL_HASHES.json',{str(p.relative_to(report)):file_hash(p) for p in sorted(report.rglob('*')) if p.is_file()})
        print('PASS real source rereads, tool identity, unchanged originals, explicit NOT_RUN and final research seal.')
    except Exception:
        with (report/'finalize_failure.txt').open('a',encoding='utf-8') as stream:stream.write(traceback.format_exc())
        print('FAIL finalization; private error retained in research stage.');return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
