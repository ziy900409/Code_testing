"""Append supplementary evidence and a final seal without replacing prior artifacts."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from clock_export_probe import dump
from repro_audit import sha256, validate_destination


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True); p.add_argument('--report',type=Path,required=True)
    p.add_argument('--api-executable',type=Path)
    args = p.parse_args(); root,report = args.data_root.resolve(),args.report.resolve()
    validate_destination(root,report)
    marker = report/'SUPPLEMENT_INCOMPLETE'
    if marker.exists() or (report/'FINAL_HASHES.json').exists(): return 2
    marker.write_text('Supplement pending.\n',encoding='utf-8')
    load = lambda name: json.loads((report/name).read_text(encoding='utf-8'))
    source_paths = [p for folder in [ROOT/'tools',HERE] for p in folder.iterdir() if p.suffix in {'.py','.ps1','.cs','.md'}]
    before = {str(p.relative_to(ROOT)):sha256(p) for p in source_paths}
    independent = load_module(HERE/'verify_report.py','native_independent').verify(root,report)
    previous = load_module(ROOT/'verification/clock_export/verify_report.py','previous_independent')
    baseline = root/load('run.json')['baseline_relative']
    previous.verify(root,baseline)
    independent['previous_full_scalar_signal_and_time_reread'] = True
    dump(report/'independent_verification.json',independent)
    records = load('record_review/extracted.json'); settings = []
    for document in records['documents']:
        if not document['path'].lower().endswith('.cal'): continue
        for part in document['parts']:
            section = ''
            fields, evidence = {}, []
            analog_schema = None
            for number,line in enumerate(part['text'].splitlines(),1):
                if line.startswith('['): section = line
                if section in {'[General Information]','[Analog System]','[TrialDataCollectionParameters]'}:
                    evidence.append(dict(line=number,section=section,text=line))
                    if '=' in line:
                        key,value = line.split('=',1); fields[section+'/'+key] = value
                        if section == '[Analog System]' and key == 'Comment': analog_schema = [v.strip() for v in value.split(',')]
                    elif section == '[Analog System]' and ',' in line and analog_schema:
                        tokens = [v.strip() for v in line.split(',')]
                        fields[section+'/declared_channel_fields'] = dict(zip(analog_schema,tokens))
            settings.append(dict(path=document['path'],sha256=document['before_sha256'],evidence=evidence,fields=fields,
                scope='CAP-referenced current file bytes. Writer string and saved configuration only; no proof of immutable trial-active settings or wiring.'))
    trigger = json.loads((baseline/'trigger_evidence.json').read_text(encoding='utf-8'))
    dump(report/'cortex_settings_evidence.json',dict(cap_references=records['cap_references'],settings=settings,
        c3d_analog_reference=trigger['c3d_analog'],
        caution='Version in General Information is a file-format field. Writer version text is separate. Calibration/marker writer is not the HPF/CSV exporter. TriggerOn does not define analog onset threshold/polarity/duration.'))
    archives = []
    for archive in root.rglob('*.zip'):
        if archive.is_relative_to(root/'6.Reproducibility'): continue
        item = dict(path=str(archive.relative_to(root)),sha256_before=sha256(archive))
        try:
            with zipfile.ZipFile(archive) as z:
                names = z.namelist(); item['entry_count'] = len(names)
                item['configuration_name_candidates'] = [n for n in names if n.lower().endswith(('.cfg','.ini','.ewp','.emtx','.log','.delsys','.config')) or any(t in n.lower() for t in ['trigger','export','setting'])]
            item['scope'] = 'Central directory names only; no payload decompression or semantic validation.'
        except Exception as e: item['error'] = str(e)
        item['sha256_after'] = sha256(archive)
        if item['sha256_before'] != item['sha256_after']: raise ValueError('Archive changed.')
        archives.append(item)
    dump(report/'archive_search.json',archives)
    installed = load('installed_tools.json')
    assert all(sha256(Path(f['path'])) == f['sha256'] for f in installed['files'])
    api = dict(status='not_run')
    if args.api_executable:
        command = ['dotnet',str(args.api_executable),'C:/Program Files (x86)/Delsys, Inc/Trigno Discover']
        result = subprocess.run(command,capture_output=True,timeout=30)
        (report/'official_reexport/public_api_stdout.txt').write_bytes(result.stdout)
        (report/'official_reexport/public_api_stderr.txt').write_bytes(result.stderr)
        api = dict(command=command,exit_code=result.returncode,executable_sha256=sha256(args.api_executable),
                   source_sha256=sha256(ROOT/'tools/vendor_api_inspect.cs'),
                   scope='Public metadata only; no vendor instance construction or conversion. Not a supported conversion command.')
    dump(report/'official_reexport/public_api_inspection.json',api)
    launch,followup = load('official_reexport/gui_launch.json'),load('official_reexport/gui_followup.json')
    events = load('official_reexport/application_events.json')
    status = dict(status='not_executed',input_sha256=sha256(report/'official_reexport/input.hpf'),
        current_tool_versions=installed['registry'],gui_initial_controls=launch['controls'],
        gui_followup_process_exists=followup['process_exists'],gui_followup_controls=followup['controls'],
        application_events=events,
        reason='Startup pane observed, then launched process absent. No usable compatible HPF import/export UI obtained; cause unknown. No installation, activation, hardware connection or conversion attempted.',
        comparisons={k:'NOT_RUN_NO_OFFICIAL_EXPORT' for k in ['time_origin','written_precision','blank_positions','sample_counts','signal_values']},
        required_evidence='A working official HPF-to-CSV interface on an authorized machine, with executable/version/options and original-source hash; or an already retained same-HPF official reexport plus those provenance records.',
        historical_exporter_version='unresolved',historical_acquisition_emg_version='unresolved')
    dump(report/'official_reexport/ATTEMPT_RESULT.json',status)
    audit = load('storage_audit.json')
    lines = ['# 本階段補充結論與限制', '',
        '原 REPORT.md 與 output_hashes.json 保留為儲存稽核完成時的封存。本文件涵蓋後續設定查閱、官方工具啟動嘗試與獨立核對。', '',
        '## 原始 bytes 與 CSV 表示',
        '| 通道 | blank/儲存正零 | 有效時間/儲存正零 | 內部段 | 內部段邊界均非 data block 邊界 |',
        '|---|---:|---:|---:|---|']
    for r in audit['channels']:
        internal = [q for q in r['missing_runs'] if q['position']=='internal']
        lines.append(f"| {r['channel']} | {r['zero_time_cross_table'].get('blank/positive_zero',0)} | {r['zero_time_cross_table'].get('finite/positive_zero',0)} | {len(internal)} | {all(not q['begins_at_block_start'] and not q['ends_at_block_stop'] for q in internal)} |")
    lines += ['', '完整 payload 與 reader 位元一致、原 index 連續；可排除本次 reader 補零、壓縮 sample index 或將 block 連接錯位造成這些已定位零值。',
        '有效時間下也有正零，故 zero 不能作為 missing/ending classifier。所有 missing run 的 block 交集、原 CSV bytes 與前後支撐列均可重讀。',
        '這些事實不區分採集軟體佔位、真實零值、匯出缺失規則或硬體／時鐘問題。尾端仍在 descriptor 儲存範圍內，不裁短或補回時間。', '',
        '## 採集設定檔來源鏈',
        'cortex_settings_evidence.json 保存 CAP 引用的 CAL、原 section/line、writer 字串、analog 原字段與既有 C3D ANALOG 字段。']
    for s in settings:
        lines += [f"來源 `{s['path']}`；SHA-256 `{s['sha256']}`。",'```json',json.dumps(s['fields'],ensure_ascii=False,indent=2),'```']
    lines += ['CAL 格式 Version、CAL writer 字串、目前安裝的 Discover 版本、當年 HPF/CSV exporter 版本是不同證據。',
        'CAP 引用只證明來源鏈；此 CAL 未有當年凍結設定快照證明。TerminalConfig／TriggerOn 等原字段不授予實際接線、電位、極性、門檻、持續時間、多事件規則或延遲的確認。',
        'record_review/extracted.json 保存文件／簡報文字與 locator。部分 PDF 頁沒有可擷取文字；未作 OCR，不能宣稱已排除圖片中的設定證據。',
        'Office 鎖定檔的解析失敗有保留；它們不當作採集／匯出紀錄。archive_search.json 僅盤點 ZIP 名稱。', '',
        '## 官方重新匯出',
        '目前安裝版本與檔案簽章在 installed_tools.json。原 HPF 已複製為 official_reexport/input.hpf，hash 核對相同。',
        '僅觀察到啟動畫面，後續該 process 不存在；Application log 指定查詢範圍無相關事件。原因未知，不能推定為授權問題。',
        'public_api_* 僅記錄 public metadata，不是廠商支持的轉換入口；未以內部 API 或自製 CSV 代替官方匯出。',
        '本次沒有取得官方重新匯出；時間原點、精度、空白、樣本數與訊號值的新舊官方比較全部 NOT_RUN。',
        '下一步條件：可運行的官方 HPF-to-CSV 介面或既存同來源重新匯出，附版本、全選項／操作紀錄、原檔與輸出 hash。無須研究者憑記憶猜版本。', '',
        '## 驗證', '```json',json.dumps(independent,indent=2),'```',
        '舊 clock_export 完整 scalar 訊號與時間重讀亦執行通過；原 timing、timing_cortex CHECKS/trace 與既有報告均未改。',
        '儲存層、reader 層已取得直接證據；exporter 成因、採集佔位與實際硬體問題仍未決。同步定義與正式分析保持原狀。']
    (report/'SUPPLEMENT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    after = {str(p.relative_to(ROOT)):sha256(p) for p in source_paths}
    if before != after: raise ValueError('Code changed during supplement.')
    dump(report/'supplement_run.json',dict(utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,source_hashes=after,sources_stable=True))
    dump(report/'FINAL_HASHES.json',{str(p.relative_to(report)):sha256(p) for p in report.rglob('*') if p.is_file() and p != marker})
    marker.unlink()
    print('PASS supplement sealed; official reexport not obtained and causal questions remain open.')
    return 0


if __name__ == '__main__': raise SystemExit(main())
