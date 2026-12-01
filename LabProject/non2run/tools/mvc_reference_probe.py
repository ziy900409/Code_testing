"""Read-only saved MVC table arithmetic/identity audit; real evidence stays in study root."""
import argparse
import ast
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
import traceback

from openpyxl import load_workbook
from official_reexport import file_hash,check_manifest
from mvc_reference import audit_reference,align_reference
from candidate import blob,CANDIDATE


def write(path,value):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def run(root,baseline,out):
    load=lambda path:json.loads(path.read_text(encoding='utf-8-sig'))
    assert check_manifest(baseline,load(baseline/'FINAL_HASHES.json'))['passed']
    timing=root/'6.Reproducibility/timing_20261130_04'
    assert check_manifest(timing,load(timing/'output_hashes.json'))['passed']
    selection=load(baseline/'selection.json')
    assert selection==load(timing/'selection.json')
    write(out/'selection.json',selection)
    write(out/'researcher_confirmation.json',dict(date='2026-12-01',source='Current researcher conversation',
        statement='所有轉換都是使用 Delsys 官方工具完成的。',
        accepted_scope='Researcher-confirmed provenance of existing conversions.',
        not_confirmed=['historical exporter versions/options','blank/zero causes','hardware clock integrity','formal scientific methods'],
        controlled_reexport='Supplementary causal comparison; not a prerequisite for independent MVC table audit.'))
    paths={baseline/'selection.json',baseline/'FINAL_HASHES.json',timing/'vicon_timing.json',timing/'cortex_timing.json'}
    paths.update(root/t['sources']['mvc'] for t in selection)
    before={str(p.relative_to(root)):dict(sha256=file_hash(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths}
    write(out/'sources_before.json',before)
    results=[]
    for number,trial in enumerate(selection):
        source=root/trial['sources']['mvc']
        shutil.copyfile(source,out/f'input_{number:02d}.xlsx')
        assert file_hash(source)==file_hash(out/f'input_{number:02d}.xlsx')
        raw=load_workbook(source,read_only=True,data_only=False)
        cached=load_workbook(source,read_only=True,data_only=True)
        try:
            sheet=raw.worksheets[0];cache=cached.worksheets[0]
            cells=[];values=[]
            for row in sheet.iter_rows():
                values.append([c.value for c in row])
                cells.extend(dict(cell=c.coordinate,raw_value=c.value,data_type=c.data_type,
                    number_format=c.number_format,cached_value=cache[c.coordinate].value) for c in row)
            audit=audit_reference(values[0],values[1:])
            time_report=load(timing/(trial['system'].lower()+'_timing.json'))
            requested=time_report['emg_channels'] if trial['system']=='Vicon' else [r['channel'] for r in time_report['emg_clocks']]
            alignment=align_reference(audit,requested)
            # Independent pandas reduction; no dropna, source invalidity already retained explicitly.
            import pandas as pd
            independent=pd.read_excel(source,sheet_name=0,engine='openpyxl')
            summary=independent.index[independent['FileName'].eq('Max value')].tolist()
            arithmetic=[]
            for channel in audit['channels']:
                if audit['passed']:
                    assert len(summary)==1
                    value=independent.loc[independent.index!=summary[0],channel].max(skipna=False)
                    assert value==audit['maxima'][channel]==audit['denominators'][channel]
                    arithmetic.append(dict(channel=channel,pandas_max_equal=True))
            results.append(dict(system=trial['system'],identity=trial['identity'],source=trial['sources']['mvc'],
                source_sha256=file_hash(source),sheet=sheet.title,cells=cells,audit=audit,
                requested_channel_source=str((timing/(trial['system'].lower()+'_timing.json')).relative_to(root)),
                requested_channels=requested,exact_alignment=alignment,
                raw_channel_order_equals_mvc_column_order=requested==audit['channels'],
                independent_pandas=arithmetic,
                scope='Saved table arithmetic and raw channel labels only; raw order is not proven to equal historical processing_data order. No real iMVC computed.'))
        finally:raw.close();cached.close()
    write(out/'mvc_tables.json',results)
    source=blob('LabProject/function/EMG_function.py');text=source.decode('utf-8-sig');tree=ast.parse(text)
    mappings=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.Dict):
            names=[target.id for target in node.targets if isinstance(target,ast.Name)]
            if any(name in {'csv_recolumns_name','c3d_recolumns_name'} for name in names):
                pairs=[dict(key=ast.literal_eval(k),value=ast.literal_eval(v)) for k,v in zip(node.value.keys,node.value.values)]
                mapping=dict((r['key'],r['value']) for r in pairs)
                mappings.append(dict(names=names,line=node.lineno,end_line=node.end_lineno,pairs=pairs,
                    scope='Pinned candidate naming only; actual trial electrode/channel mapping not confirmed.',
                    exact_cortex_coverage=[dict(raw=c,target=mapping.get(c)) for r in results if r['system']=='Cortex' for c in r['requested_channels']]))
    write(out/'candidate_mapping.json',dict(candidate=CANDIDATE,path='LabProject/function/EMG_function.py',sha256=__import__('hashlib').sha256(source).hexdigest(),mappings=mappings,executed=False))
    after={str(p.relative_to(root)):dict(sha256=file_hash(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths}
    write(out/'sources_after.json',after);assert before==after
    lines=['# 官方來源確認後：MVC 參考表核對','',
        '研究者確認既有轉換全部使用 Delsys 官方工具。接受此來源事實；當年版本／選項未知，zero／blank 成因與硬體完整性未決。',
        '本階段不等待受控重新匯出；只沿既有同一 selection 兩套來源查核現存 MVC 表，不重算真實 iMVC。','',
        '## 實作與檔案','合成驗收另見 repo verification/mvc_reference；這裡保存真實原始 cell、公式/cache、工作簿副本、來源 hash。',
        '舊官方入口階段與 timing 產物 seal 已核對；本階段來源前後 hash／size／mtime 相同。',
        '## 核對結果','| 來源 | 表內最大值／正分母 | raw 名稱精確對應 | raw 次序等於 MVC 次序 |','|---|---|---|---|']
    for r in results:lines.append(f"| {r['system']} | {r['audit']['passed']} | {r['exact_alignment']['passed']} | {r['raw_channel_order_equals_mvc_column_order']} |")
    lines += ['','原次序不等只描述 raw／MVC 標籤，不證明歷史 processing_data 以相同 raw 次序輸出或曾錯配。',
        '候選歷史命名字典另存 candidate_mapping.json，保留原行號與 source hash；不作實際貼點核可。',
        '表內算術通過以 pandas max(skipna=False) 獨立核對；不證明原始 MVC 訊號前處理或最大值窗正確。',
        '## 因果與方法','不從官方轉換來源推定缺失成因或時鐘正常；不因名稱不同推定原研究錯配。',
        '通道／肌群與 MVC 試次、MVC 峰值／包絡／濾波／窗仍待外部證據或研究者有據判定。',
        'start-1、analog 相對 index/fs、t_EMG=t_C3D-T 不變；未改正式窗／重取樣／目標頻率，未執行完整 12 人或統計。','']
    with (out/'REPORT.md').open('x',encoding='utf-8') as stream:stream.write('\n'.join(lines))
    unit=Path(__file__).resolve().parents[1]
    write(out/'run.json',dict(utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        source_hashes={str(p.relative_to(unit)):file_hash(p) for p in (unit/'tools').glob('*.py')},
        sources_stable=True,real_imvc_computed=False,method_approval='NONE'))
    (out/'INCOMPLETE').unlink()
    write(out/'FINAL_HASHES.json',{str(p.relative_to(out)):file_hash(p) for p in sorted(out.rglob('*')) if p.is_file()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True,type=Path);p.add_argument('--baseline',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    root=a.data_root.resolve();baseline=a.baseline.resolve();out=a.output.resolve();repo=Path(__file__).resolve().parents[3]
    if out.exists() or not out.is_relative_to(root/'6.Reproducibility') or out==root/'6.Reproducibility' or out.is_relative_to(repo) or not baseline.is_relative_to(root/'6.Reproducibility'):return 2
    out.mkdir();(out/'INCOMPLETE').touch()
    try:run(root,baseline,out)
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('FAIL MVC evidence; private details retained in study stage.');return 1
    print('PASS MVC table evidence saved; no real normalization or statistical result.');return 0


if __name__=='__main__':raise SystemExit(main())
