"""Private same-selection provenance report; exclusive new study stage only."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sys
import traceback

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
sys.path.insert(0, str(UNIT / 'verification/mvc_reference'))
from official_reexport import file_hash, check_manifest
from inspect_baseline import load, verify
from mvc_reference_loading import load_reference, resolve_chain
from history import extract, locator, CANDIDATE, EMG, DRIVER


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def state(root, paths):
    return {str(p.relative_to(root)): dict(sha256=file_hash(p), size=p.stat().st_size,
            mtime_ns=p.stat().st_mtime_ns) for p in sorted(paths)}


def run(root, out):
    baseline = root / '6.Reproducibility/mvc_reference_20261201_01'
    previous = root / '6.Reproducibility/mvc_reference_20261201_04'
    verify(root, baseline)
    verify(root, previous)
    # Include every previous stage, including failed INCOMPLETE files, without rewriting.
    old_files = {p for stage in out.parent.iterdir() if stage.is_dir() and stage != out
                 for p in stage.rglob('*') if p.is_file()}
    paths = old_files | {root / p for p in load(previous / 'sources_before.json')}
    selection = load(baseline / 'selection.json')
    for trial in selection:
        paths.update(root / name for name in trial['sources'].values())
    before = state(root, paths)
    write(out / 'sources_before.json', before)
    shutil.copyfile(baseline / 'selection.json', out / 'selection.json')
    assert (out / 'selection.json').read_bytes() == (previous / 'selection.json').read_bytes()
    seals = []
    for stage in out.parent.iterdir():
        if not stage.is_dir() or stage == out:
            continue
        for filename in ['FINAL_HASHES.json', 'output_hashes.json']:
            if not (stage / filename).is_file():
                continue
            manifest = load(stage / filename)
            if isinstance(manifest, list):
                manifest = {r['path']: r['sha256'] for r in manifest}
            assert check_manifest(stage, manifest)['passed']
            seals.append(dict(stage=stage.name, seal=filename, sha256=file_hash(stage / filename)))
    history = extract(out)
    write(out / 'historical_sources.json', history)
    # Current reader source establishes current behavior, never historical dependency versions.
    from pandas.io.excel._openpyxl import OpenpyxlReader
    from pandas.io.excel._base import read_excel
    reader = {}
    import pandas, openpyxl
    for name, function in [('read_excel', read_excel), ('OpenpyxlReader.load_workbook', OpenpyxlReader.load_workbook)]:
        text, line = inspect.getsourcelines(function)
        reader[name] = dict(path=str(Path(inspect.getsourcefile(function))), line=line,
                            end_line=line + len(text) - 1, source=''.join(text),
                            file_sha256=file_hash(Path(inspect.getsourcefile(function))))
    write(out / 'current_reader_sources.json', dict(pandas=pandas.__version__, openpyxl=openpyxl.__version__,
          sources=reader, historical_versions_known=False,
          scope='Current default sheet 0 and openpyxl data_only=True only; historical engine/options/runtime unresolved.'))
    old_tables = load(baseline / 'mvc_tables.json')
    old_xml = load(previous / 'independent_verification.json')['tables']
    results = []
    for i, (trial, old, xml) in enumerate(zip(selection, old_tables, old_xml, strict=True)):
        path = root / trial['sources']['mvc']
        assert trial['system'] == old['system'] == xml['system']
        assert file_hash(path) == old['source_sha256']
        loaded = load_reference(path, sheet=old['sheet'], expected_sha256=old['source_sha256'])
        assert loaded['reference'] == old['audit']
        assert loaded['source']['sha256'] == file_hash(previous / f'input_{i:02d}.xlsx')
        raw = old['requested_channels']
        dictionary = history['mappings']['csv_recolumns_name' if trial['system'] == 'Cortex' else 'c3d_recolumns_name']
        pairs = dictionary['effective_pairs']
        mapping = dict(pairs)
        # Conditional header-only projection, not a run of EMG_processing.
        if trial['system'] == 'Cortex':
            selected = [c for c in raw if 'EMG' in c]
        else:
            selected = [c for key, _ in pairs for c in raw if key in c]
            selected = [c for c in selected if 'EMG' in c]
        projected = [mapping.get(c, c) for c in selected]
        proof = dict(naming=dictionary['locator'],
            processing=dict(locator(history, EMG, 'EMG_processing', 229, 270),
                            selected_source_proven=False), external={})
        chain = resolve_chain(loaded, raw, pairs, None, evidence=proof)
        for row in chain['channels']:
            name = row['renamed']
            row['historical_rename_output_if_selected'] = mapping.get(row['raw'], row['raw'])
            row['historical_rename_rule'] = 'Exact dictionary rename; unmatched labels remain unchanged, not an approved identity mapping.'
            row['conditional_processed_indices'] = [j for j, c in enumerate(projected) if c == name] if name else []
            row['actual_processed_index'] = None
            row['actual_source_status'] = 'unresolved_path_override_and_historical_runtime'
            row['external_electrode_muscle_status'] = 'unresolved'
            row['code_status'] = 'unresolved_selected_source'
            row['file_status'] = 'exact_column_and_cell' if row['summary_cell'] else 'unresolved_exact_name'
        results.append(dict(system=trial['system'], source=trial['sources']['mvc'],
            loaded=loaded, chain=chain, raw_channel_evidence=old['requested_channel_source'],
            historical_caller_workbook_status='unresolved_historical_root_folder_iteration_and_runtime',
            conditional_projection=dict(channels=projected, assumption='Caller path reaches the format branch without the unconditional override; not actual historical output.'),
            diagnostic_only=dict(previous_stage=previous.name,
                previous_seal_sha256=file_hash(previous / 'FINAL_HASHES.json'),
                diagnostic_passed=all(c['all_source_tokens_numeric'] and c['cache_finite_positive']
                    and c['cache_equals_decimal_max'] and (not c['strict_formula_rejected'] or c['range_exact'])
                    for c in xml['channels']), formal_usable=False),
            normalization_computed=False))
    write(out / 'source_chains.json', results)
    claims = [
        ('workbook', DRIVER, '<module>', 208, 210, 'Caller concatenates configured root/process folder/subject filename. No explicit sheet_name or engine. Takes iloc[-1,2:], not Max value label.'),
        ('workbook_cortex', DRIVER, '<module>', 673, 675, 'Same positional last-row/third-column rule in Cortex loop.'),
        ('normalization', DRIVER, '<module>', 434, 471, 'Vicon caller sends motion_list path, row-truncates processing_data, then divides numpy values; no name alignment at division.'),
        ('normalization_cortex', DRIVER, '<module>', 916, 954, 'Cortex caller constructs EMG path from staging; row truncation does not establish historical channel identity; division uses values.'),
        ('override', EMG, 'EMG_processing', 229, 234, 'Unconditional reassignment replaces caller path with a literal CSV before format dispatch. Candidate selected-trial processing order cannot be certified.'),
        ('c3d_selection', EMG, 'EMG_processing', 236, 255, 'Conditional C3D branch loops effective dictionary keys, then raw labels, selecting substring matches; it retains full original labels.'),
        ('rename', EMG, 'EMG_processing', 259, 270, 'Select EMG-bearing columns before exact pandas dictionary rename. No suffix stripping. CSV preserves selected original order; C3D conditional order follows nested selection.'),
        ('output_columns', EMG, 'EMG_processing', 314, 324, 'Output frames inherit raw_data.iloc[:,num_columns].columns; no explicit muscle_name reorder.'),
        ('return', EMG, 'EMG_processing', 427, 451, 'Insert time as first column; choose lowpass/rms/moving frame. Conditional schema only; no selected-trial execution proof.'),
        ('summary_writer', EMG, 'Find_MVC_max', 458, 483, 'Directory list .xlsx substring filter; max(axis=0) per file then combined max; append Max value row and write Sheet1. This code computes values, not explicit MAX formula strings; observed workbook authorship/edits unresolved.'),
    ]
    write(out / 'claims.json', [dict(id=id, evidence=locator(history, path, symbol, start, end),
          conclusion=claim, classification='static_source_proven',
          runtime_limit='Candidate is not proven production version; actual import resolution, dependency versions and file bytes at historical execution unknown.')
          for id, path, symbol, start, end, claim in claims])
    write(out / 'old_seals.json', seals)
    # Independent verifier reads the archive and original XML separately from loader.
    from independent import verify_stage
    independent = verify_stage(root, out)
    write(out / 'independent_verification.json', independent)
    after = state(root, paths)
    write(out / 'sources_after.json', after)
    assert before == after
    lines = ['# MVC 歷史讀取與通道對應來源鏈', '',
        '## 實作', '嚴格讀取介面使用指定 sheet／SHA-256 與 data_only=False；沿用 audit_reference／align_reference。',
        'formal_usable 全為 False。公式/cache 診斷只引用既有 _04，不授予接受權限。',
        '## 固定歷史來源', f'候選 {CANDIDATE}；不宣稱已證明為當年產出版本。未執行歷史程式。',
        'claims.json 每項列 commit、file、symbol、行號、Git blob hash；historical_sources.json 及原 bytes .txt 可回查。',
        '讀取端使用未指定工作表的 read_excel；候選呼叫沒有 data_only 或 engine 設定。',
        '當前 pandas 的預設第一表與 openpyxl cache 路徑另附目前安裝版來源，不當作歷史版本證據。',
        '歷史 engine／版本／參數、當年工作表與 cache bytes、是否執行這份候選仍未決。',
        '## 檔案／通道', '同一 selection 逐 bytes 保留，無按結果換來源。逐通道完整鏈在 source_chains.json。',
        '原通道 → 明確歷史字典 → 可證明處理順序（本次 unresolved）→ 精確 MVC 欄 → 摘要 cell 分開保存。',
        'C3D 字典 literal 重複 key 與 Python effective pairs 分開；substring 選欄不等於 rename 可精確命中。',
        'actual_processed_index 保持 null；conditional_processed_indices 只是假設取消路徑覆蓋後的 schema 投影。',
        '外部證據範圍：既有 selection、MVC 檔案及封存的候選字典；沒有提供同一通道到實際電極的受試次紀錄。',
        '既有方法頁的一般貼點說明不能核可同試次的通道鏈；本輪未擴大搜尋或宣稱研究目錄不存在其他證據。',
        '## 因果', '候選的最後列／位置除法規則已由來源證明；不等於所選真實訊號發生錯配。',
        'EMG_processing 入口覆蓋呼叫參數，因此所選來源的歷史 processing_data 名稱／順序保持未決。',
        '公式解釋 strict invalid_denominator；invalid_reference 不證明錯配。cache 的算術一致不證明當年使用或重算時間。',
        '## 方法', '實際貼點、MVC 試次、濾波／包絡／最大窗、公式接受／重算來源與研究者 judge 未取得。',
        'Delsys 官方轉換來源事實接受；版本／選項、缺失成因及硬體完整性仍未決。',
        '舊五項 NOT_RUN、同步、正式窗、EMG 重取樣與目標頻率均保持；沒有真實 iMVC、完整十二人或統計。',
        '## 完整性', 'sources_before／after 保存所有舊研究階段（含 INCOMPLETE）及本次來源 hash／size／mtime。',
        '舊 artifact seals、_04 原 XML 與新嚴格 reader、全部歷史 blob bytes／定位由 independent_verification.json 核對。',
        '舊外部研究文件的既知 hash guard 失敗仍是既有未決；本輪 artifact seal 通過不升格該項。', '']
    (out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    # Hash actual report dependencies; synthetic verification programs have CHECKS/EVIDENCE seals.
    code = [HERE / p for p in ['probe.py', 'history.py', 'independent.py']]
    code += [UNIT / 'tools' / p for p in ['mvc_reference_loading.py', 'mvc_reference.py', 'official_reexport.py', 'candidate.py']]
    code += [UNIT / 'verification/mvc_reference' / p for p in ['verify_report.py', 'inspect_baseline.py']]
    write(out / 'run.json', dict(utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        baseline_head='e5ed1807872a3646436b3f1b133f33e598a034b9', candidate=CANDIDATE,
        source_hashes={str(p.relative_to(UNIT)): file_hash(p) for p in code},
        baseline_seal_sha256=file_hash(baseline / 'FINAL_HASHES.json'),
        previous_seal_sha256=file_hash(previous / 'FINAL_HASHES.json'),
        sources_stable=True, historical_execution=False, real_imvc_computed=False, method_approval='NONE'))
    (out / 'INCOMPLETE').unlink()
    write(out / 'FINAL_HASHES.json', {str(p.relative_to(out)): file_hash(p)
        for p in sorted(out.rglob('*')) if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root, out = args.data_root.resolve(), args.output.resolve()
    if out.exists() or out.parent != root / '6.Reproducibility' or out.is_relative_to(REPO):
        return 2
    out.mkdir()
    (out / 'INCOMPLETE').touch()
    try:
        run(root, out)
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('FAIL new provenance stage; private failure retained in INCOMPLETE stage.')
        return 1
    print('PASS new provenance stage sealed; unresolved sources and strict refusals retained.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
