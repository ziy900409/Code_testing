"""Independent XLSX XML/cache diagnosis; never accepts a formula as a denominator."""
import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import traceback
from xml.etree import ElementTree as ET
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from official_reexport import file_hash, check_manifest
from mvc_reference import audit_reference, align_reference
from candidate import blob, CANDIDATE
from inspect_baseline import load, verify

NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def xml_table(path):
    """Resolve first sheet through OOXML relationships, independently of openpyxl."""
    with ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in
                 ['xl/workbook.xml', 'xl/_rels/workbook.xml.rels']}
        book = ET.fromstring(parts['xl/workbook.xml'])
        first = book.find('s:sheets/s:sheet', NS)
        rels = ET.fromstring(parts['xl/_rels/workbook.xml.rels'])
        rel = next(r for r in rels if r.attrib['Id'] == first.attrib[f'{{{R}}}id'])
        assert rel.attrib.get('TargetMode') != 'External'
        target = rel.attrib['Target']
        name = target.lstrip('/') if target.startswith('/') else 'xl/' + target
        assert '..' not in PurePosixPath(name).parts
        parts[name] = archive.read(name)
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            parts['xl/sharedStrings.xml'] = archive.read('xl/sharedStrings.xml')
            strings = [''.join(t.text or '' for t in n.findall('.//s:t', NS)) for n in
                       ET.fromstring(parts['xl/sharedStrings.xml']).findall('s:si', NS)]
        sheet = ET.fromstring(parts[name])
    cells = {}
    for cell in sheet.findall('s:sheetData/s:row/s:c', NS):
        coord = cell.attrib['r']
        value = cell.find('s:v', NS)
        token = value.text if value is not None else None
        formula = cell.find('s:f', NS)
        kind = cell.attrib.get('t', 'n')
        if kind == 's':
            cached = strings[int(token)]
        elif kind == 'inlineStr':
            cached = ''.join(t.text or '' for t in cell.findall('s:is//s:t', NS))
        elif kind == 'n':
            cached = float(token) if token is not None else None
        elif kind == 'b':
            cached = token == '1'
        else:
            cached = token
        raw = '=' + (formula.text or '') if formula is not None else cached
        cells[coord] = dict(raw_value=raw, cached_value=cached,
                            formula=(formula.text or '') if formula is not None else None,
                            has_formula=formula is not None,
                            xml_formula=(formula.text or '') if formula is not None else None,
                            formula_attributes=dict(formula.attrib) if formula is not None else {},
                            xml_type=kind, token=token)
    masters = {c['formula_attributes']['si']: (coord, c)
               for coord, c in cells.items()
               if c['formula_attributes'].get('t') == 'shared' and c['xml_formula']}
    for coord, cell in cells.items():
        attrs = cell['formula_attributes']
        if attrs.get('t') != 'shared' or cell['xml_formula']:
            continue
        master_coord, master = masters[attrs['si']]
        match = re.fullmatch(r'MAX\(([A-Z]+)([1-9][0-9]*):\1([1-9][0-9]*)\)', master['xml_formula'])
        start, end = master['formula_attributes']['ref'].split(':')
        master_col, master_row = re.fullmatch(r'([A-Z]+)([0-9]+)', master_coord).groups()
        col, row = re.fullmatch(r'([A-Z]+)([0-9]+)', coord).groups()
        assert match and match[1] == master_col and row == master_row
        end_col, end_row = re.fullmatch(r'([A-Z]+)([0-9]+)', end).groups()
        assert start == master_coord and end_row == row
        assert col_number(master_col) <= col_number(col) <= col_number(end_col)
        cell['formula'] = f'MAX({col}{match[2]}:{col}{match[3]})'
        cell['raw_value'] = '=' + cell['formula']
    return dict(sheet=first.attrib['name'], cells=cells, parts=parts)


def col_number(col):
    value = 0
    for letter in col: value = value * 26 + ord(letter) - ord('A') + 1
    return value


def numeric_token(cell):
    if cell is None or cell['formula'] is not None or cell['xml_type'] != 'n' or cell['token'] is None:
        return None
    try:
        value = Decimal(cell['token'])
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def diagnose_summary(cells, coordinate, source_coordinates):
    """Classify bounded same-column MAX without executing a spreadsheet formula."""
    cell = cells[coordinate]
    formula = cell['formula']
    match = re.fullmatch(r'MAX\(([A-Z]+)([1-9][0-9]*):\1([1-9][0-9]*)\)', formula or '')
    addressed = ([f'{match[1]}{i}' for i in range(int(match[2]), int(match[3]) + 1)]
                 if match else [])
    source_values = [numeric_token(cells.get(c)) for c in source_coordinates]
    valid_sources = bool(source_values) and all(v is not None for v in source_values)
    maximum = max(source_values) if valid_sources else None
    cache = numeric_token(dict(cell, formula=None))
    return dict(cell=coordinate, raw_value=cell['raw_value'], cache_token=cell['token'],
                formula=formula, formula_supported=bool(match),
                source_cells=source_coordinates, formula_cells=addressed,
                range_exact=bool(match) and addressed == source_coordinates,
                all_source_tokens_numeric=valid_sources,
                decimal_maximum=str(maximum) if maximum is not None else None,
                cache_finite_positive=cache is not None and cache > 0,
                cache_equals_decimal_max=cache is not None and maximum is not None and cache == maximum,
                strict_formula_rejected=formula is not None,
                acceptance='DIAGNOSTIC_ONLY_NO_REFERENCE_PROMOTION')


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def source_state(root, baseline):
    paths = {root / name for name in load(baseline / 'sources_before.json')}
    paths.update(p for p in baseline.rglob('*') if p.is_file())
    return {str(p.relative_to(root)): dict(sha256=file_hash(p), size=p.stat().st_size,
                                         mtime_ns=p.stat().st_mtime_ns) for p in sorted(paths)}


def run(root, baseline, out):
    verify(root, baseline)
    before = source_state(root, baseline)
    write(out / 'sources_before.json', before)
    shutil.copyfile(baseline / 'selection.json', out / 'selection.json')
    tables = load(baseline / 'mvc_tables.json')
    results = []
    import pandas as pd
    for index, old in enumerate(tables):
        path = root / old['source']
        copied = baseline / f'input_{index:02d}.xlsx'
        assert file_hash(path) == old['source_sha256'] == file_hash(copied)
        shutil.copyfile(copied, out / f'input_{index:02d}.xlsx')
        independent = xml_table(copied)
        assert independent['sheet'] == old['sheet']
        for part_index, (name, data) in enumerate(independent['parts'].items()):
            (out / f'input_{index:02d}_part_{part_index:02d}.xml').write_bytes(data)
        cells = independent['cells']
        for recorded in old['cells']:
            actual = cells.get(recorded['cell'], dict(raw_value=None, cached_value=None))
            assert actual['raw_value'] == recorded['raw_value']
            assert actual['cached_value'] == recorded['cached_value']
        max_row = max(int(re.search(r'[0-9]+$', c)[0]) for c in cells)
        # Preserve physical column order, including multi-letter columns.
        columns = sorted((re.sub('[0-9]', '', c) for c in cells if re.fullmatch('[A-Z]+1', c)), key=col_number)
        headers = [cells[c + '1']['raw_value'] for c in columns]
        rows = [[cells.get(c + str(r), {}).get('raw_value') for c in columns] for r in range(2, max_row + 1)]
        audit = audit_reference(headers, rows)
        assert audit == old['audit']
        alignment = align_reference(audit, old['requested_channels'])
        assert alignment == old['exact_alignment']
        summary_row = audit['summary_row_index'] + 2
        dataframe = pd.read_excel(copied, engine='openpyxl')
        pandas_summary = dataframe.index[dataframe['FileName'].eq('Max value')].tolist()
        assert pandas_summary == [summary_row - 2]
        channels = []
        for channel in audit['channels']:
            col = columns[headers.index(channel)]
            source_cells = [f'{col}{r}' for r in range(2, max_row + 1) if r != summary_row]
            result = diagnose_summary(cells, f'{col}{summary_row}', source_cells)
            cache = cells[f'{col}{summary_row}']['cached_value']
            pandas_max = dataframe.loc[dataframe.index != pandas_summary[0], channel].max(skipna=False)
            result.update(channel=channel, pandas_max=float(pandas_max),
                          pandas_equals_decimal=float(pandas_max) == float(result['decimal_maximum']),
                          pandas_equals_cache=float(pandas_max) == cache)
            assert result['all_source_tokens_numeric']
            assert result['cache_finite_positive'] and result['cache_equals_decimal_max']
            assert result['pandas_equals_decimal'] and result['pandas_equals_cache']
            if result['formula'] is not None:
                assert result['formula_supported'] and result['range_exact']
            channels.append(result)
        results.append(dict(system=old['system'], source=old['source'], sheet=old['sheet'],
                            part_names=list(independent['parts']), xml_cells=cells,
                            original_cells_equal=True, strict_audit=audit, strict_alignment=alignment,
                            channels=channels, original_bytes_equal=True))
    # Verify the pinned AST evidence, without importing or executing historical code.
    import ast
    mapping = load(baseline / 'candidate_mapping.json')
    candidate = blob(mapping['path'])
    assert mapping['candidate'] == CANDIDATE
    assert __import__('hashlib').sha256(candidate).hexdigest() == mapping['sha256']
    tree = ast.parse(candidate.decode('utf-8-sig'))
    for recorded in mapping['mappings']:
        node = next(n for n in tree.body if isinstance(n, ast.Assign) and n.lineno == recorded['line'])
        pairs = [dict(key=ast.literal_eval(k), value=ast.literal_eval(v)) for k, v in zip(node.value.keys, node.value.values)]
        assert pairs == recorded['pairs'] and node.end_lineno == recorded['end_line']
        assert [t.id for t in node.targets if isinstance(t, ast.Name)] == recorded['names']
        dictionary = {r['key']: r['value'] for r in pairs}
        expected = [dict(raw=c, target=dictionary.get(c)) for table in tables if table['system']=='Cortex' for c in table['requested_channels']]
        assert recorded['exact_cortex_coverage'] == expected
    write(out / 'independent_verification.json', dict(tables=results, candidate_ast_equal=True,
          baseline=str(baseline.relative_to(root)), old_manifest=load(baseline / 'FINAL_HASHES.json'),
          causal_verdict='Formula cells explain strict rejection; cache arithmetic is separate file evidence.',
          real_imvc_computed=False, method_approval='NONE'))
    after = source_state(root, baseline)
    write(out / 'sources_after.json', after)
    assert before == after
    lines = ['# MVC 原 cell 型態與獨立算術診斷', '',
             '本階段沿用同一 selection；原表、既有封存與正式模組未修改。',
             '## 實作', '原 XML 逐格值與既有 raw/cache 一致；strict audit 與 alignment 完整回放一致。',
             '公式按既有 SPEC 拒絕。invalid_denominator 不足以推出 cache 數值無效；invalid_reference 不證明通道錯配。',
             '## 檔案證據', '| 來源 | strict audit | alignment 原因 | cell／cache／獨立算術 |', '|---|---|---|---|']
    for result in results:
        lines.append(f"| {result['system']} | {result['strict_audit']['passed']} | {result['strict_alignment']['reason']} | 見 independent_verification.json |")
    lines += ['', '## 診斷假設',
              'H1：公式型態觸發拒絕，由原 XML f、原 cell 與 strict replay 支持。',
              'H2：cache 缺失／過期；本次完整有限正 cache 與 Decimal 原 token 最大值、pandas 一致，未支持此假設。',
              'H3：MAX 範圍錯誤；已逐欄比對公式涵蓋所有來源列且排除摘要列，未支持此假設。',
              'H4：摘要定位／reader 錯誤；原 XML relationships、逐格及摘要定位重讀一致，未支持此假設。',
              '## 因果界線', '以上只解釋本次檔案層的拒絕，不證明建立公式者、修改歷史、當年載入方式或 cache 更新時間。',
              '## 方法', '所有 cache 核對為診斷，不自動提升成可用 reference；未套用候選 mapping、未重算真實 iMVC。',
              '研究者已確認既有轉換皆用 Delsys 官方工具；版本／選項、缺失成因及硬體完整性仍未決。',
              '舊五項 NOT_RUN、同步定義、正式窗、重取樣與目標頻率均保持；沒有執行歷史主程式、完整十二人或統計。',
              '來源前後 hash／size／mtime、舊封存及本階段工具 hash 已保存。', '']
    lines += ['先前失敗／成功輪次均依原狀保留；現行 reader 另有空公式與不支持 shared master 的拒絕合成案例。', '']
    with (out / 'REPORT.md').open('x', encoding='utf-8') as stream: stream.write('\n'.join(lines))
    paths = [HERE / 'verify_report.py', HERE / 'inspect_baseline.py', UNIT / 'tools/mvc_reference.py']
    write(out / 'run.json', dict(source_hashes={str(p.relative_to(UNIT)): file_hash(p) for p in paths},
          baseline_seal_sha256=file_hash(baseline / 'FINAL_HASHES.json'), real_imvc_computed=False))
    (out / 'INCOMPLETE').unlink()
    write(out / 'FINAL_HASHES.json', {str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob('*')) if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    for name in ['data-root', 'baseline', 'output']: parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    root, baseline, out = args.data_root.resolve(), args.baseline.resolve(), args.output.resolve()
    if out.exists() or out == root / '6.Reproducibility' or not out.is_relative_to(root / '6.Reproducibility') or out.is_relative_to(REPO) or not baseline.is_relative_to(root / '6.Reproducibility'):
        return 2
    out.mkdir()
    (out / 'INCOMPLETE').touch()
    try:
        run(root, baseline, out)
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('FAIL independent diagnosis; details retained only in new research stage.')
        return 1
    print('PASS independent file diagnosis sealed; strict reference rejection retained.')
    return 0


if __name__ == '__main__': raise SystemExit(main())
