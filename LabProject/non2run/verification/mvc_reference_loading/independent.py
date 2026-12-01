"""Independent archived-byte/AST/cell verification; never calls the new loader/resolver."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0, str(UNIT / 'verification/mvc_reference'))
from verify_report import xml_table


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify_stage(root, out):
    history = load(out / 'historical_sources.json')
    for source in history['sources']:
        raw = subprocess.check_output(['git', 'show', history['commit'] + ':' + source['path']], cwd=REPO)
        assert raw == (out / source['snapshot']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == source['sha256']
        assert hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest() == source['blob_hash']
        text = raw.decode('utf-8-sig')
        nodes = list(ast.walk(ast.parse(text)))
        for loc in source['locators']:
            assert any(type(n).__name__ == loc['kind'] and getattr(n, 'lineno', None) == loc['line']
                       and getattr(n, 'end_lineno', None) == loc['end_line']
                       and ast.get_source_segment(text, n) == loc['source'] for n in nodes)
    claims = load(out / 'claims.json')
    for claim in claims:
        loc = claim['evidence']
        source = next(s for s in history['sources'] if s['path'] == loc['path'])
        assert source['commit'] == loc['commit'] and source['blob_hash'] == loc['blob_hash']
        assert 1 <= loc['line'] <= loc['end_line'] <= len((out / source['snapshot']).read_text(encoding='utf-8-sig').splitlines())
    # Literal independent anchors for the fixed candidate, not output of the extractor.
    emg_source = next(s for s in history['sources'] if s['path'].endswith('/EMG_function.py'))
    text = (out / emg_source['snapshot']).read_text(encoding='utf-8-sig')
    tree = ast.parse(text)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'EMG_processing')
    assignment = next(n for n in function.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'raw_data_path' for t in n.targets))
    assert assignment.lineno == 230 and isinstance(assignment.value, ast.Constant)
    assert isinstance(assignment.value.value, str) and assignment.value.value.endswith('.csv')
    dictionaries = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id in history['mappings']:
                    dictionaries[t.id] = ast.literal_eval(n.value)
                    assert list(dictionaries[t.id].items()) == [tuple(p) for p in history['mappings'][t.id]['effective_pairs']]
    for source in history['sources']:
        if source['path'].endswith('non3run_LargeFlick.py'):
            driver = ast.parse((out / source['snapshot']).read_text(encoding='utf-8-sig'))
            assigns = [n for n in ast.walk(driver) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == 'MVC_value' for t in n.targets)]
            reads = [n for n in assigns if isinstance(n.value, ast.Call)]
            slices = [n for n in assigns if isinstance(n.value, ast.Subscript)]
            assert len(reads) == 2 and len(slices) == 2
            assert all(not n.value.keywords for n in reads)
            assert all(ast.unparse(n.value) == 'MVC_value.iloc[-1, 2:]' for n in slices)
    baseline = root / '6.Reproducibility/mvc_reference_20261201_01'
    prior_tables = load(baseline / 'mvc_tables.json')
    selection = load(out / 'selection.json')
    assert (out / 'selection.json').read_bytes() == (baseline / 'selection.json').read_bytes()
    results = []
    for trial, table, prior in zip(selection, load(out / 'source_chains.json'), prior_tables, strict=True):
        raw_path = root / trial['sources']['emg']
        if raw_path.suffix.lower() == '.csv':
            with raw_path.open(encoding='utf-8-sig', newline='') as stream:
                raw_header = next(csv.reader(stream))
        else:
            import ezc3d
            raw_header = list(ezc3d.c3d(str(raw_path))['parameters']['ANALOG']['LABELS']['value'])
        expected_raw = [r['raw'] for r in table['chain']['channels']]
        assert all(c in raw_header for c in expected_raw)
        file = root / table['source']
        original = xml_table(file)
        cells = original['cells']
        loaded = table['loaded']
        assert hashlib.sha256(file.read_bytes()).hexdigest() == loaded['source']['sha256']
        assert original['sheet'] == loaded['source']['sheet']
        for cell in loaded['cells']:
            independent = cells.get(cell['cell'], {'raw_value': None})
            assert cell['raw_value'] == independent['raw_value']
        dictionary = dictionaries['csv_recolumns_name' if trial['system'] == 'Cortex' else 'c3d_recolumns_name']
        for row in table['chain']['channels']:
            # Missing exact names remain missing; no passthrough/substring oracle.
            assert row['renamed'] == dictionary.get(row['raw'])
            assert row['historical_rename_output_if_selected'] == dictionary.get(row['raw'], row['raw'])
            assert row['actual_processed_index'] is None
            assert row['processed_index'] is None
            if row['summary_cell'] is not None:
                coord = row['summary_cell']
                col = ''.join(c for c in coord if c.isalpha())
                assert cells[col + '1']['raw_value'] == row['renamed']
                label_col = next(c for c, v in cells.items() if c.endswith('1') and v['raw_value'] == 'FileName')
                label_col = ''.join(c for c in label_col if c.isalpha())
                summary_row = ''.join(c for c in coord if c.isdigit())
                assert cells[label_col + summary_row]['raw_value'] == 'Max value'
                assert coord in cells
        assert table['chain']['code_status'] == 'unresolved'
        assert table['chain']['alignment']['denominators'] == []
        assert loaded['reference'] == prior['audit']
        assert loaded['denominator_candidate'] == prior['audit']['passed']
        expected_reason = 'mapping_unresolved' if prior['audit']['passed'] else 'invalid_reference'
        assert table['chain']['alignment']['reason'] == expected_reason
        assert not table['chain']['formal_usable']
        assert not table['normalization_computed']
        results.append(dict(system=trial['system'], raw_header_contains_all_selected=True,
                            raw_header_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                            all_cells_and_exact_name_links_equal=True,
                            strict_file_candidate=loaded['denominator_candidate'],
                            alignment_reason=expected_reason,
                            actual_processed_order_unresolved=True, strict_rejection_preserved=True))
    return dict(passed=True, historical_blobs_and_ast_locators_equal=True,
                fixed_candidate_literal_anchors_equal=True, selection_bytes_equal=True,
                tables=results, real_imvc_computed=False, method_approval='NONE',
                scope='Independent current source bytes/AST and existing XML reader; no historical execution or new cache acceptance.')


if __name__ == '__main__':
    print(json.dumps(verify_stage(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()), indent=2))
