"""Pinned historical sources, AST locators and literal dictionaries; static only."""
import ast
import hashlib
from pathlib import Path
import subprocess

CANDIDATE = '2ec841e6373529f807b6a1c1b56a57ead5189eef'
REPO = Path(__file__).resolve().parents[4]
EMG = 'LabProject/function/EMG_function.py'
DRIVER = 'LabProject/non2run/non3run_LargeFlick.py'
PATHS = [EMG, DRIVER, *['LabProject/non2run/' + p for p in
         ['non2run_emg_processing.py', 'non2run_LargeFlick_main.py',
          'non2run_SmallFlick_main.py', 'non2run_Spider_main.py']]]


def read(path):
    raw = subprocess.check_output(['git', 'show', CANDIDATE + ':' + path], cwd=REPO)
    oid = subprocess.check_output(['git', 'rev-parse', CANDIDATE + ':' + path], cwd=REPO,
                                  text=True).strip()
    assert hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest() == oid
    return raw, oid


def extract(out):
    records = []
    mappings = {}
    for number, path in enumerate(PATHS):
        raw, oid = read(path)
        text = raw.decode('utf-8-sig')
        tree = ast.parse(text)
        snapshot = f'historical_source_{number:02d}.txt'
        (out / snapshot).write_bytes(raw)
        locations = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.Call, ast.Import, ast.ImportFrom, ast.FunctionDef)):
                continue
            segment = ast.get_source_segment(text, node)
            wanted = (isinstance(node, ast.FunctionDef) and node.name in {'EMG_processing', 'Find_MVC_max'}
                      or isinstance(node, (ast.Import, ast.ImportFrom))
                      or not isinstance(node, ast.FunctionDef) and any(t in segment for t in
                         ['MVC_value', 'read_excel', 'np.divide', 'emg.EMG_processing',
                          'csv_recolumns_name', 'c3d_recolumns_name', 'num_columns',
                          'raw_data_path =', 'sys.path.append']))
            if wanted:
                owner = next((f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                              and f.lineno <= node.lineno <= f.end_lineno), '<module>')
                locations.append(dict(symbol=owner, kind=type(node).__name__, line=node.lineno,
                                      end_line=node.end_lineno, source=segment))
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                for name in set(names) & {'csv_recolumns_name', 'c3d_recolumns_name'}:
                    pairs = [(ast.literal_eval(k), ast.literal_eval(v))
                             for k, v in zip(node.value.keys, node.value.values)]
                    mappings[name] = dict(literal_pairs=pairs, effective_pairs=list(dict(pairs).items()),
                        duplicate_literal_keys=len(pairs) - len(dict(pairs)),
                        duplicate_semantics='Python literal uses last assignment; not electrode approval.',
                        locator=dict(commit=CANDIDATE, path=path, symbol=name, line=node.lineno,
                                     end_line=node.end_lineno, blob_hash=oid))
        records.append(dict(commit=CANDIDATE, path=path, blob_hash=oid,
            sha256=hashlib.sha256(raw).hexdigest(), size=len(raw), snapshot=snapshot,
            locators=sorted(locations, key=lambda x: (x['line'], x['end_line']))))
    return dict(commit=CANDIDATE, sources=records, mappings=mappings,
                historical_code_executed=False, historical_production_version_proven=False)


def locator(history, path, symbol, line, end_line):
    source = next(s for s in history['sources'] if s['path'] == path)
    return dict(commit=CANDIDATE, path=path, symbol=symbol, line=line,
                end_line=end_line, blob_hash=source['blob_hash'])
