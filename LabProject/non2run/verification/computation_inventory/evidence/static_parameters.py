"""Literal arithmetic AST only; no eval, compile or historical IO/execution."""
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from history import PATHS, read, CANDIDATE


def numeric(node, values):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in values:
        return values[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [numeric(n, values) for n in node.elts]
    if isinstance(node, ast.BinOp):
        a, b = numeric(node.left, values), numeric(node.right, values)
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
    raise ValueError('Not static literal arithmetic.')


def main():
    assert not (HERE / 'EVIDENCE_HASHES.json').exists(), 'Already sealed; do not overwrite source evidence.'
    names = {'c', 'down_freq', 'bandpass_cutoff', 'lowpass_freq', 'window_width', 'overlap_len',
             'csv_notch_cutoff_list', 'c3d_notch_cutoff_list', 'lowpass_cutoff', 'duration',
             'joint_threshold', 'ana_threshold', 'start_time', 'end_time'}
    parameters = []
    for path in PATHS:
        raw, oid = read(path)
        tree, values = ast.parse(raw.decode('utf-8-sig')), {}
        for n in tree.body:
            if not isinstance(n, ast.Assign):
                continue
            for target in n.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    try:
                        value = numeric(n.value, values)
                    except ValueError:
                        continue
                    values[target.id] = value
                    parameters.append(dict(path=path, symbol=target.id, line=n.lineno,
                        expression=ast.unparse(n.value), value=value, blob_hash=oid))
    (HERE / 'NUMERIC_PARAMETERS.json').write_text(json.dumps(dict(candidate=CANDIDATE,
        scope='Top-level literal numeric parameters only; no inference of formal study settings or selected task window.',
        parameters=parameters), indent=2) + '\n', encoding='utf-8', newline='\n')
    raw, oid = read('LabProject/non2run/statistic.R')
    assert not raw
    (HERE / 'SUPPLEMENTAL_SOURCES.json').write_text(json.dumps(dict(candidate=CANDIDATE,
        sources=[dict(path='LabProject/non2run/statistic.R', blob_hash=oid,
        sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), status='Empty source, no statistical method defined here.')]), indent=2) + '\n', encoding='utf-8', newline='\n')
    print('PASS static numeric parameter provenance and empty R-source inventory.')


if __name__ == '__main__':
    main()
