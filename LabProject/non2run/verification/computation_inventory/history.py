"""Read pinned blobs and emit metadata only; never execute historical modules."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
CANDIDATE = '2ec841e6373529f807b6a1c1b56a57ead5189eef'
PATHS = [
    *['LabProject/function/' + n + '.py' for n in
      ['EMG_function', 'Kinematic_function', 'gen_function_001', 'gen_function', 'plotFig_function']],
    *['LabProject/non2run/' + n + '.py' for n in
      ['non3run_LargeFlick', 'non2run_emg_processing', 'non2run_LargeFlick_main',
       'non2run_SmallFlick_main', 'non2run_Spider_main', 'Statistic_table', 'gen_function']],
]


def read(path):
    raw = subprocess.check_output(['git', 'show', CANDIDATE + ':' + path], cwd=REPO)
    oid = subprocess.check_output(['git', 'rev-parse', CANDIDATE + ':' + path], cwd=REPO).decode().strip()
    assert hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest() == oid
    return raw, oid


def inventory():
    records = []
    for path in PATHS:
        raw, oid = read(path)
        tree = ast.parse(raw.decode('utf-8-sig'))
        records.append(dict(path=path, blob_hash=oid, sha256=hashlib.sha256(raw).hexdigest(),
            functions=[dict(name=n.name, line=n.lineno, end_line=n.end_lineno)
                       for n in tree.body if isinstance(n, ast.FunctionDef)],
            calls=[dict(name=ast.unparse(n.func), line=n.lineno,
                        numeric_args=[a.value for a in n.args if isinstance(a, ast.Constant)
                                      and type(a.value) in (int, float)])
                   for n in ast.walk(tree) if isinstance(n, ast.Call)]))
    return dict(candidate=CANDIDATE, historical_executed=False, sources=records)


def display(path, names):
    tree = ast.parse(read(path)[0].decode('utf-8-sig'))
    safe = {'lowpass', 'bandpass', 'highpass', 'bandstop', 'sos', 'odd', 'even', 'constant',
            'rms', 'moving', 'lowpass', 'segment', 'joint', 'rad', 'degree', 'xyz', 'zyx',
            'x', 'y', 'z', 'csv', 'c3d', 'GCStoLCS', 'LCStoGCS', 'right', 'left', 'Right', 'Left',
            'degree', 'degrees', 'low', 'peak_heights', 'mean', 'max', 'vel', 'acc'}
    class Redact(ast.NodeTransformer):
        def visit_Constant(self, n):
            if isinstance(n.value, str) and n.value not in safe:
                return ast.copy_location(ast.Constant('<string redacted>'), n)
            return n
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and (not names or n.name in names):
            print(f'FUNCTION {n.name} original lines {n.lineno}-{n.end_lineno}')
            print(ast.unparse(Redact().visit(n)))
    if names == ['--steps']:
        for n in ast.walk(tree):
            if isinstance(n, (ast.Assign, ast.Expr)):
                s = ast.unparse(n)
                if any(k in s for k in ['cutoff', 'freq', 'smoothing', 'window_width', 'overlap_len', 'kincal.', 'duration =', 'c =',
                    'kin.', 'emg.', 'pf.', 'conf95', 'np.mean', 'np.max', 'np.divide', 'polyfit',
                    'linregress', 'peaks', 'threshold', 'np.std', 'rot_matrix', 'RotMatrix',
                    'joint_angle', 'finger_angle', 'lowpass', 'np.linalg.norm']):
                    print(str(n.lineno) + ': ' + ast.unparse(Redact().visit(n)))


if __name__ == '__main__':
    if len(sys.argv) > 1:
        display(sys.argv[1], sys.argv[2:])
    else:
        (HERE / 'SOURCES.json').write_text(json.dumps(inventory(), indent=2) + '\n', encoding='utf-8', newline='\n')
        print('PASS pinned static inventory; no historical code executed.')
