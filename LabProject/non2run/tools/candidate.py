"""Read candidate Git blobs; never import historical drivers or execute top-level IO."""
import ast
from functools import lru_cache
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.interpolate import UnivariateSpline

CANDIDATE = '2ec841e6373529f807b6a1c1b56a57ead5189eef'
REPO = Path(__file__).resolve().parents[3]
KINEMATIC = 'LabProject/function/Kinematic_function.py'


def blob(path, ref=CANDIDATE):
    p = subprocess.run(['git', '-C', str(REPO), 'show', ref+':'+path], capture_output=True)
    if p.returncode:
        raise RuntimeError('Cannot read the pinned local candidate.')
    return p.stdout


@lru_cache
def angular_functions(correct_time=True):
    source = blob(KINEMATIC).decode('utf-8-sig')
    tree = ast.parse(source)
    names = {'Rot2EulerP', 'EulerP2Angular', 'Rot2LocalAngularEP'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise RuntimeError('Candidate function allowlist mismatch.')
    if correct_time:
        # Minimum change: avoid floating stop producing N+1 time values.
        derivative=next(n for n in nodes if n.name=='EulerP2Angular')
        matches = [n for n in ast.walk(derivative) if isinstance(n, ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=='Time' for t in n.targets)]
        if len(matches) != 1:
            raise RuntimeError('Candidate time assignment changed.')
        matches[0].value = ast.parse('np.arange(DataL) / smprate', mode='eval').body
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    namespace = {'np': np, 'UnivariateSpline': UnivariateSpline}
    exec(compile(module, '<pinned-candidate-kinematics>', 'exec'), namespace)
    return namespace


def angular_adapter(rotations, sample_rate):
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError('Invalid motion sample rate.')
    rotations = np.array(rotations, dtype=float, copy=True)
    if rotations.ndim != 3 or rotations.shape[:2] != (3,3) or rotations.shape[2] < 4 or not np.isfinite(rotations).all():
        raise ValueError('Expected finite 3x3xN rotations, N >= 4.')
    return angular_functions()['Rot2LocalAngularEP'](rotations, sample_rate, place='joint', unit='rad')


def inspect_candidate():
    paths = ['LabProject/non2run/non3run_LargeFlick.py',
             'LabProject/non2run/non2run_emg_processing.py', 'LabProject/non2run/Statistic_table.py',
             *['LabProject/function/'+name+'.py' for name in
               ['gen_function_001','gen_function','EMG_function','Kinematic_function','plotFig_function']],
             'LabProject/non2run/gen_function.py']
    rows = []
    for path in paths:
        raw = blob(path)
        source = raw.decode('utf-8-sig')
        tree = ast.parse(source)
        imports = []
        for n in ast.walk(tree):
            if isinstance(n,ast.Import): imports.extend({'module': x.name,'alias': x.asname,'line':n.lineno} for x in n.names)
            elif isinstance(n,ast.ImportFrom): imports.append({'module': n.module,'names':[x.name for x in n.names],'line':n.lineno})
        rows.append({'path':path,'sha256':hashlib.sha256(raw).hexdigest(),'imports':imports,
                     'functions':[{'name':n.name,'line':n.lineno,'end':n.end_lineno}
                                  for n in tree.body if isinstance(n,ast.FunctionDef)]})
    return {'candidate_commit':CANDIDATE,'sources':rows,
        'resolution_scope':'Static candidate relationships; original ambient sys.path and sys.modules were not preserved. New entry never imports these drivers.',
        'resolution': {'driver.func':'LabProject/function/gen_function_001.py',
                       'Kinematic_function.gen':'LabProject/function/gen_function_001.py',
                       'plotFig_function.gen':'AMBIGUOUS: driver directory non2run/gen_function.py precedes appended function directory'},
        'runtime_loading':'Only three allowlisted pure kinematic functions, compiled from Git in memory; other files static only.',
        'patches':['EulerP2Angular.Time = np.arange(DataL) / smprate',
                   'angular_adapter uses supplied motion rate and copies input before candidate mutation'],
        'driver_execution':'Not executed: top-level IO and in-function path overrides.'}


def environment():
    packages = {d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    modules = ['numpy','scipy','pandas','matplotlib','ezc3d','openpyxl','detecta','tqdm','pingouin','xlsxwriter']
    for name in modules: importlib.import_module(name)
    root = Path(__file__).resolve().parents[1]
    return {'python':sys.version,'platform':sys.platform,'packages':dict(sorted(packages.items())),
            'all_direct_imports_passed':True,
            'lock_sha256':hashlib.sha256((root/'requirements-analysis.lock').read_bytes()).hexdigest(),
            'scope':'Recovered execution environment; historical package versions unknown.'}


if __name__ == '__main__':
    # Contains software provenance only; no participant-bearing values or paths.
    destination = Path(__file__).resolve().parents[1] / 'verification' / 'timing' / 'ENVIRONMENT.json'
    destination.write_text(json.dumps({'environment':environment(),'candidate':inspect_candidate()},
                                      ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Environment imports and candidate provenance recorded.')
