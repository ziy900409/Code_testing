"""Independent frozen-boundary, audit-chain and local dependency checks."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile


def local_dependencies(tools_dir, starts):
    tools_dir = Path(tools_dir)
    pending = list(starts)
    found = set()
    while pending:
        path = tools_dir/pending.pop()
        if path.name in found or not path.is_file():
            continue
        found.add(path.name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names = []
            if isinstance(node, ast.Import):
                names.extend(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names.append(node.module.split('.')[0])
            for name in names:
                child = tools_dir/(name+'.py')
                if child.is_file() and child.name not in found:
                    pending.append(child.name)
    return found


def check_io(io):
    original = io.configuration()
    with tempfile.TemporaryDirectory(prefix='association-io-synthetic-') as name:
        root = Path(name)
        for field in ('gate','method','judge','measurement'):
            c = deepcopy(original)
            if field == 'gate':c['judgement']['score_gate'] = 'OPEN_VALIDATED_AND_FIXED'
            if field == 'method':c['judgement']['method_status'] = 'VALIDATED'
            if field == 'judge':c['judgement']['researcher_status_judge'] = True
            if field == 'measurement':c['authorization']['independent_measurement_validated'] = True
            path = root/(field+'.json')
            path.write_text(json.dumps(c),encoding='utf-8')
            try:io.configuration(path)
            except ValueError:pass
            else:raise AssertionError('Allowed method promotion '+field)
        yield 'frozen_exploratory_gate_method_judge_and_measurement'
        journal = root/'journal.jsonl'
        io.audit(journal,'synthetic','START','PASS')
        io.audit(journal,'synthetic','DONE','PASS')
        lines = journal.read_text(encoding='utf-8').splitlines()
        row = json.loads(lines[0]);row['status'] = 'CHANGED'
        lines[0] = json.dumps(row)
        journal.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        try:io.audit(journal,'synthetic','AFTER_TAMPER','PASS')
        except ValueError:pass
        else:raise AssertionError('Allowed changed audit history')
        yield 'append_only_hash_chain_tampering_rejected'
    expected = io.source_manifest()
    tools = Path(io.__file__).parent
    starts = [p.name for p in tools.glob('motion_time_association*.py')]
    required = {'tools/'+name for name in local_dependencies(tools,starts)}
    baseline = json.loads((Path(io.HERE)/'BASELINE.json').read_text(encoding='utf-8-sig'))
    protected = {name.removeprefix('LabProject/non2run/') for name in baseline['files']
                 if name.startswith('LabProject/non2run/')}
    missing = required-(set(expected)|protected)
    assert not missing, 'UNPINNED_RUNTIME_DEPENDENCIES: '+','.join(sorted(missing))
    io.check_sources(expected)
    yield 'all_transitive_local_runtime_dependencies_pinned'
