"""Generate only the new traces, selected render rows and synthetic impact."""
import copy
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_io import dump, sha
from reproduction_records import aggregate_records, STRATA
from reproduction_synthetic import compose_trial, fixture


def main():
    trace_tool = Path('C:/Users/Hsin.YH.Yang/.codex/skills/sci-code-verify/scripts/trace.py')
    targets = [('integration', 'reproduction_synthetic:compose_trial', 'window,dindex,slope', 'window,dindex', '68-98'),
               ('aggregation', 'reproduction_records:aggregate_records', 'mean', 'mean', '40-48'),
               ('comparison', 'reproduction_records:compare_records', 'difference,limit', 'difference,limit', '94-98')]
    for unit, target, variables, predict, lines in targets:
        folder = UNIT / 'verification' / unit
        out = folder / 'trace_synthetic.json'
        if out.exists(): raise ValueError('Trace exists; preserve baseline.')
        command = [sys.executable, '-B', str(trace_tool), 'run', '--target', target,
                   '--inputs', str(folder / 'inputs.py'), '--out', str(out), '--path', str(UNIT / 'tools'), '--max-elems', '6']
        p = subprocess.run(command, capture_output=True, encoding='utf-8')
        if p.returncode: raise RuntimeError(p.stderr)
        render = subprocess.run([sys.executable, '-B', str(trace_tool), 'render', str(out),
            '--vars', variables, '--predict', predict, '--lines', lines, '--doc-dir', str(folder)],
            capture_output=True, encoding='utf-8')
        if render.returncode: raise RuntimeError(render.stderr)
        (folder / 'TRACE.md').write_text(render.stdout, encoding='utf-8', newline='\n')
        dump(folder / 'TRACE_META.json', dict(trace_tool_sha256=sha(trace_tool), target=target,
             variables=variables, predict=predict, lines=lines, exit_codes=dict(trace=p.returncode, render=render.returncode),
             inputs_sha256=sha(folder / 'inputs.py'), trace_sha256=sha(out), real_inputs=False))
    c = fixture()
    first = compose_trial(c)
    alt = copy.deepcopy(c); alt['filter']['cutoff'] = 7
    second = compose_trial(alt)
    max_difference = max(abs(a - b) for a, b in zip(first['intermediates'][0]['filtered'], second['intermediates'][0]['filtered']))
    alt = copy.deepcopy(c); alt['denominators']['channels'] = ['a', 'b']
    exchanged = compose_trial(alt)
    dump(HERE / 'IMPACT.json', dict(assumptions='All data and method values are invented, not study observations.',
        cutoff_changed_max_absolute_difference=max_difference,
        baseline_mean=first['metrics'][0]['summary']['mean'][0],
        reversed_name_assignment_mean=exchanged['metrics'][0]['summary']['mean'][0],
        method_approval='NONE', real_results=False))
    dump(UNIT / 'verification/aggregation/IMPACT.json', dict(assumptions='Invented two groups of sizes 2 and 1.',
        equal_group_mean=(3 + 9) / 2, equal_leaf_mean=(0 + 6 + 9) / 3,
        difference=(3 + 9) / 2 - (0 + 6 + 9) / 3, method_approval='NONE'))
    dump(UNIT / 'verification/comparison/IMPACT.json', dict(assumptions='Invented values and tolerances.',
        absolute_difference=abs(11 - 10), specified_atol=.2, unsupported_relaxed_atol=2,
        verdict_changes=True, causal_conclusion=None, method_approval='NONE'))
    print('PASS_NEW_SYNTHETIC_TRACES_AND_IMPACT')


if __name__ == '__main__':
    main()
