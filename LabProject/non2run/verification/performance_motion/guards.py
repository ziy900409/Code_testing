"""Read-only export/encoding and baseline-preservation checks for this increment."""
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import sha


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    paths = [*UNIT.joinpath('tools').glob('performance*.py'), UNIT/'tools/heading_duration.py',
             *UNIT.joinpath('tests').glob('test_performance*.py'), UNIT/'tests/test_heading_duration.py']
    for unit in ('performance_motion','heading_duration','performance_contrasts','performance_repeatability'):
        paths.extend(p for p in (UNIT/'verification'/unit).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for p in paths:
        assert p.suffix in {'.py','.md','.json','.png'}, 'Unexpected export type'
        if p.suffix != '.png':
            text = p.read_text(encoding='utf-8-sig')
            assert '\ufffd' not in text, 'Encoding replacement character'
            forbidden = ('01_'+'UR_Lab', '2025_'+'02 Asymmetry', 'All_Score'+'.xlsx!')
            assert not any(token in text for token in forbidden), 'Study source locator in engineering export'
            if p.suffix == '.py': ast.parse(text)
            if p.suffix == '.json': json.loads(text)
    # Existing shared scientific source and evidence must retain their original tracked bytes.
    tracked = subprocess.check_output(['git','diff','--name-only','HEAD','--','LabProject/non2run'],cwd=REPO,stderr=subprocess.PIPE).decode().splitlines()
    assert set(tracked) <= {'LabProject/non2run/README.md'}, 'Unexpected pre-existing tracked modification'
    checks = json.loads((HERE/'evidence_03/CHECKS.json').read_text(encoding='utf-8'))
    assert checks['passed']
    numerical = json.loads((HERE/'numerics_01/evidence_02/CHECKS.json').read_text(encoding='utf-8'))
    assert numerical['passed']
    for module in ('heading_duration','performance_motion','performance_repeatability','angle_emg_score'):
        name = 'tools/'+module+'.py'
        evidence = numerical if module == 'performance_motion' else checks
        assert sha(UNIT/name) == evidence['source_hashes'][name]
    regression = json.loads((HERE/'numerics_01/REGRESSION.json').read_text(encoding='utf-8'))
    assert regression['passed'] and not regression['failures'] and not regression['errors']
    record = dict(utf8=True, parsed=True, allowed_export_types=True,
        no_study_root_or_source_cell_locators=True, previous_tracked_scientific_sources_unchanged=True,
        synthetic_acceptance=True, regression=regression['tests'],
        files={p.relative_to(UNIT).as_posix():sha(p) for p in paths})
    with args.output.open('x',encoding='utf-8') as f:json.dump(record,f,ensure_ascii=False,indent=2)
    print('PERFORMANCE_MOTION_EXPORT_AND_BASELINE_GUARDS_PASS')


if __name__ == '__main__':main()
