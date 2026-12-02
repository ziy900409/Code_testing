"""Execute new traces and retain the old trace as a read-only comparison."""
import argparse
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,sha


def main(tool):
    command=[sys.executable,'-B',str(tool),'run','--target','finger_mr_angle:analyse_four','--target','finger_mr_angle:window_four',
        '--target','finger_mr_plot_stats:effect_band','--inputs',str(HERE/'inputs.py'),'--out',str(HERE/'trace_synthetic.json'),
        '--path',str(UNIT/'tools')]
    r=subprocess.run(command,capture_output=True,text=True,encoding='utf-8');assert r.returncode==0
    original=UNIT/'verification/finger_angle_score_execution/trace_synthetic.json'
    diff=subprocess.run([sys.executable,'-B',str(tool),'diff',str(original),str(HERE/'trace_synthetic.json')],capture_output=True,text=True,encoding='utf-8')
    (HERE/'TRACE_DIFF.md').write_text(diff.stdout,encoding='utf-8')
    dump(HERE/'TRACE_META.json',dict(tool_sha256=sha(tool),old_trace_sha256=sha(original),diff_exit=diff.returncode,
        role_change_intended=True,geometry_formula_unchanged=True,additional_unit='centered slope confidence band',
        scope='Compare shared synthetic geometry, including changed role metadata; old trace/generator untouched.'))
    print('MR_EXECUTED_TRACE_AND_DIFF_SAVED')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trace-tool',type=Path,required=True);main(p.parse_args().trace_tool)
