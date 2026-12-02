"""Trace only the new complete source-person accounting unit."""
import argparse
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
p=argparse.ArgumentParser();p.add_argument('--trace-tool',type=Path,required=True);a=p.parse_args()
r=subprocess.run([sys.executable,'-B',str(a.trace_tool),'run','--target','finger_mr_cohort:cohort_sets',
    '--inputs',str(HERE/'inputs_cohort.py'),'--out',str(HERE/'trace_cohort.json'),'--path',str(UNIT/'tools')],capture_output=True,text=True,encoding='utf-8')
if r.returncode!=0:raise RuntimeError('Synthetic cohort trace failed.')
print('MR_COHORT_TRACE_SAVED')
