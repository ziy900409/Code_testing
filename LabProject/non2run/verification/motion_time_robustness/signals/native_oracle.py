"""Independent BA speed oracle on every declared branch and synthetic native fs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from motion_time_robustness_signals import filter_branches
spec=importlib.util.spec_from_file_location('robustness_signals_native_oracle_inputs',HERE/'inputs.py')
inputs=importlib.util.module_from_spec(spec);spec.loader.exec_module(inputs)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    out=ap.parse_args().output
    branches=json.loads((HERE.parent/'PARAMETERS_PROPOSAL.json').read_text(encoding='utf-8'))['phase_secondary']['filter_sensitivity']['branches']
    rows=[]
    for fs in (50,100,180,200,250):
        p,r,lo,hi=inputs.translation(fs=fs);t=np.arange(len(p))/fs
        p+=np.sin(t*7)[:,None,None]*np.array([.5,1,0])
        for row,f in zip(filter_branches(p,r,fs,lo,hi,1,branches),branches):
            b,a=signal.butter(f['order'],f['cutoff_hz'],fs=fs)
            xy=signal.filtfilt(b,a,p[lo:hi,:,:2].mean(axis=1),axis=0,padtype=f['padtype'],padlen=f['padlen'])
            oracle=np.array([fs*np.hypot(*(xy[i+1]-xy[i])) for i in range(len(xy)-1)])
            error=float(np.max(abs(row['result']['speed']-oracle)))
            np.testing.assert_allclose(row['result']['speed'],oracle,atol=1e-8,rtol=1e-8)
            rows.append(dict(fs=fs,branch=f['id'],speed_max_abs_difference_mm_s=error,passed=True))
    with out.open('x',encoding='utf-8',newline='\n') as f:json.dump(dict(source_sha256=hashlib.sha256((UNIT/'tools/motion_time_robustness_signals.py').read_bytes()).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    print('PASS_NATIVE_BA_ORACLE',len(rows))


if __name__=='__main__':main()
