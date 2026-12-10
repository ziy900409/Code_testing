"""Synthetic inputs for executed traces; no participant data."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('robustness_signal_trace_input',HERE/'inputs.py')
inputs = importlib.util.module_from_spec(spec);spec.loader.exec_module(inputs)
CONFIG = dict(filter=dict(order=2,cutoff_hz=12.468827930174562,padtype='odd',padlen=9))


def build():
    cases = []
    for name,fixture,subset in [('translation_full',inputs.translation,(0,1,2)),('rotation_pair',inputs.rotation,(0,1))]:
        p,r,lo,hi = fixture()
        cases.append(dict(name=name,args=[p,r,100,lo,hi,1,CONFIG,subset]))
    return cases
