"""Synthetic inputs only. Expected answers belong in tests, not here."""
from timing import SampleAxis


def build():
    return [
        {'name':'exact_boundary','args':[SampleAxis(100,100,first=250),.2,.5]},
        {'name':'between_samples','args':[SampleAxis(120,120,first=900),.201,.509]},
        {'name':'recording_right_edge','args':[SampleAxis(200,200,first=1),.8,1.]},
    ]
