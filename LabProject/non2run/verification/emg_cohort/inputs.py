"""Synthetic inputs only. Expected values live in independent tests."""
import numpy as np

def build():
    return [dict(name='different_events',args=(101,100.,400,2000.)),
            dict(name='recording_zero',args=(1,100.,0,2000.))]
