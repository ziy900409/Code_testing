"""Invented balanced random-intercept data; RNG seed fixed in synthetic fixture."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tests'))
from test_finger_angle_statistics import synthetic_table
from finger_angle_statistics import fit_association


def build():
    return [dict(name='invented_within_between_REML',call=lambda:fit_association(synthetic_table(),'Score'))]
