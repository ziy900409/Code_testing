"""Invented paired records; one source person has blank score values."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tests'))
from test_finger_mr_cohort import fixture
from finger_mr_cohort import cohort_sets


def build():
    m,s=fixture()
    return [dict(name='invented_full_source_membership',call=lambda:cohort_sets(m,s))]
