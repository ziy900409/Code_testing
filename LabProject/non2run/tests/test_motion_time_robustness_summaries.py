"""Discover the same synthetic acceptance; not a second independent oracle suite."""
import importlib.util
from pathlib import Path

path = Path(__file__).resolve().parents[1]/'verification/motion_time_robustness/summaries/checks.py'
spec = importlib.util.spec_from_file_location('robustness_summary_acceptance', path)
checks = importlib.util.module_from_spec(spec);spec.loader.exec_module(checks)


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromModule(checks)
