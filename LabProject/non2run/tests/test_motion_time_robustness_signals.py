"""Repository discovery shares signal-unit acceptance; independent oracle is BA/scalar."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('motion_robustness_signal_checks',
    Path(__file__).resolve().parents[1]/'verification/motion_time_robustness/signals/checks.py')
checks = importlib.util.module_from_spec(spec);spec.loader.exec_module(checks)


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromModule(checks)
