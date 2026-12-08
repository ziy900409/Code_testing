"""Expose the same synthetic acceptance to repo discovery; not an independent suite."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('motion_validation_checks',
    Path(__file__).resolve().parents[1]/'verification/motion_time_validation/checks.py')
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromModule(checks)
