"""Runnable source checks; dependencies are reused, not called independent oracles."""
from pathlib import Path
import sys
import unittest

UNIT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(UNIT / 'tests'))
import test_motion_time_association_sources as cases


def run():
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(cases))
    print('SOURCE_CHECKS', dict(tests=result.testsRun, assertion_failures=len(result.failures), errors=len(result.errors)))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__': raise SystemExit(run())
