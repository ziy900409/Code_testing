"""Read-only known-answer acceptance, printing executed check results."""
from pathlib import Path
import sys
import unittest

UNIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(UNIT/'tests'))
from test_personal_condition_response import ResponseContract


def main():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ResponseContract)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print(f'CHECKS tests={result.testsRun} failures={len(result.failures)} errors={len(result.errors)}')
    return int(not result.wasSuccessful())


if __name__=='__main__':raise SystemExit(main())
