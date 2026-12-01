"""Run the actual non2run synthetic regression suite and retain measured results."""
import io
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]


def main():
    suite = unittest.defaultTestLoader.discover(str(UNIT / 'tests'))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    record = dict(run=result.testsRun,
                  passed=result.testsRun-len(result.skipped)-len(result.failures)-len(result.errors),
                  skipped=[(t.id(), why) for t, why in result.skipped],
                  failures=[(t.id(), s) for t, s in result.failures],
                  errors=[(t.id(), s) for t, s in result.errors],
                  output=stream.getvalue(), exit_code=0 if result.wasSuccessful() else 1)
    (HERE / 'REGRESSION.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print('Regression:', record['run'], 'tests,', record['passed'], 'passed,', len(result.skipped),
          'skipped,', len(result.failures), 'assertions,', len(result.errors), 'errors')
    return record['exit_code']


if __name__ == '__main__': raise SystemExit(main())
