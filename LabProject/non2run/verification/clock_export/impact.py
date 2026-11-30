"""Synthetic arithmetic sensitivity; never reads study files."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'tools'))
from hpf_export import compare_export


def main():
    cases = []
    for rate in [777.7, 1234.5]:
        rows = np.arange(5000, dtype=np.float32)
        tokens = [format(v, '.7g') for v in rows/np.float32(rate)]
        for missing in [False, True]:
            time = tokens.copy()
            if missing:
                time[10:13] = ['']*3
            result = compare_export(time, ['0']*len(time), np.zeros(len(time)), rate)
            cases.append({'assumed_rate_hz': rate, 'assumed_export': 'float32 division, 7 significant written digits',
                'assumed_internal_blanks': missing, 'hypotheses': result['time_hypothesis_checks'],
                'missing_time_runs': result['missing_time_runs']})
    output = {'scope': 'Synthetic assumptions only; not laboratory limits or accepted exporter settings.',
              'cases': cases, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (HERE/'IMPACT.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    print('PASS synthetic float32/cast-order and missing-row sensitivity saved.')


if __name__ == '__main__':
    main()
