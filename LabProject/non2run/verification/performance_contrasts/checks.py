import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from performance_motion import condition_cells, paired_contrast


def main():
    rows = [dict(subject='synthetic_'+str(i), task='LargeFlick', condition=c,
        capture_trial=j+1, Score=value) for i in range(8)
        for c, value, count in [('B', 30+i, i+1), ('I', 20, 2)] for j in range(count)]
    result, pairs = paired_contrast(condition_cells(pd.DataFrame(rows), 'Score'), 'I', 9)
    expected = np.arange(10., 18.)
    assert result['mean_difference'] == expected.mean()
    print('PASS equal_person_weight difference='+repr(result['mean_difference']))
    oracle = stats.ttest_1samp(expected, 0)
    np.testing.assert_allclose([result['t'], result['p']], [oracle.statistic, oracle.pvalue], rtol=1e-9)
    assert result['family'] == 9 and result['noninferiority_status'] == 'NOT_ASSESSED_NO_MARGIN'
    print('PASS paired_t p='+repr(result['p']))


if __name__ == '__main__':
    try: main()
    except AssertionError as exc:
        print('FAIL assertion '+str(exc)); raise SystemExit(1)
