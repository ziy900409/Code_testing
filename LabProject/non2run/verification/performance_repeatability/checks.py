import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from performance_repeatability import repeatability


def main():
    f = pd.DataFrame([dict(subject='synthetic', task='LargeFlick', condition=c,
        capture_trial=i+1, Score=v) for c, values in [('B', [10,20,30]), ('I', [20])]
        for i,v in enumerate(values)])
    s = repeatability(f, 'Score', {'LargeFlick':3}).set_index('condition')
    assert s.loc['B', 'sd'] == 10
    print('PASS sample_sd sd='+repr(s.loc['B','sd']))
    assert pd.isna(s.loc['I', 'sd']) and s.loc['I', 'status'] == 'NOT_ESTIMABLE_SINGLE_TRIAL'
    print('PASS single_trial sd=null')
    f['task'] = 'GridShot'
    s = repeatability(f, 'Score', {'GridShot':1})
    assert s.sd.isna().all()
    print('PASS no_repeats sd=null')


if __name__ == '__main__':
    try: main()
    except AssertionError as exc:
        print('FAIL assertion '+str(exc)); raise SystemExit(1)
