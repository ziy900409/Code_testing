import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from performance_motion import fit_association


def main():
    rng = np.random.default_rng(59)
    rows = []
    for i in range(8):
        for condition, offset in [('B',0),('I',3)]:
            for trial in range(3):
                x = 20*i + rng.normal()
                rows.append(dict(subject='synthetic_'+str(i), task='LargeFlick', condition=condition,
                    heading_area=x, Score=10*i+2*x+offset+rng.normal()))
    f = pd.DataFrame(rows)
    f['Score'] *= 1000  # Synthetic scale stress; the fixed covariance tolerance must hold.
    m, d, _ = fit_association(f, 'Score', 'heading_area')
    assert m['status'] == 'ESTIMATED', 'Known identifiable synthetic model must be estimable'
    X = np.column_stack([np.ones(len(f)),
        *[(f.subject == s).to_numpy(float) for s in sorted(f.subject.unique())[1:]],
        (f.condition == 'I').to_numpy(float), (f.heading_area-f.groupby('subject').heading_area.transform('mean')).to_numpy()])
    oracle = sm.OLS(f.Score, X).fit(cov_type='cluster', cov_kwds={'groups':f.subject, 'use_correction':True}, use_t=True)
    np.testing.assert_allclose(m['covariance'], oracle.cov_params(), rtol=1e-9, atol=1e-8)
    print('PASS independent_CR1 max_covariance_error='+repr(float(np.max(abs(np.array(m['covariance'])-oracle.cov_params().to_numpy())))))
    error = abs(m['coefficients']['heading_area_W']['estimate']-oracle.params.iloc[-1])
    assert error < 1e-9 and abs(d.groupby('subject').heading_area_W.mean()).max() < 1e-9
    print('PASS centered_FE slope_error='+repr(float(error)))


if __name__ == '__main__':
    try: main()
    except AssertionError as exc:
        print('FAIL assertion '+str(exc)); raise SystemExit(1)
