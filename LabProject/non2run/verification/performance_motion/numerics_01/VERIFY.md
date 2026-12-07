# OLS ???? ? ????

????????????? statsmodels ? M0????????????? PROVISIONAL?
????????? INCOMPLETE ???????????????????????? wrapper ???????

## ??? M0???

| ?? | repo assertion | repo errors | checks FAIL | checks errors |
|---|---:|---:|---:|---:|
| M0 | 0 | 0 | 0 | 0 |
| omit_CR1_correction | 3 | 0 | 1 | 0 |
| omit_cluster_sums | 3 | 0 | 1 | 0 |
| inconsistent_lstsq_residuals | 1 | 0 | 1 | 0 |

?????[CHECKS](evidence_02/CHECKS.json)?M0 ?????????? repo ??? checks ? assertion ????? errors?

## ??

#### case `clustered_SVD`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [svd_cluster_estimate:117](../../../tools/performance_motion.py#L117)<br>`inverse = np.linalg.pinv(X)` | `inverse` | `(4×9)`<br>[0.3333, 0.3333, 0.3333, 2.776e-17, 2.776e-17, 2.776e-17, -8.327e-17, -8.327e-17, -8.327e-17]<br>[-0.3333, -0.3333, -0.3333, 0.3333, 0.3333, 0.3333, 1.665e-16, 1.665e-16, 1.665e-16]<br>[-0.3333, -0.3333, -0.3333, 0, 0, 0, 0.3333, 0.3333, 0.3333]<br>[-0.1667, 1.133e-17, 0.1667, -0.1667, -3.152e-19, 0.1667, -0.1667, -5.35e-18, 0.1667] |
| 2 | [svd_cluster_estimate:118](../../../tools/performance_motion.py#L118)<br>`beta = inverse @ y` | `beta` | <details><summary>先預測，再展開</summary>`(4)`<br>[10, 10, 20, 2.017]</details> |
| 3 | [svd_cluster_estimate:119](../../../tools/performance_motion.py#L119)<br>`residual = y-X@beta` | `residual` | `(9)`<br>[0.1167, -0.2, 0.08333, 0.3167, -0.4, 0.08333, -0.1833, 0.1, 0.08333] |
| 4 | [svd_cluster_estimate:120](../../../tools/performance_motion.py#L120)<br>`scores = np.stack([np.bincount(group_index, weights=column) for column in (X*residual[:, None]).T], axis=1)` | `scores` | <details><summary>先預測，再展開</summary>`(3×4)`<br>[1.066e-14, 0, 0, -0.03333]<br>[-1.776e-14, -1.776e-14, 0, -0.2333]<br>[1.066e-14, 0, 1.066e-14, 0.2667]</details> |
| 5 | [svd_cluster_estimate:123](../../../tools/performance_motion.py#L123)<br>`covariance = correction * (bread @ (scores.T @ scores) @ bread.T)` | `covariance` | `(4×4)`<br>[3.027e-29, -3.016e-29, -3.02e-29, -4.561e-17]<br>[-3.016e-29, 1.141e-28, 3.009e-29, 5.979e-16]<br>[-3.02e-29, 3.009e-29, 6.044e-29, 4.249e-16]<br>[-4.561e-17, 5.979e-16, 4.249e-16, 0.008444] |
| 6 | svd_cluster_estimate:134<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`coefficients`: [0] `estimate`: 10<br>`se`: 5.502e-15<br>`ci_low`: 10<br>`ci_high`: 10<br>`simultaneous_ci_low`: 10<br>`simultaneous_ci_high`: 10<br>`p`: 3.027e-31<br>`p_bonferroni`: 1.816e-30<br>[1] `estimate`: 10<br>`se`: 1.068e-14<br>`ci_low`: 10<br>`ci_high`: 10<br>`simultaneous_ci_low`: 10<br>`simultaneous_ci_high`: 10<br>`p`: 1.141e-30<br>`p_bonferroni`: 6.848e-30<br>[2] `estimate`: 20<br>`se`: 7.774e-15<br>`ci_low`: 20<br>`ci_high`: 20<br>`simultaneous_ci_low`: 20<br>`simultaneous_ci_high`: 20<br>`p`: 1.511e-31<br>`p_bonferroni`: 9.066e-31<br>[3] `estimate`: 2.017<br>`se`: 0.09189<br>`ci_low`: 1.621<br>`ci_high`: 2.412<br>`simultaneous_ci_low`: 1.016<br>`simultaneous_ci_high`: 3.017<br>`p`: 0.00207<br>`p_bonferroni`: 0.01242<br>`covariance`: `(4×4)`<br>[3.027e-29, -3.016e-29, -3.02e-29, -4.561e-17]<br>[-3.016e-29, 1.141e-28, 3.009e-29, 5.979e-16]<br>[-3.02e-29, 3.009e-29, 6.044e-29, 4.249e-16]<br>[-4.561e-17, 5.979e-16, 4.249e-16, 0.008444]<br>`fitted`: `(9)`<br>[7.983, 10, 12.02, 17.98, 20, 22.02, 27.98, 30, 32.02]<br>`residual`: `(9)`<br>[0.1167, -0.2, 0.08333, 0.3167, -0.4, 0.08333, -0.1833, 0.1, 0.08333]<br>`leverage`: `(9)`<br>[0.5, 0.3333, 0.5, 0.5, 0.3333, 0.5, 0.5, 0.3333, 0.5]</details> |

#### case `large_endpoint_units`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [svd_cluster_estimate:117](../../../tools/performance_motion.py#L117)<br>`inverse = np.linalg.pinv(X)` | `inverse` | `(4×9)`<br>[0.3333, 0.3333, 0.3333, 2.776e-17, 2.776e-17, 2.776e-17, -8.327e-17, -8.327e-17, -8.327e-17]<br>[-0.3333, -0.3333, -0.3333, 0.3333, 0.3333, 0.3333, 1.665e-16, 1.665e-16, 1.665e-16]<br>[-0.3333, -0.3333, -0.3333, 0, 0, 0, 0.3333, 0.3333, 0.3333]<br>[-0.1667, 1.133e-17, 0.1667, -0.1667, -3.152e-19, 0.1667, -0.1667, -5.35e-18, 0.1667] |
| 2 | [svd_cluster_estimate:118](../../../tools/performance_motion.py#L118)<br>`beta = inverse @ y` | `beta` | <details><summary>先預測，再展開</summary>`(4)`<br>[1e+06, 1e+06, 2e+06, 2.017e+05]</details> |
| 3 | [svd_cluster_estimate:119](../../../tools/performance_motion.py#L119)<br>`residual = y-X@beta` | `residual` | `(9)`<br>[1.167e+04, -2e+04, 8333, 3.167e+04, -4e+04, 8333, -1.833e+04, 1e+04, 8333] |
| 4 | [svd_cluster_estimate:120](../../../tools/performance_motion.py#L120)<br>`scores = np.stack([np.bincount(group_index, weights=column) for column in (X*residual[:, None]).T], axis=1)` | `scores` | <details><summary>先預測，再展開</summary>`(3×4)`<br>[1.164e-09, 0, 0, -3333]<br>[-4.657e-10, -4.657e-10, 0, -2.333e+04]<br>[2.794e-09, 0, 2.794e-09, 2.667e+04]</details> |
| 5 | [svd_cluster_estimate:123](../../../tools/performance_motion.py#L123)<br>`covariance = correction * (bread @ (scores.T @ scores) @ bread.T)` | `covariance` | `(4×4)`<br>[3.612e-19, -3.609e-19, -3.591e-19, -4.998e-07]<br>[-3.609e-19, 4.182e-19, 3.585e-19, 1.945e-06]<br>[-3.591e-19, 3.585e-19, 2.44e-18, 1.044e-05]<br>[-4.998e-07, 1.945e-06, 1.044e-05, 8.444e+07] |
| 6 | svd_cluster_estimate:134<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`coefficients`: [0] `estimate`: 1e+06<br>`se`: 6.01e-10<br>`ci_low`: 1e+06<br>`ci_high`: 1e+06<br>`simultaneous_ci_low`: 1e+06<br>`simultaneous_ci_high`: 1e+06<br>`p`: 3.612e-31<br>`p_bonferroni`: 2.167e-30<br>[1] `estimate`: 1e+06<br>`se`: 6.467e-10<br>`ci_low`: 1e+06<br>`ci_high`: 1e+06<br>`simultaneous_ci_low`: 1e+06<br>`simultaneous_ci_high`: 1e+06<br>`p`: 4.182e-31<br>`p_bonferroni`: 2.509e-30<br>[2] `estimate`: 2e+06<br>`se`: 1.562e-09<br>`ci_low`: 2e+06<br>`ci_high`: 2e+06<br>`simultaneous_ci_low`: 2e+06<br>`simultaneous_ci_high`: 2e+06<br>`p`: 6.099e-31<br>`p_bonferroni`: 3.659e-30<br>[3] `estimate`: 2.017e+05<br>`se`: 9189<br>`ci_low`: 1.621e+05<br>`ci_high`: 2.412e+05<br>`simultaneous_ci_low`: 1.016e+05<br>`simultaneous_ci_high`: 3.017e+05<br>`p`: 0.00207<br>`p_bonferroni`: 0.01242<br>`covariance`: `(4×4)`<br>[3.612e-19, -3.609e-19, -3.591e-19, -4.998e-07]<br>[-3.609e-19, 4.182e-19, 3.585e-19, 1.945e-06]<br>[-3.591e-19, 3.585e-19, 2.44e-18, 1.044e-05]<br>[-4.998e-07, 1.945e-06, 1.044e-05, 8.444e+07]<br>`fitted`: `(9)`<br>[7.983e+05, 1e+06, 1.202e+06, 1.798e+06, 2e+06, 2.202e+06, 2.798e+06, 3e+06, 3.202e+06]<br>`residual`: `(9)`<br>[1.167e+04, -2e+04, 8333, 3.167e+04, -4e+04, 8333, -1.833e+04, 1e+04, 8333]<br>`leverage`: `(9)`<br>[0.5, 0.3333, 0.5, 0.5, 0.3333, 0.5, 0.5, 0.3333, 0.5]</details> |



## ????

```json
[
  {
    "synthetic_score_scale": 1.0,
    "max_covariance_difference": 1.3516327213931712e-13,
    "slope_difference": -1.3988810110276972e-13
  },
  {
    "synthetic_score_scale": 1000.0,
    "max_covariance_difference": 1.3876132397060395e-07,
    "slope_difference": -1.800799509510398e-10
  },
  {
    "synthetic_score_scale": 100000.0,
    "max_covariance_difference": 0.0010025038925190405,
    "slope_difference": -2.0314473658800125e-08
  }
]
```

?????????????????????????????????CR1????????row-major?SVD??? [DECISIONS](DECISIONS.md)???? [SPEC](SPEC.md)?
[???? checks.py?impact.py]??????? status.judge?
