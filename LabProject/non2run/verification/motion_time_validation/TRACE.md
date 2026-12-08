#### case `synthetic_known_clock`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [reference_quality:36](../../tools/motion_time_validation.py#L36)<br>`blockers = []` | `blockers` | <details><summary>先預測，再展開</summary>[]</details> |
| 2 | [reference_quality:47](../../tools/motion_time_validation.py#L47)<br>`transfer = 'COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED' if ref.get('compatibility') == 'same_verified' else 'NOT_ESTABLISHED'` | `transfer` | `COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED` |
| 3 | [reference_quality:61](../../tools/motion_time_validation.py#L61)<br>`residuals = []` | `residuals` | <details><summary>先預測，再展開</summary>[]</details> |
| 4 | [reference_quality:75](../../tools/motion_time_validation.py#L75)<br>`residuals = (pairs[:, 0]*a+b-pairs[:, 1]).tolist()` | `residuals` | <details><summary>先預測，再展開</summary>[0, 0, 0]</details> |
| 5 | reference_quality:107<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`blockers`: []<br>`sync_residuals_s`: [0, 0, 0]<br>`resolution_diagnostics`: `time_uncertainty_to_minimum_move`: 0.0015<br>`time_uncertainty_to_merge_gap`: 0.003<br>`spatial_resolution_to_T_times_minimum_move`: `1`: 0.01<br>`2`: 0.005<br>`5`: 0.002<br>`10`: 0.001<br>`20`: 0.0005<br>`50`: 0.0002<br>`interpretation`: `DIAGNOSTICS_ONLY_NOT_ACCEPTANCE_LIMITS`<br>`transfer_to_historical`: `COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED`<br>`precision_acceptance`: `UNSET`</details> |

#### case `different_c3d`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [reference_quality:36](../../tools/motion_time_validation.py#L36)<br>`blockers = []` | `blockers` | <details><summary>先預測，再展開</summary>[]</details> |
| 2 | [reference_quality:42](../../tools/motion_time_validation.py#L42)<br>`blockers.append('C3D_IDENTITY_UNVERIFIED')` | `blockers` | <details><summary>先預測，再展開</summary>[C3D_IDENTITY_UNVERIFIED]</details> |
| 3 | [reference_quality:47](../../tools/motion_time_validation.py#L47)<br>`transfer = 'COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED' if ref.get('compatibility') == 'same_verified' else 'NOT_ESTABLISHED'` | `transfer` | `COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED` |
| 4 | [reference_quality:61](../../tools/motion_time_validation.py#L61)<br>`residuals = []` | `residuals` | <details><summary>先預測，再展開</summary>[]</details> |
| 5 | [reference_quality:75](../../tools/motion_time_validation.py#L75)<br>`residuals = (pairs[:, 0]*a+b-pairs[:, 1]).tolist()` | `residuals` | <details><summary>先預測，再展開</summary>[0, 0, 0]</details> |
| 6 | reference_quality:107<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`blockers`: [C3D_IDENTITY_UNVERIFIED]<br>`sync_residuals_s`: [0, 0, 0]<br>`resolution_diagnostics`: `time_uncertainty_to_minimum_move`: 0.0015<br>`time_uncertainty_to_merge_gap`: 0.003<br>`spatial_resolution_to_T_times_minimum_move`: `1`: 0.01<br>`2`: 0.005<br>`5`: 0.002<br>`10`: 0.001<br>`20`: 0.0005<br>`50`: 0.0002<br>`interpretation`: `DIAGNOSTICS_ONLY_NOT_ACCEPTANCE_LIMITS`<br>`transfer_to_historical`: `COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED`<br>`precision_acceptance`: `UNSET`</details> |

#### case `sync_error`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [reference_quality:36](../../tools/motion_time_validation.py#L36)<br>`blockers = []` | `blockers` | <details><summary>先預測，再展開</summary>[]</details> |
| 2 | [reference_quality:47](../../tools/motion_time_validation.py#L47)<br>`transfer = 'COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED' if ref.get('compatibility') == 'same_verified' else 'NOT_ESTABLISHED'` | `transfer` | `COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED` |
| 3 | [reference_quality:61](../../tools/motion_time_validation.py#L61)<br>`residuals = []` | `residuals` | <details><summary>先預測，再展開</summary>[]</details> |
| 4 | [reference_quality:75](../../tools/motion_time_validation.py#L75)<br>`residuals = (pairs[:, 0]*a+b-pairs[:, 1]).tolist()` | `residuals` | <details><summary>先預測，再展開</summary>[0, 0, -0.1]</details> |
| 5 | [reference_quality:77](../../tools/motion_time_validation.py#L77)<br>`blockers.append('SYNC_RESIDUAL_EXCEEDS_BOUND')` | `blockers` | <details><summary>先預測，再展開</summary>[SYNC_RESIDUAL_EXCEEDS_BOUND]</details> |
| 6 | reference_quality:107<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`blockers`: [SYNC_RESIDUAL_EXCEEDS_BOUND]<br>`sync_residuals_s`: [0, 0, -0.1]<br>`resolution_diagnostics`: `time_uncertainty_to_minimum_move`: 0.0015<br>`time_uncertainty_to_merge_gap`: 0.003<br>`spatial_resolution_to_T_times_minimum_move`: `1`: 0.01<br>`2`: 0.005<br>`5`: 0.002<br>`10`: 0.001<br>`20`: 0.0005<br>`50`: 0.0002<br>`interpretation`: `DIAGNOSTICS_ONLY_NOT_ACCEPTANCE_LIMITS`<br>`transfer_to_historical`: `COMPATIBILITY_RECORDED_NOT_METHOD_VALIDATED`<br>`precision_acceptance`: `UNSET`</details> |

