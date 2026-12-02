12 筆差異（rtol=1e-09, atol=1e-12；共比對 54 筆）

| case | 函式 | 變數（第 k 次變動） | 改動前 | 改動後 | 差 |
|---|---|---|---|---|---|
| invented_orthogonal_recording | analyse_four | `window` #1 | `raw`: `(2000×4×3)` range [0, 6]<br>`residuals`: `(2000×4)` range [0, 0]<br>`raw_indices`: [0, 2000]<br>`fs`: 100<br>`seconds`: 20<br>`times`: `(2000)` range [0, 19.99]<br>`source_sha256`: `invented`<br>`roles`: [R.I.Finger1, R.I.Finger2, R.M.Finger1, R.M.Finger2] | `raw`: `(2000×4×3)` range [0, 6]<br>`residuals`: `(2000×4)` range [0, 0]<br>`raw_indices`: [0, 2000]<br>`fs`: 100<br>`seconds`: 20<br>`times`: `(2000)` range [0, 19.99]<br>`source_sha256`: `invented`<br>`roles`: [R.M.Finger1, R.M.Finger2, R.R.Finger1, R.R.Finger2] | changed |
| invented_orthogonal_recording | window_four | `<return>` #1 | `raw`: `(2000×4×3)` range [0, 6]<br>`residuals`: `(2000×4)` range [0, 0]<br>`raw_indices`: [0, 2000]<br>`fs`: 100<br>`seconds`: 20<br>`times`: `(2000)` range [0, 19.99]<br>`source_sha256`: `invented`<br>`roles`: [R.I.Finger1, R.I.Finger2, R.M.Finger1, R.M.Finger2] | `raw`: `(2000×4×3)` range [0, 6]<br>`residuals`: `(2000×4)` range [0, 0]<br>`raw_indices`: [0, 2000]<br>`fs`: 100<br>`seconds`: 20<br>`times`: `(2000)` range [0, 19.99]<br>`source_sha256`: `invented`<br>`roles`: [R.M.Finger1, R.M.Finger2, R.R.Finger1, R.R.Finger2] | changed |
| invented_orthogonal_recording | window_four | `roles` #1 | [R.I.Finger1, R.I.Finger2, R.M.Finger1, R.M.Finger2] | [R.M.Finger1, R.M.Finger2, R.R.Finger1, R.R.Finger2] | changed |
| invented_signed_slope_band | effect_band | `<return>` #1 | — | `estimate`: `(3)`<br>[-6, 0, 6]<br>`lower`: `(3)`<br>[-8.394, 0, 3.606]<br>`upper`: `(3)`<br>[-3.606, 0, 8.394]<br>`interval`: `centered slope confidence band`<br>`family`: 3 | 新增 |
| invented_signed_slope_band | effect_band | `beta` #1 | — | 3 | 新增 |
| invented_signed_slope_band | effect_band | `family` #1 | — | 3 | 新增 |
| invented_signed_slope_band | effect_band | `half` #1 | — | `(3)`<br>[2.394, 0, 2.394] | 新增 |
| invented_signed_slope_band | effect_band | `prediction` #1 | — | `(3)`<br>[-6, 0, 6] | 新增 |
| invented_signed_slope_band | effect_band | `se` #1 | — | 0.5 | 新增 |
| invented_signed_slope_band | effect_band | `x` #1 | — | [-2, 0, 2] | 新增 |
| invented_signed_slope_band | effect_band | `z` #1 | — | 2.394 | 新增 |
| invented_signed_slope_band | effect_band | `x` #2 | — | `(3)`<br>[-2, 0, 2] | 新增 |
