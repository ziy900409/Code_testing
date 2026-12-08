# 動作時間結構獨立分段驗證 · 工程檢核

> 執行證據 evidence_04；數值由本產生器擷取；程式版本與SHA256見 evidence_04/run.json。

## 1. 三層判定

工程PASS；現有獨立參考不足；方法PROVISIONAL。status.judge不由本程式填寫，不建立新Score關聯。

合成checks=23；全庫tests=329、assertion failures=0、errors=0、exit=0、skip=1。
合成錄製=40、六T比較=240、獨立核對=240、PNG/SVG組=20。
M0 checks=23、repository=44；突變=22。兩欄共享驗收案例，並非獨立兩套測試。

## 2. 已知答案及獨立核對

手算靜止／等速／短島／短隙／等號；獨立BA濾波；逐元素掃描；純量曝光、原始索引、片段分割及合併所有移動區間後的中位數。
BA速度最大差=4.973799150320701e-11 mm/s；BA與SOS分類差異共226格；精確等門檻另保留浮點警示，不掩飾差異。
不同fs、非零起點、20/150秒舊窗等價、任意參考窗、缺失內外、單位、共模／獨立雜訊、原始來源一次濾波、參考身分／精度／時鐘／分割均覆蓋。

## 3. 執行追蹤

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



新增200 Hz合成設定的追蹤差異（reference_quality不使用此fs清單）：

6 筆差異（rtol=1e-09, atol=1e-12；共比對 152 筆）

| case | 函式 | 變數（第 k 次變動） | 改動前 | 改動後 | 差 |
|---|---|---|---|---|---|
| different_c3d | reference_quality | `config` #1 | `schema_version`: 1<br>`upstream_delivery`: `6.Reproducibility/motion_time_structure_delivery_20261207_01`<br>`upstream_delivery_seal`: `bfe80a95f77e74b675782c8876adf972d0976bfd63afc286421678d924915b27`<br>`thresholds_mm_s`: [1, 2, 5, 10, 20, 50]<br>`filter`: `order`: 2<br>`cutoff_hz`: 12.47<br>`padtype`: `odd`<br>`padlen`: 9<br>`minimum_move_s`: 0.1<br>`merge_low_gap_s`: 0.05<br>`boundary_trim_s`: 0.25<br>`fs_synthetic`: [50, 100, 180, 250]<br>`method_acceptance`: `speed_error_mm_s`: `None`<br>`fraction_error`: `None`<br>`boundary_error_s`: `None`<br>`duration_error_s`: `None`<br>`reference_requirements`: `position_resolution_mm`: `None`<br>`time_resolution_s`: `None`<br>`speed_uncertainty_mm_s`: `None`<br>`sync_uncertainty_s`: `None`<br>`score_gate`: `CLOSED_THIS_UNIT_NEVER_FITS_SCORE`<br>`method_judge`: `PROVISIONAL`<br>`primary_threshold_mm_s`: `None`<br>`evidence_type`: `METHOD_FEASIBILITY_ONLY` | `schema_version`: 1<br>`upstream_delivery`: `6.Reproducibility/motion_time_structure_delivery_20261207_01`<br>`upstream_delivery_seal`: `bfe80a95f77e74b675782c8876adf972d0976bfd63afc286421678d924915b27`<br>`thresholds_mm_s`: [1, 2, 5, 10, 20, 50]<br>`filter`: `order`: 2<br>`cutoff_hz`: 12.47<br>`padtype`: `odd`<br>`padlen`: 9<br>`minimum_move_s`: 0.1<br>`merge_low_gap_s`: 0.05<br>`boundary_trim_s`: 0.25<br>`fs_synthetic`: [50, 100, 180, 200, 250]<br>`method_acceptance`: `speed_error_mm_s`: `None`<br>`fraction_error`: `None`<br>`boundary_error_s`: `None`<br>`duration_error_s`: `None`<br>`reference_requirements`: `position_resolution_mm`: `None`<br>`time_resolution_s`: `None`<br>`speed_uncertainty_mm_s`: `None`<br>`sync_uncertainty_s`: `None`<br>`score_gate`: `CLOSED_THIS_UNIT_NEVER_FITS_SCORE`<br>`method_judge`: `PROVISIONAL`<br>`primary_threshold_mm_s`: `None`<br>`evidence_type`: `METHOD_FEASIBILITY_ONLY` | changed |
| different_c3d | reference_quality | `previous` #1 | -inf | -inf | nan |
| sync_error | reference_quality | `config` #1 | `schema_version`: 1<br>`upstream_delivery`: `6.Reproducibility/motion_time_structure_delivery_20261207_01`<br>`upstream_delivery_seal`: `bfe80a95f77e74b675782c8876adf972d0976bfd63afc286421678d924915b27`<br>`thresholds_mm_s`: [1, 2, 5, 10, 20, 50]<br>`filter`: `order`: 2<br>`cutoff_hz`: 12.47<br>`padtype`: `odd`<br>`padlen`: 9<br>`minimum_move_s`: 0.1<br>`merge_low_gap_s`: 0.05<br>`boundary_trim_s`: 0.25<br>`fs_synthetic`: [50, 100, 180, 250]<br>`method_acceptance`: `speed_error_mm_s`: `None`<br>`fraction_error`: `None`<br>`boundary_error_s`: `None`<br>`duration_error_s`: `None`<br>`reference_requirements`: `position_resolution_mm`: `None`<br>`time_resolution_s`: `None`<br>`speed_uncertainty_mm_s`: `None`<br>`sync_uncertainty_s`: `None`<br>`score_gate`: `CLOSED_THIS_UNIT_NEVER_FITS_SCORE`<br>`method_judge`: `PROVISIONAL`<br>`primary_threshold_mm_s`: `None`<br>`evidence_type`: `METHOD_FEASIBILITY_ONLY` | `schema_version`: 1<br>`upstream_delivery`: `6.Reproducibility/motion_time_structure_delivery_20261207_01`<br>`upstream_delivery_seal`: `bfe80a95f77e74b675782c8876adf972d0976bfd63afc286421678d924915b27`<br>`thresholds_mm_s`: [1, 2, 5, 10, 20, 50]<br>`filter`: `order`: 2<br>`cutoff_hz`: 12.47<br>`padtype`: `odd`<br>`padlen`: 9<br>`minimum_move_s`: 0.1<br>`merge_low_gap_s`: 0.05<br>`boundary_trim_s`: 0.25<br>`fs_synthetic`: [50, 100, 180, 200, 250]<br>`method_acceptance`: `speed_error_mm_s`: `None`<br>`fraction_error`: `None`<br>`boundary_error_s`: `None`<br>`duration_error_s`: `None`<br>`reference_requirements`: `position_resolution_mm`: `None`<br>`time_resolution_s`: `None`<br>`speed_uncertainty_mm_s`: `None`<br>`sync_uncertainty_s`: `None`<br>`score_gate`: `CLOSED_THIS_UNIT_NEVER_FITS_SCORE`<br>`method_judge`: `PROVISIONAL`<br>`primary_threshold_mm_s`: `None`<br>`evidence_type`: `METHOD_FEASIBILITY_ONLY` | changed |
| sync_error | reference_quality | `previous` #1 | -inf | -inf | nan |
| synthetic_known_clock | reference_quality | `config` #1 | `schema_version`: 1<br>`upstream_delivery`: `6.Reproducibility/motion_time_structure_delivery_20261207_01`<br>`upstream_delivery_seal`: `bfe80a95f77e74b675782c8876adf972d0976bfd63afc286421678d924915b27`<br>`thresholds_mm_s`: [1, 2, 5, 10, 20, 50]<br>`filter`: `order`: 2<br>`cutoff_hz`: 12.47<br>`padtype`: `odd`<br>`padlen`: 9<br>`minimum_move_s`: 0.1<br>`merge_low_gap_s`: 0.05<br>`boundary_trim_s`: 0.25<br>`fs_synthetic`: [50, 100, 180, 250]<br>`method_acceptance`: `speed_error_mm_s`: `None`<br>`fraction_error`: `None`<br>`boundary_error_s`: `None`<br>`duration_error_s`: `None`<br>`reference_requirements`: `position_resolution_mm`: `None`<br>`time_resolution_s`: `None`<br>`speed_uncertainty_mm_s`: `None`<br>`sync_uncertainty_s`: `None`<br>`score_gate`: `CLOSED_THIS_UNIT_NEVER_FITS_SCORE`<br>`method_judge`: `PROVISIONAL`<br>`primary_threshold_mm_s`: `None`<br>`evidence_type`: `METHOD_FEASIBILITY_ONLY` | `schema_version`: 1<br>`upstream_delivery`: `6.Reproducibility/motion_time_structure_delivery_20261207_01`<br>`upstream_delivery_seal`: `bfe80a95f77e74b675782c8876adf972d0976bfd63afc286421678d924915b27`<br>`thresholds_mm_s`: [1, 2, 5, 10, 20, 50]<br>`filter`: `order`: 2<br>`cutoff_hz`: 12.47<br>`padtype`: `odd`<br>`padlen`: 9<br>`minimum_move_s`: 0.1<br>`merge_low_gap_s`: 0.05<br>`boundary_trim_s`: 0.25<br>`fs_synthetic`: [50, 100, 180, 200, 250]<br>`method_acceptance`: `speed_error_mm_s`: `None`<br>`fraction_error`: `None`<br>`boundary_error_s`: `None`<br>`duration_error_s`: `None`<br>`reference_requirements`: `position_resolution_mm`: `None`<br>`time_resolution_s`: `None`<br>`speed_uncertainty_mm_s`: `None`<br>`sync_uncertainty_s`: `None`<br>`score_gate`: `CLOSED_THIS_UNIT_NEVER_FITS_SCORE`<br>`method_judge`: `PROVISIONAL`<br>`primary_threshold_mm_s`: `None`<br>`evidence_type`: `METHOD_FEASIBILITY_ONLY` | changed |
| synthetic_known_clock | reference_quality | `previous` #1 | -inf | -inf | nan |


## 4. 事前鑑別及實作突變

事前暫存參考只驗彙整契約：M0 4 tests；6種突變；不聲稱整條管線的獨立參考實作。
首輪evidence_01的minimum突變含TypeError，不算成功攔截；修正測試斷言後保留evidence_02，最終以本輪凍結來源前後hash一致及突變副本hash為準。

| 突變 | checks assertions | checks errors | checks exit | repo assertions | repo errors | repo exit | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| M0 | 0 | 0 | 0 | 0 | 0 | 0 | baseline |
| speed_fs | 4 | 0 | 1 | 5 | 0 | 1 | assertion_killed |
| unit_scale | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| centroid_sum | 3 | 0 | 1 | 4 | 0 | 1 | assertion_killed |
| z_horizontal | 4 | 0 | 1 | 5 | 0 | 1 | assertion_killed |
| double_filter | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| validity | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| identity_gate | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| evidence_gate | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| sync_gate | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| precision_gate | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| split_leakage | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| time_uncertainty | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| clock_mapping | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| reference_velocity | 3 | 0 | 1 | 3 | 0 | 1 | assertion_killed |
| boundary_sign | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| fraction | 6 | 0 | 1 | 10 | 0 | 1 | assertion_killed |
| equality | 2 | 0 | 1 | 4 | 0 | 1 | assertion_killed |
| minimum | 7 | 0 | 1 | 15 | 0 | 1 | assertion_killed |
| gap | 3 | 0 | 1 | 6 | 0 | 1 | assertion_killed |
| origin | 1 | 0 | 1 | 3 | 0 | 1 | assertion_killed |
| denominator | 1 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| median | 2 | 0 | 1 | 3 | 0 | 1 | assertion_killed |

## 5. 方法項及學習需求

| 決策 | 替代方案 | 影響實測 | 依賴概念 | status.judge | 判定 |
|---|---|---|---|---|---|
| 固定六T、去島／合併 | 外部精度支持的固定範圍 | impact.json、synthetic_results.json | speed-threshold-identifiability待建立 | 未取得 | 暫定 |
| 一次濾波與邊界 | 各裁0.25秒 | boundary_trim_summary | residual-analysis-cutoff | null | 暫定 |
| 前向速度／曝光分母 | 改微分須新規格 | checks.json、independent_checks.json | numerical-differentiation-noise | null | 暫定 |
| 參考精度／同步／配置 | 獨立證書與分配置驗收 | 研究區reference_inventory、合成reference gate | independent-reference-metrology待建立、rigid-body-cluster-tracking | 未取得／null | 暫定 |

學習需求留本單元：門檻物理意義、誤差預算、時間映射與共模盲點；閱讀入口見SPEC §5及既有METHOD_INVENTORY。不新增KB主張或提升學習狀態。

## 6. 研究者判定

| 方法項 | 判定 | 日期 |
|---|---|---|
| 全部暫定方法 | | |
