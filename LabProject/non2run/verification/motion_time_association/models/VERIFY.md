# 動作時間關聯模型 · 檢核

> Base 8e6cace；新增純計算程式，舊kernel byte保持；本單元只含合成輸入，沒有執行研究資料關聯。

## 1. 實作與方法分開

執行驗收狀態 `PASS`；數值已知答案 9、集合判準 9；受控突變 12/12。實測輸出與版本見 [verification_results.json](verification_results.json)。
方法層維持 PROVISIONAL，researcher judge=null、獨立速度／片段真值未建立；工程PASS不代表門檻或量測有效。

## 2. 符號與接口

| 符號 | 程式變數 | 單位／粒度 |
|---|---|---|
| y | outcome | 每錄製原Score／accuracy／hittcount |
| x | metric | fraction／mm/s，每次一個 |
| G,n,k | n_subjects,n_observations,parameters | 受試者／錄製／參數數 |
| beta | beta,coefficients[metric_W].estimate | outcome／原metric |
| r | partial_r | nuisance殘差normalized dot，無單位 |

公共函式：fit_model、prepare_cohorts、fit_models、summarize_sensitivity、model_schema。新增family所有係數均重算；stress遞迴移除推論欄位。summary只作scenario對同T軸baseline差；上層以完整六T模型列呈現T依賴，不指定primaryT。

## 3. 執行追蹤

以下為trace.py render原文；四例均為人工資料，所有可預測值保持折疊。

#### case `analytic_adjusted`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [fit_model:147](../../../tools/motion_time_association_models.py#L147)<br>`legacy_family = model['family']` | `legacy_family` | 8 |
| 2 | [fit_model:155](../../../tools/motion_time_association_models.py#L155)<br>`degrees = model['clusters_df']` | `degrees` | 5 |
| 3 | [fit_model:156](../../../tools/motion_time_association_models.py#L156)<br>`simultaneous = float(stats.t.ppf(1-.05/(2*family), degrees))` | `simultaneous` | <details><summary>先預測，再展開</summary>7.906</details> |
| 4 | [fit_model:164](../../../tools/motion_time_association_models.py#L164)<br>`denominator = float(np.linalg.norm(x)*np.linalg.norm(y))` | `denominator` | 127 |
| 5 | [fit_model:167](../../../tools/motion_time_association_models.py#L167)<br>`r = float((x/np.linalg.norm(x)) @ (y/np.linalg.norm(y)))` | `r` | <details><summary>先預測，再展開</summary>0.7559</details> |
| 6 | fit_model:175<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `{'status': 'ESTIMATED', 'n_observations': 72, 'n_subjects': 6, 'outcome': 'Score', 'predictors': ['moving_speed_median'], 'family': 96, 'condition_adjusted': True, 'method': 'Subject fixed intercep...`<br>[1] `        subject        task condition  ...  fitted  residual  leverage
0   synthetic_0  LargeFlick         B  ...   998.0       1.0  0.145833
1   synthetic_0  LargeFlick         B  ...  1000.0     ...`<br>[2] `        subject        task condition  ...   Score  accuracy  hittcount
0   synthetic_0  LargeFlick         B  ...   999.0     49.99        101
1   synthetic_0  LargeFlick         B  ...   998.0   ...`</details> |

#### case `varying_slopes_family144`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [fit_model:147](../../../tools/motion_time_association_models.py#L147)<br>`legacy_family = model['family']` | `legacy_family` | 12 |
| 2 | [fit_model:155](../../../tools/motion_time_association_models.py#L155)<br>`degrees = model['clusters_df']` | `degrees` | 5 |
| 3 | [fit_model:156](../../../tools/motion_time_association_models.py#L156)<br>`simultaneous = float(stats.t.ppf(1-.05/(2*family), degrees))` | `simultaneous` | <details><summary>先預測，再展開</summary>8.618</details> |
| 4 | [fit_model:164](../../../tools/motion_time_association_models.py#L164)<br>`denominator = float(np.linalg.norm(x)*np.linalg.norm(y))` | `denominator` | 1.273 |
| 5 | [fit_model:167](../../../tools/motion_time_association_models.py#L167)<br>`r = float((x/np.linalg.norm(x)) @ (y/np.linalg.norm(y)))` | `r` | <details><summary>先預測，再展開</summary>0.7544</details> |
| 6 | fit_model:175<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `{'status': 'ESTIMATED', 'n_observations': 72, 'n_subjects': 6, 'outcome': 'accuracy', 'predictors': ['moving_speed_median'], 'family': 144, 'condition_adjusted': True, 'method': 'Subject fixed inte...`<br>[1] `        subject        task condition  ...  fitted  residual  leverage
0   synthetic_0  LargeFlick         B  ...   49.98    0.0125  0.145833
1   synthetic_0  LargeFlick         B  ...   50.00   -0...`<br>[2] `        subject        task condition  ...    Score  accuracy  hittcount
0   synthetic_0  LargeFlick         B  ...   999.25   49.9925        101
1   synthetic_0  LargeFlick         B  ...   998.00...`</details> |

#### case `stress_no_inference`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [fit_model:147](../../../tools/motion_time_association_models.py#L147)<br>`legacy_family = model['family']` | `legacy_family` | 8 |
| 2 | [fit_model:155](../../../tools/motion_time_association_models.py#L155)<br>`degrees = model['clusters_df']` | `degrees` | 5 |
| 3 | [fit_model:156](../../../tools/motion_time_association_models.py#L156)<br>`simultaneous = float(stats.t.ppf(1-.05/(2*family), degrees))` | `simultaneous` | <details><summary>先預測，再展開</summary>7.906</details> |
| 4 | [fit_model:164](../../../tools/motion_time_association_models.py#L164)<br>`denominator = float(np.linalg.norm(x)*np.linalg.norm(y))` | `denominator` | 127.3 |
| 5 | [fit_model:167](../../../tools/motion_time_association_models.py#L167)<br>`r = float((x/np.linalg.norm(x)) @ (y/np.linalg.norm(y)))` | `r` | <details><summary>先預測，再展開</summary>0.7544</details> |
| 6 | fit_model:175<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `{'status': 'ESTIMATED', 'n_observations': 72, 'n_subjects': 6, 'outcome': 'Score', 'predictors': ['moving_speed_median'], 'family': 96, 'condition_adjusted': True, 'method': 'Subject fixed intercep...`<br>[1] `        subject        task condition  ...  fitted  residual  leverage
0   synthetic_0  LargeFlick         B  ...   998.0      1.25  0.145833
1   synthetic_0  LargeFlick         B  ...  1000.0     ...`<br>[2] `        subject        task condition  ...    Score  accuracy  hittcount
0   synthetic_0  LargeFlick         B  ...   999.25   49.9925        101
1   synthetic_0  LargeFlick         B  ...   998.00...`</details> |

#### case `five_people`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [fit_model:147](../../../tools/motion_time_association_models.py#L147)<br>`legacy_family = model['family']` | `legacy_family` | 8 |
| 2 | fit_model:175<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `{'status': 'NOT_ESTIMABLE', 'n_observations': 60, 'n_subjects': 5, 'outcome': 'Score', 'predictors': ['moving_speed_median'], 'family': 96, 'condition_adjusted': True, 'method': 'Subject fixed inte...`<br>[1] `Empty DataFrame
Columns: []
Index: []`<br>[2] `        subject        task condition  ...   Score  accuracy  hittcount
0   synthetic_0  LargeFlick         B  ...   999.0     49.99        101
1   synthetic_0  LargeFlick         B  ...   998.0   ...`</details> |



## 4. 合成驗收與突變

```text
test_all_coefficients_use_new_family (test_motion_time_association_models.AssociationModelTests.test_all_coefficients_use_new_family) ... ok
test_explicit_none_retains_other_recordings_but_nan_rejected (test_motion_time_association_models.AssociationModelTests.test_explicit_none_retains_other_recordings_but_nan_rejected) ... ok
test_fixed_slots_endpoint_cohorts_empty_fit_and_audit (test_motion_time_association_models.AssociationModelTests.test_fixed_slots_endpoint_cohorts_empty_fit_and_audit) ... ok
test_malformed_long_rows_do_not_silently_change_cohorts (test_motion_time_association_models.AssociationModelTests.test_malformed_long_rows_do_not_silently_change_cohorts) ... ok
test_no_inference_anywhere_in_stress (test_motion_time_association_models.AssociationModelTests.test_no_inference_anywhere_in_stress) ... ok
test_stress_summary_preserves_cohort_change_and_no_inference (test_motion_time_association_models.AssociationModelTests.test_stress_summary_preserves_cohort_change_and_no_inference) ... ok
test_subject_gate_actual_included_ids_and_nulls (test_motion_time_association_models.AssociationModelTests.test_subject_gate_actual_included_ids_and_nulls) ... ok
test_synthetic_permutation_and_units (test_motion_time_association_models.AssociationModelTests.test_synthetic_permutation_and_units) ... ok
test_types_ranges_duplicates_and_task (test_motion_time_association_models.AssociationModelTests.test_types_ranges_duplicates_and_task) ... ok

----------------------------------------------------------------------
Ran 9 tests in 5.393s

OK
```

| mutant | repo assertions | repo errors | repo exit | independent assertions | independent errors | independent exit | assertion kill |
|---|---:|---:|---:|---:|---:|---:|---|
| M0 | 0 | 0 | 0 | 0 | 0 | 0 | False |
| legacy_family | 2 | 0 | 1 | 1 | 0 | 1 | True |
| raw_correlation | 0 | 0 | 0 | 1 | 0 | 1 | True |
| no_condition_adjustment | 0 | 0 | 0 | 1 | 0 | 1 | True |
| stress_leaks_inference | 1 | 0 | 1 | 0 | 0 | 0 | True |
| allow_nan | 2 | 0 | 1 | 0 | 0 | 0 | True |
| drop_subject_b_gate | 1 | 0 | 1 | 0 | 0 | 0 | True |
| no_CR1_correction | 0 | 0 | 0 | 1 | 0 | 1 | True |
| normal_instead_of_cluster_t | 0 | 0 | 0 | 1 | 0 | 1 | True |
| row_scores_not_subject_scores | 0 | 0 | 0 | 1 | 0 | 1 | True |
| common_uses_available | 2 | 0 | 1 | 0 | 0 | 0 | True |
| common_only_first_scenario | 1 | 0 | 1 | 0 | 0 | 0 | True |
| cohort_no_b_gate | 1 | 0 | 1 | 0 | 0 | 0 | True |

完整stdout/stderr在 [mutation_results.json](mutation_results.json)。初輪common-first-scenario在下游fit觸發ValueError，未算kill，保留 [mutation_round_01.json](mutation_round_01.json)；在同一測試fit前加入手列共同IDs斷言後全量重跑。沒有改production迎合突變。
獨立check來源為validation/checks.py與cohort_checks.py；implementer未讀scratch reference。mutation涉及舊helper時只改暫存副本。

## 5. 方法項與學習需求

| 決策 | 替代方案 | 合成影響輸出 | 依賴概念 | researcher judge | 判定 |
|---|---|---|---|---|---|
| 人內FE與條件調整 | pooled／省條件 | impact_synthetic.json condition_adjustment；raw-r及no-adjust mutants | within/conditioning | null | PROVISIONAL |
| CR1與t(G−1)，至少六人 | 無CR1／normal／五人 | CR1、normal、row-score mutants；impact few_clusters | small-cluster inference | null | PROVISIONAL |
| 96／144固定家族 | 舊8／12或縮家族 | impact multiplicity；legacy-family mutant | multiplicity | null | PROVISIONAL |
| metric×endpoint各自common及available | 跨metric合裁／單T | impact common_vs_available；cohort faults | missingness/cohort | null | PROVISIONAL |
| threshold/rules/markers/filter僅探索 | 物理狀態或因果解讀 | 此單元沒有外部真值；stress不得輸出推論 | measurement validity | null | PROVISIONAL |

影響數值全部由 [impact.py](impact.py) 產生於 [impact_synthetic.json](impact_synthetic.json)，標示人工假設輸入；沒有研究通過閾值。
學習需求留本專案：within/conditioning、small-cluster inference、multiplicity、missingness/cohort、measurement validity。需要研究者判斷適切性；不更新KB或理解狀態。

## 6. 範圍與限制

保留原不可估、缺端點、None median、B與非B個人門檻、完整6480 slots及名單。NaN/inf、字串、bool、重複與跨設定衝突拒絕；None先嚴格驗證再轉內部numeric dtype。
trace覆蓋primitive四路；完整cohort迴圈以手列集合檢核，未宣稱逐錄製全管線line trace。原kernel的近零／collinearity gate及CR1小群聚近似保持既有限制。
沒有未調整、LOSO或instrument真實子模型；adjust=False只供合成混雜判準。沒有時間三段關聯、B contrasts、M2或原主分析。
實際研究資料使用前仍須root來源preflight、code/config版本freeze及獨立重算；本證據沒有真實數字或IDs。

## 7. 版本

```json
{
  "tools/motion_time_association_models.py": "01e3c57d342b555d2d2e09c833e6aa4e1ec4d0da90a9f3e70fdd8665bd83660d",
  "tools/performance_motion.py": "939ea4578dcaa19bf55d44c915340092949cff694c890020790496827b07d613",
  "tools/angle_emg_score.py": "e794ae5b7aa5c34b2c1d2cf019af7d3b10454f2f2855d2912ce187a401107d15",
  "tests/test_motion_time_association_models.py": "3574262f1fc54c8c365709836536f034edfd31918f18900b759395263ea55ac5",
  "verification/motion_time_association/SPEC.md": "8b2966898ac75b8cd82fa485b4f1628c69463195f91449ee794cf732b349f05d",
  "verification/motion_time_association/analysis_config.json": "2454c1420f6dde12dcd7b7f1c208e2a868549109af774b8d86f5c779f994d011"
}
```

## 8. 研究者判定

| 項目 | researcher judge | 決定 |
|---|---|---|
| 方法適切性與最終保留 | | |
