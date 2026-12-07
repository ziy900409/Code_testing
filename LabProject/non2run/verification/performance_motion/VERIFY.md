# performance_motion · 實作檢核

## 1. 結論

實作層：合成已知答案與獨立 oracle 通過；方法層：PROVISIONAL，沒有代研究者核可。
依據為 [M0／突變原始紀錄](../performance_motion/evidence_02/CHECKS.json)；失敗的第一輪驗收保留在 evidence_01，不改寫。
M0 repo=28項、assertion=0、errors=0；每種突變都由 repo assertion 及受控 checks FAIL 揭露。
omit_centering 另有舊／新測試的 errors，分欄記錄，不把例外當 kill；獨立 checks 先驗模型狀態，沒有以 crash 冒充成功。

## 2. 單元與規格

heading：四點原生座標→mm²；對比：每人條件平均→B−C原單位；一致性：逐試次成績→sample SD；模型：同一有效集合→FE／CR1。
定義、單位、界限、容差及方法項見本單元規格，總入口見 [ANALYSIS_SPEC](../performance_motion/ANALYSIS_SPEC.md)。

## 3. 執行追蹤

#### case `trial_summary`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [repeatability:17](../../tools/performance_repeatability.py#L17)<br>`values = valid[endpoint].tolist() if available else []` | `values` | [10, 20, 30] |
| 2 | [repeatability:18](../../tools/performance_repeatability.py#L18)<br>`n = len(values)` | `n` | <details><summary>先預測，再展開</summary>3</details> |
| 3 | [repeatability:19](../../tools/performance_repeatability.py#L19)<br>`expected = expected_trials[task]` | `expected` | 3 |
| 4 | [repeatability:20](../../tools/performance_repeatability.py#L20)<br>`status = ('NOT_ESTIMABLE_NO_REPEATS' if task == 'GridShot' else` | `status` | `DESCRIPTIVE_ONLY` |
| 5 | [repeatability:17](../../tools/performance_repeatability.py#L17)<br>`values = valid[endpoint].tolist() if available else []` | `values` | [20] |
| 6 | [repeatability:18](../../tools/performance_repeatability.py#L18)<br>`n = len(values)` | `n` | <details><summary>先預測，再展開</summary>1</details> |
| 7 | [repeatability:20](../../tools/performance_repeatability.py#L20)<br>`status = ('NOT_ESTIMABLE_NO_REPEATS' if task == 'GridShot' else` | `status` | `NOT_ESTIMABLE_SINGLE_TRIAL` |
| 8 | repeatability:34<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`     subject  ...                                       order_status
0  synthetic  ...  CAPTURE_LABEL_IS_NOT_CONFIRMED_CHRONOLOGICAL_O...
1  synthetic  ...  CAPTURE_LABEL_IS_NOT_CONFIRMED_CHRONOLOG...`</details> |

#### case `paired_difference`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | condition_cells:59<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`     subject condition  value  n_trials trials
0  synthetic         B   20.0         3  1\|2\|3
1  synthetic         I   20.0         1      1`</details> |
| 2 | [paired_contrast:73](../../tools/performance_motion.py#L73)<br>`n = len(pairs)` | `n` | <details><summary>先預測，再展開</summary>1</details> |
| 3 | paired_contrast:81<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `status`: `DESCRIPTIVE_ONLY`<br>`comparator`: `I`<br>`direction`: `B-C`<br>`n_pairs`: 1<br>`family`: 9<br>`df`: 0<br>`noninferiority_status`: `NOT_ASSESSED_NO_MARGIN`<br>`mean_difference`: 0<br>`median_difference`: 0<br>`reason`: `FEWER_THAN_SIX_PAIRS`<br>[1] `     subject  value_B  n_trials_B  ... n_trials_C  trials_C  difference
0  synthetic     20.0           3  ...          1         1         0.0

[1 rows x 8 columns]`</details> |

#### case `full_20_second_indices`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [heading_window:28](../../tools/heading_duration.py#L28)<br>`def heading_window(points, residuals, fs, start_1based, seconds):` | `seconds` | 20 |
| 2 | [heading_window:36](../../tools/heading_duration.py#L36)<br>`lo, hi = interval(SampleAxis(fs, len(p)), start/fs, start/fs + seconds)` | `lo` | <details><summary>先預測，再展開</summary>0</details> |
| 3 | [heading_window:36](../../tools/heading_duration.py#L36)<br>`lo, hi = interval(SampleAxis(fs, len(p)), start/fs, start/fs + seconds)` | `hi` | <details><summary>先預測，再展開</summary>1000</details> |
| 4 | heading_window:42<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`raw`: `(1000×4×3)` range [1, 1]<br>`residuals`: `(1000×4)` range [0, 0]<br>`raw_indices`: [0, 1000]<br>`times`: `(1000)` range [0, 19.98]<br>`fs`: 50<br>`seconds`: 20</details> |



## 4. 已執行 checks

```text
PASS independent_CR1 max_covariance_error=6.380669041117508e-14
PASS centered_FE slope_error=2.020605904817785e-14
```

| 突變 | repo assertion | repo errors | checks FAIL | checks errors | assertion揭露 |
|---|---:|---:|---:|---:|---|
| yaw_sign | 2 | 0 | 1 | 0 | True |
| short_150_window | 2 | 0 | 1 | 0 | True |
| length_not_squared | 1 | 0 | 1 | 0 | True |
| reverse_contrast | 2 | 0 | 1 | 0 | True |
| condition_sum | 1 | 0 | 1 | 0 | True |
| wrong_repeat_ddof | 2 | 0 | 1 | 0 | True |
| single_trial_zero | 3 | 0 | 1 | 0 | True |
| omit_centering | 3 | 2 | 1 | 0 | True |
| omit_CR1_correction | 3 | 0 | 1 | 0 | True |

## 5. 方法項與影響

| 決策 | 替代方案 | 合成影響實測 | 依賴概念 | status.judge | 判定 |
|---|---|---|---|---|---|
| 移除水平yaw | 全域XY | IMPACT.json heading_area / global_xy_area | 座標與估計對象 | 未建立 | 暫定 |
| 面積係數5.99 | 6 | IMPACT.json area_factor_5_99 / area_factor_6 | covariance橢圓 | 未建立 | 暫定 |
| 跨試次ddof=1 | ddof=0 | IMPACT.json score_repeat_sd_ddof1 / mistaken_ddof0 | 樣本SD | 未建立 | 暫定 |
| 受試者等權 | 按錄製加權 | IMPACT.json subject_equal_mean_difference / mistaken_recording_weighted_difference | 配對估計對象 | 未建立 | 暫定 |

影響數值只在 [IMPACT.json](../performance_motion/IMPACT.json)，由 impact.py 執行；為假設的合成軌跡，不是實測人體合理範圍。[執行驗證 checks.py]

## 6. 學習需求與研究者判定

yaw不代表完整3D姿態、時間SD與跨試次SD不同、群聚CR1的小樣本近似、不劣性margin須有獨立依據。只留本專案，不寫其他KB、不提升judge。

| 項目 | 研究者判定 |
|---|---|
| 方法適用性 | |
| 研究假設 | |
