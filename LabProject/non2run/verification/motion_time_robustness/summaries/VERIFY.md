# 錄製層級穩健性彙整 · 工程檢核

> evidence_02；source SHA256 `bcbe4232e44ec9d2eccb1e30e7c391f60ab4b5f40392867f406705158c440bd4`。原證據保留；最新trace為TRACE_02.md，valid-input trace差異見TRACE_DIFF.md。

## 1. 判定

工程PASS：checks=11、相關repo測試=11；兩欄共享驗收案例，不是兩套獨立測試。
突變19項全部由assertion攔截；errors分列於下表。方法PROVISIONAL，status.judge留白，不讀Score或計p／ICC。
事前參考僅驗近門檻、原生時間／offset及簡單SD等4種錯誤，M0為3個契約tests；不宣稱整條管線的獨立參考實作。

## 2. 實作層

比例／時間、分組／集合、單次／無值、排序翻轉／ties／None、global mask切片、空bin、原生fs及非零offset均由checks.py執行。statistics SD／mean及手列集合為獨立判準。
source field採allowlist，不迭代Score；case有Score存取陷阱。Complex／bool速度及不合法fs拒絕，避免靜默投影為實數。

| 突變 | checks assertions | checks errors | checks exit | repo assertions | repo errors | repo exit | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| M0 | 0 | 0 | 0 | 0 | 0 | 0 | baseline |
| open_band | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| near_denominator | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| equal_threshold | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| sd_ddof | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| single_sd_zero | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| mean_to_median | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| common_ids_reporting | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| missing_value_zero | 3 | 0 | 1 | 3 | 0 | 1 | assertion_killed |
| omit_condition | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| pairs_independent | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| pair_count_as_n | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| hide_reversal | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| missing_as_tie | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| ignore_global_mask | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| ceil_bins | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| offset | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| low_time_fs | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| bin_median_mean | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| empty_bin_zero | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |

## 3. 執行追蹤（render原文）

#### case `closed_band`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [near_threshold:92](../../../tools/motion_time_robustness_summaries.py#L92)<br>`rows = [];n = len(s)` | `n` | 4 |
| 2 | [near_threshold:95](../../../tools/motion_time_robustness_summaries.py#L95)<br>`lower = threshold*(1-width);upper = threshold*(1+width)` | `lower` | 4 |
| 3 | [near_threshold:95](../../../tools/motion_time_robustness_summaries.py#L95)<br>`lower = threshold*(1-width);upper = threshold*(1+width)` | `upper` | 6 |
| 4 | [near_threshold:96](../../../tools/motion_time_robustness_summaries.py#L96)<br>`count = int(np.count_nonzero((s >= lower) & (s <= upper)))` | `count` | <details><summary>先預測，再展開</summary>3</details> |
| 5 | near_threshold:105<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `threshold_mm_s`: 5<br>`relative_half_width`: 0.2<br>`lower_mm_s`: 4<br>`upper_mm_s`: 6<br>`intervals`: 4<br>`near_intervals`: 3<br>`equal_threshold_intervals`: 1<br>`near_fraction`: 0.75<br>`near_time_s`: 0.03<br>`equal_threshold_time_s`: 0.01<br>`exposure_s`: 0.04<br>`status`: `COMPUTED_PROVISIONAL`<br>`basis`: `ASSUMED_DIAGNOSTIC_BAND_NOT_MEASUREMENT_UNCERTAINTY`</details> |

#### case `global_mask_three_bins`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [time_bins:208](../../../tools/motion_time_robustness_summaries.py#L208)<br>`n = len(s);result = []` | `n` | 10 |
| 2 | [time_bins:210](../../../tools/motion_time_robustness_summaries.py#L210)<br>`a = k*n//num_bins;b = (k+1)*n//num_bins` | `a` | <details><summary>先預測，再展開</summary>0</details> |
| 3 | [time_bins:210](../../../tools/motion_time_robustness_summaries.py#L210)<br>`a = k*n//num_bins;b = (k+1)*n//num_bins` | `b` | <details><summary>先預測，再展開</summary>3</details> |
| 4 | [time_bins:211](../../../tools/motion_time_robustness_summaries.py#L211)<br>`local = mask[a:b];count = b-a;moving = int(local.sum());low = count-moving` | `count` | <details><summary>先預測，再展開</summary>3</details> |
| 5 | [time_bins:212](../../../tools/motion_time_robustness_summaries.py#L212)<br>`selected = s[a:b][local]` | `selected` | `(1)`<br>[10] |
| 6 | [time_bins:210](../../../tools/motion_time_robustness_summaries.py#L210)<br>`a = k*n//num_bins;b = (k+1)*n//num_bins` | `a` | <details><summary>先預測，再展開</summary>3</details> |
| 7 | [time_bins:210](../../../tools/motion_time_robustness_summaries.py#L210)<br>`a = k*n//num_bins;b = (k+1)*n//num_bins` | `b` | <details><summary>先預測，再展開</summary>6</details> |
| 8 | [time_bins:210](../../../tools/motion_time_robustness_summaries.py#L210)<br>`a = k*n//num_bins;b = (k+1)*n//num_bins` | `a` | <details><summary>先預測，再展開</summary>6</details> |
| 9 | [time_bins:210](../../../tools/motion_time_robustness_summaries.py#L210)<br>`a = k*n//num_bins;b = (k+1)*n//num_bins` | `b` | <details><summary>先預測，再展開</summary>10</details> |
| 10 | [time_bins:211](../../../tools/motion_time_robustness_summaries.py#L211)<br>`local = mask[a:b];count = b-a;moving = int(local.sum());low = count-moving` | `count` | <details><summary>先預測，再展開</summary>4</details> |
| 11 | [time_bins:212](../../../tools/motion_time_robustness_summaries.py#L212)<br>`selected = s[a:b][local]` | `selected` | `(4)`<br>[10, 10, 10, 10] |
| 12 | time_bins:229<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `bin_index`: 0<br>`raw_interval`: [13, 16]<br>`time_interval_s`: [0.13, 0.16]<br>`intervals`: 3<br>`exposure_s`: 0.03<br>`low_time_s`: 0.02<br>`moving_time_s`: 0.01<br>`moving_intervals`: 1<br>`low_speed_intervals`: 2<br>`low_speed_fraction`: 0.6667<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`status`: `COMPUTED_PROVISIONAL`<br>`left_censored`: True<br>`right_censored`: True<br>`continues_from_previous_bin`: False<br>`continues_into_next_bin`: True<br>`start_state`: `low_speed`<br>`end_state`: `moving`<br>`segmentation_policy`: `GLOBAL_MASK_SLICE_NO_RESEGMENTATION`<br>`method_status`: `PROVISIONAL`<br>[1] `bin_index`: 1<br>`raw_interval`: [16, 19]<br>`time_interval_s`: [0.16, 0.19]<br>`intervals`: 3<br>`exposure_s`: 0.03<br>`low_time_s`: 0.02<br>`moving_time_s`: 0.01<br>`moving_intervals`: 1<br>`low_speed_intervals`: 2<br>`low_speed_fraction`: 0.6667<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`status`: `COMPUTED_PROVISIONAL`<br>`left_censored`: True<br>`right_censored`: True<br>`continues_from_previous_bin`: True<br>`continues_into_next_bin`: False<br>`start_state`: `moving`<br>`end_state`: `low_speed`<br>`segmentation_policy`: `GLOBAL_MASK_SLICE_NO_RESEGMENTATION`<br>`method_status`: `PROVISIONAL`<br>[2] `bin_index`: 2<br>`raw_interval`: [19, 23]<br>`time_interval_s`: [0.19, 0.23]<br>`intervals`: 4<br>`exposure_s`: 0.04<br>`low_time_s`: 0<br>`moving_time_s`: 0.04<br>`moving_intervals`: 4<br>`low_speed_intervals`: 0<br>`low_speed_fraction`: 0<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`status`: `COMPUTED_PROVISIONAL`<br>`left_censored`: True<br>`right_censored`: True<br>`continues_from_previous_bin`: False<br>`continues_into_next_bin`: False<br>`start_state`: `moving`<br>`end_state`: `moving`<br>`segmentation_policy`: `GLOBAL_MASK_SLICE_NO_RESEGMENTATION`<br>`method_status`: `PROVISIONAL`</details> |


## 4. 方法項及影響（純合成）

| 決策 | 替代方案 | 影響實測 | 依賴概念 | judge | 判定 |
|---|---|---|---|---|---|
| 固定閉帶 | 其他固定帶寬 | IMPACT.json的near_band_sweep | 內部穩健性與有效性 | 未取得 | 暫定 |
| all-T common集合 | 當T available | IMPACT.json的available_vs_common | 可估集合與選擇 | 未取得 | 暫定 |
| 等權sample SD | 以配對當n或ddof0 | MUTATIONS及statistics oracle | 重複性與變異 | 未取得 | 暫定 |
| global mask切窗 | 小窗重新分類 | IMPACT.json兩組bin | 時間分母與片段規則 | 未取得 | 暫定 |

上述影響是人工速度／缺值控制，不是真實追蹤誤差或缺失率。研究誤差容忍度未定，不能由工程PASS提升方法。

## 5. 學習需求與研究者判定

可估集合、重複錄製變異與外部有效性、固定global mask切窗的用途需要研究者判斷；需求留本單元，KB閱讀狀態不更新。

| 方法項 | 研究者判定 | 日期 |
|---|---|---|
| 全部暫定方法 | | |
