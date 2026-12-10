# 分段與規則診斷 · 工程檢核

> 證據：evidence_02/MUTATIONS.json；source SHA256 `db9cf479ddf008b08ea784270281e59975124f732056ea5df82472d65353c0de`。全部資料純合成。

## 1. 三層判定

工程層PASS：checks 16 tests、repo wrapper 16 tests，兩者failures/errors/exit均0；16種突變全被assertion攔截且errors=0。
wrapper引用同一checks，不是第二套獨立oracle。真實參考未在本單元評估，方法PROVISIONAL，status.judge留白。
事前scratch參考只涵蓋stage／compare手算契約：M0 6 tests；8種突變被assertion攔截。

## 2. 訊號與單位

| 量 | 單位／範圍 |
|---|---|
| speed | mm/s，有限非負 |
| fs／offset | 原生Hz／零起原始速度區間索引 |
| exposure | len(speed)/fs秒 |
| delta | 同錄製設定B−A，不是物理誤差 |

## 3. 執行追蹤

#### case `merge_before_remove`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [stage_masks:84](../../../tools/motion_time_robustness_masks.py#L84)<br>`raw = s > threshold` | `raw` | `(22)`<br>[True, True, True, True, True, True, True, True, True, False, False, False, False, True, True, True, True, True, True, True, True, True] |
| 2 | [stage_masks:85](../../../tools/motion_time_robustness_masks.py#L85)<br>`after_gap = raw.copy()` | `after_gap` | `(22)`<br>[True, True, True, True, True, True, True, True, True, False, False, False, False, True, True, True, True, True, True, True, True, True] |
| 3 | [stage_masks:88](../../../tools/motion_time_robustness_masks.py#L88)<br>`after_gap[a:b] = True` | `after_gap` | `(22)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True] |
| 4 | [stage_masks:89](../../../tools/motion_time_robustness_masks.py#L89)<br>`final = after_gap.copy()` | `final` | `(22)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True] |
| 5 | [stage_masks:98](../../../tools/motion_time_robustness_masks.py#L98)<br>`counts = dict(added_by_gap=int(added.sum()), removed_after_minimum=int(removed.sum()),` | `counts` | <details><summary>先預測，再展開</summary>`added_by_gap`: 4<br>`removed_after_minimum`: 0<br>`added_then_removed`: 0<br>`net_low_count_delta`: -4</details> |
| 6 | stage_masks:101<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`masks`: `raw`: `(22)`<br>[True, True, True, True, True, True, True, True, True, False, False, False, False, True, True, True, True, True, True, True, True, True]<br>`after_gap`: `(22)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]<br>`final`: `(22)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]<br>`change_masks`: `added_by_gap`: `(22)`<br>[False, False, False, False, False, False, False, False, False, True, True, True, True, False, False, False, False, False, False, False, False, False]<br>`removed_after_minimum`: `(22)`<br>[False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False]<br>`added_then_removed`: `(22)`<br>[False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False]<br>`stages`: [0] `stage`: `RAW_THRESHOLD`<br>`low_speed_fraction`: 0.1818<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`exposure_s`: 0.22<br>`moving_intervals`: 18<br>`low_speed_intervals`: 4<br>`segments`: `[{'state': 'moving', 'raw_interval': [13, 22], 'time_interval_s': [0.13, 0.22], 'duration_s': 0.09, 'censored': True}, {'state': 'low_speed', 'raw_interval': [22, 26], 'time_interval_s': [0.22, 0.2...`<br>[1] `stage`: `AFTER_GAP_MERGE`<br>`low_speed_fraction`: 0<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`exposure_s`: 0.22<br>`moving_intervals`: 22<br>`low_speed_intervals`: 0<br>`segments`: `[{'state': 'moving', 'raw_interval': [13, 35], 'time_interval_s': [0.13, 0.35], 'duration_s': 0.22, 'censored': True}]`<br>[2] `stage`: `FINAL_AFTER_MINIMUM`<br>`low_speed_fraction`: 0<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`exposure_s`: 0.22<br>`moving_intervals`: 22<br>`low_speed_intervals`: 0<br>`segments`: `[{'state': 'moving', 'raw_interval': [13, 35], 'time_interval_s': [0.13, 0.35], 'duration_s': 0.22, 'censored': True}]`<br>`counts`: `added_by_gap`: 4<br>`removed_after_minimum`: 0<br>`added_then_removed`: 0<br>`net_low_count_delta`: -4<br>`fs`: 100<br>`offset`: 13<br>`interval_count`: 22<br>`raw_interval`: [13, 35]<br>`threshold_mm_s`: 5<br>`minimum_move_s`: 0.1<br>`merge_low_gap_s`: 0.05<br>`method_status`: `PROVISIONAL`</details> |

#### case `same_low_fraction_different_intervals`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [compare_masks:112](../../../tools/motion_time_robustness_masks.py#L112)<br>`disagreement = int(np.count_nonzero(a != b))` | `disagreement` | <details><summary>先預測，再展開</summary>2</details> |
| 2 | [compare_masks:113](../../../tools/motion_time_robustness_masks.py#L113)<br>`states = {}` | `states` |  |
| 3 | [compare_masks:118](../../../tools/motion_time_robustness_masks.py#L118)<br>`states[name] = dict(a_intervals=int(sa.sum()), b_intervals=int(sb.sum()),` | `states` | `moving`: `a_intervals`: 2<br>`b_intervals`: 2<br>`intersection_intervals`: 1<br>`union_intervals`: 3<br>`intersection_s`: 0.01<br>`union_s`: 0.03<br>`jaccard`: 0.3333<br>`status`: `COMPUTED` |
| 4 | [compare_masks:118](../../../tools/motion_time_robustness_masks.py#L118)<br>`states[name] = dict(a_intervals=int(sa.sum()), b_intervals=int(sb.sum()),` | `states` | `moving`: `a_intervals`: 2<br>`b_intervals`: 2<br>`intersection_intervals`: 1<br>`union_intervals`: 3<br>`intersection_s`: 0.01<br>`union_s`: 0.03<br>`jaccard`: 0.3333<br>`status`: `COMPUTED`<br>`low_speed`: `a_intervals`: 2<br>`b_intervals`: 2<br>`intersection_intervals`: 1<br>`union_intervals`: 3<br>`intersection_s`: 0.01<br>`union_s`: 0.03<br>`jaccard`: 0.3333<br>`status`: `COMPUTED` |
| 5 | compare_masks:126<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`interval_count`: 4<br>`raw_interval`: [17, 21]<br>`exposure_s`: 0.04<br>`disagreement_intervals`: 2<br>`disagreement_s`: 0.02<br>`disagreement_fraction`: 0.5<br>`states`: `moving`: `a_intervals`: 2<br>`b_intervals`: 2<br>`intersection_intervals`: 1<br>`union_intervals`: 3<br>`intersection_s`: 0.01<br>`union_s`: 0.03<br>`jaccard`: 0.3333<br>`status`: `COMPUTED`<br>`low_speed`: `a_intervals`: 2<br>`b_intervals`: 2<br>`intersection_intervals`: 1<br>`union_intervals`: 3<br>`intersection_s`: 0.01<br>`union_s`: 0.03<br>`jaccard`: 0.3333<br>`status`: `COMPUTED`<br>`degeneracy`: `a`: `MIXED`<br>`b`: `MIXED`<br>`low_speed_fraction_a`: 0.5<br>`low_speed_fraction_b`: 0.5<br>`low_speed_fraction_delta`: 0<br>`comparison_direction`: `B_MINUS_A`<br>`comparison_kind`: `WITHIN_RECORDING_SETTING_DIFFERENCE_NOT_ACCURACY`</details> |


## 4. 突變與獨立核對

oracle為Python逐元素兩步掃描、statistics中位數及朴素全區間配對圖；舊production僅作額外回歸。錯誤包含順序、等號、分母、offset、空集合、split及邊界delta。

| 突變 | checks assertions | errors | exit | repo assertions | errors | exit | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| M0 | 0 | 0 | 0 | 0 | 0 | 0 | baseline |
| threshold_equality | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| reversed_passes | 3 | 0 | 1 | 3 | 0 | 1 | assertion_killed |
| minimum_equality | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| gap_equality | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| denominator | 4 | 0 | 1 | 4 | 0 | 1 | assertion_killed |
| offset | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| jaccard_union | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| empty_jaccard | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| median_to_mean | 3 | 0 | 1 | 3 | 0 | 1 | assertion_killed |
| merge_edge_gaps | 3 | 0 | 1 | 3 | 0 | 1 | assertion_killed |
| split_hard_label | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| boundary_sign | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| duration_sign | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |
| graph_counts | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| drop_overlap_edges | 2 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| exposure | 3 | 0 | 1 | 3 | 0 | 1 | assertion_killed |

## 5. 方法項及影響（未核可）

| 決策 | 替代方案 | 影響實測 | 概念／judge | 判定 |
|---|---|---|---|---|
| 固定六T／兩步規則 | 完整固定秒數網格 | impact.json | 操作門檻可識別性／未取得 | PROVISIONAL |
| 正重疊圖保留split／merge | 強配唯一邊界 | graph checks／mutations | 內部一致性與外部有效性／待建立 | PROVISIONAL |
| 空聯集null及censored | 填1／忽略窗截斷 | checks／mutations | 時間分母與邊界／null | PROVISIONAL |

學習需求留本單元：操作定義、空狀態、窗截斷及設定差異的解讀；本證據不提供研究有效性容忍度，不讀Score或提升研究者學習狀態。

## 6. 合成成本檢查

下列是任意交替mask，僅檢查計算成本，不是研究門檻：

| intervals | components | edges | elapsed_s |
|---:|---:|---:|---:|
| 1000 | 1167 | 500 | 0.010622199999488657 |
| 10000 | 11667 | 5000 | 0.10391299999992043 |

## 7. 研究者判定

| 方法項 | 判定 | 日期 |
|---|---|---|
| 全部暫定方法 | | |
