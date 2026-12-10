# 標記與濾波診斷 · 工程檢核

> production SHA256 `e4a4c320961145499fccc535de539fccfcf2b80640803aaf146bdfd25562ed4a`；函式subset_speed／filter_branches；依賴概念judge均null。

## 1. 三層判定

工程PASS；本單元沒有實驗參考資料；方法PROVISIONAL。status.judge不由代理填寫。
當前M0：checks=12、repository=12、failures=0、errors=0、exit=0。突變17種皆有兩欄assertion攔截、errors=0。
事前鑑別僅SpecAnswers：8種scratch突變，原參考實作未保存；不聲稱整條管線的獨立參考。
repository包裝引用同一驗收案例；數值獨立性來自BA濾波、解析平移／旋轉及純量索引／曝光。

## 2. 符號

| 符號 | 變數 | shape | 單位 | 意義 |
|---|---|---|---|---|
| P | points | N×3×3 | 來源長度 | 三主標記XYZ |
| C | centroid_xy_mm | W×2 | mm | 指定subset的等權XY質心 |
| v | speed | W−1 | mm/s | 原生前向速度區間 |
| D | exposure_s | scalar | s | (W−1)/fs |

## 3. 執行追蹤

#### case `translation_full`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [subset_speed:58](../../../tools/motion_time_robustness_signals.py#L58)<br>`def subset_speed(points, residuals, fs, lo, hi, length_to_mm, config, subset=(0, 1, 2)):` | `fs` | 100 |
| 2 | [subset_speed:58](../../../tools/motion_time_robustness_signals.py#L58)<br>`def subset_speed(points, residuals, fs, lo, hi, length_to_mm, config, subset=(0, 1, 2)):` | `lo` | 13 |
| 3 | [subset_speed:58](../../../tools/motion_time_robustness_signals.py#L58)<br>`def subset_speed(points, residuals, fs, lo, hi, length_to_mm, config, subset=(0, 1, 2)):` | `hi` | 413 |
| 4 | [subset_speed:66](../../../tools/motion_time_robustness_signals.py#L66)<br>`raw, fs, lo, hi, length_to_mm = _source_window(points, residuals, fs, lo, hi, length_to_mm)` | `fs` | 100 |
| 5 | [subset_speed:68](../../../tools/motion_time_robustness_signals.py#L68)<br>`indices = tuple(subset)` | `indices` | [0, 1, 2] |
| 6 | [subset_speed:84](../../../tools/motion_time_robustness_signals.py#L84)<br>`xy = filtered[:, :, :2].mean(axis=1)` | `xy` | <details><summary>先預測，再展開</summary>`(400×2)` range [7.187, 23.15]</details> |
| 7 | [subset_speed:87](../../../tools/motion_time_robustness_signals.py#L87)<br>`speed = np.linalg.norm(np.diff(xy, axis=0), axis=1)*fs` | `speed` | <details><summary>先預測，再展開</summary>`(399)` range [4.983, 5.001]</details> |
| 8 | subset_speed:90<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`status`: `COMPUTED_PROVISIONAL`<br>`speed`: `(399)` range [4.983, 5.001]<br>`centroid_xy_mm`: `(400×2)` range [7.187, 23.15]<br>`filtered_mm`: `(400×3×3)` range [0, 42.36]<br>`raw_indices`: [13, 413]<br>`interval_indices`: [13, 412]<br>`fs`: 100<br>`exposure_s`: 3.99<br>`source_unit_scale_to_mm`: 1<br>`unsampled_tail_s`: 0.01<br>`coverage_fraction`: 0.9975<br>`marker_subset_indices`: [0, 1, 2]<br>`filter_sos`: `(1×6)`<br>[0.09723, 0.1945, 0.09723, 1, -0.9453, 0.3342]<br>`filter_config`: `order`: 2<br>`cutoff_hz`: 12.47<br>`padtype`: `odd`<br>`padlen`: 9<br>`processing`: `ONE_COORDINATE_FILTER_APPLICATION`</details> |

#### case `rotation_pair`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [subset_speed:58](../../../tools/motion_time_robustness_signals.py#L58)<br>`def subset_speed(points, residuals, fs, lo, hi, length_to_mm, config, subset=(0, 1, 2)):` | `fs` | 100 |
| 2 | [subset_speed:58](../../../tools/motion_time_robustness_signals.py#L58)<br>`def subset_speed(points, residuals, fs, lo, hi, length_to_mm, config, subset=(0, 1, 2)):` | `lo` | 13 |
| 3 | [subset_speed:58](../../../tools/motion_time_robustness_signals.py#L58)<br>`def subset_speed(points, residuals, fs, lo, hi, length_to_mm, config, subset=(0, 1, 2)):` | `hi` | 413 |
| 4 | [subset_speed:66](../../../tools/motion_time_robustness_signals.py#L66)<br>`raw, fs, lo, hi, length_to_mm = _source_window(points, residuals, fs, lo, hi, length_to_mm)` | `fs` | 100 |
| 5 | [subset_speed:68](../../../tools/motion_time_robustness_signals.py#L68)<br>`indices = tuple(subset)` | `indices` | [0, 1] |
| 6 | [subset_speed:86](../../../tools/motion_time_robustness_signals.py#L86)<br>`xy = filtered[:, indices, :2].mean(axis=1)` | `xy` | <details><summary>先預測，再展開</summary>`(400×2)` range [-1, 1]</details> |
| 7 | [subset_speed:87](../../../tools/motion_time_robustness_signals.py#L87)<br>`speed = np.linalg.norm(np.diff(xy, axis=0), axis=1)*fs` | `speed` | <details><summary>先預測，再展開</summary>`(399)` range [1.993, 2]</details> |
| 8 | subset_speed:90<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`status`: `COMPUTED_PROVISIONAL`<br>`speed`: `(399)` range [1.993, 2]<br>`centroid_xy_mm`: `(400×2)` range [-1, 1]<br>`filtered_mm`: `(400×3×3)` range [-2, 2]<br>`raw_indices`: [13, 413]<br>`interval_indices`: [13, 412]<br>`fs`: 100<br>`exposure_s`: 3.99<br>`source_unit_scale_to_mm`: 1<br>`unsampled_tail_s`: 0.01<br>`coverage_fraction`: 0.9975<br>`marker_subset_indices`: [0, 1]<br>`filter_sos`: `(1×6)`<br>[0.09723, 0.1945, 0.09723, 1, -0.9453, 0.3342]<br>`filter_config`: `order`: 2<br>`cutoff_hz`: 12.47<br>`padtype`: `odd`<br>`padlen`: 9<br>`processing`: `ONE_COORDINATE_FILTER_APPLICATION`</details> |


## 4. 獨立核對與突變

五個合成原生fs、六branch的BA oracle共30列，最大速度差=5.291322935363496e-12 mm/s。
三點原20／150秒窗與既有marker_speed的speed、centroid、filtered及SOS逐值相同；兩點分支仍要求三主標記整窗有效。
首輪branch_identity突變的另一測試發生KeyError，保留evidence_01且不算kill；新測試先assert id集合再取值，重新執行M0及該突變。其餘結果在相同production bytes、未刪除原斷言的條件下明示重用，詳evidence_02。

| 突變 | checks assertions | checks errors | checks exit | repo assertions | repo errors | repo exit | 來源 |
|---|---:|---:|---:|---:|---:|---:|---|
| M0 | 0 | 0 | 0 | 0 | 0 | 0 | REEXECUTED_WITH_ASSERTION_BEFORE_LOOKUP |
| unit_scale | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| centroid_sum | 4 | 0 | 1 | 4 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| z_as_horizontal | 4 | 0 | 1 | 4 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| fs_division | 4 | 0 | 1 | 4 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| interval_origin | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| exposure | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| pair_ignored | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| residual_gate | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| duplicate_subset | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| single_point_window | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| force_odd_padding | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| double_filter | 3 | 0 | 1 | 3 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| adapt_nyquist | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| adapt_length | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| numeric_failure_hidden | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |
| branch_identity | 2 | 0 | 1 | 2 | 0 | 1 | REEXECUTED_WITH_ASSERTION_BEFORE_LOOKUP |
| output_finite_gate | 1 | 0 | 1 | 1 | 0 | 1 | REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS |

## 5. 方法項及影響

| 決策 | 替代方案 | 影響實測 | 依賴概念 | status.judge | 判定 |
|---|---|---|---|---|---|
| 三點等權XY質心 | 固定三個兩點對照 | impact_01.json | rigid-body-cluster-tracking | null | 暫定 |
| 二階原濾波 | 六個固定壓力分支 | impact_01.json／native_oracle_01.json | residual-analysis-cutoff | null | 暫定 |
| 前向速度與D | 其他微分／分母須新規格 | checks.py／trace | numerical-differentiation-noise | null | 暫定 |

純合成impact共220列。中心旋轉的三點質心最大速度上界=1.745637177781423e-13 mm/s；M1/M2兩點中位速度範圍=[1.999866344128103,1.999993844736159] mm/s。此差異是已知幾何構造，不能全當追蹤噪聲。
雜訊σ與正弦振幅／頻率均為假設，不是實測誤差界；不依impact選最穩定標記或濾波分支。

## 6. 學習需求與研究者判定

標記幾何／旋轉、濾波端點與速度曝光單位之需求留本單元，閱讀入口見SPEC；不更新KB，不替使用者撰寫理解。

| 方法項 | 研究者判定 | 日期 |
|---|---|---|
| 全部暫定方法 | | |
