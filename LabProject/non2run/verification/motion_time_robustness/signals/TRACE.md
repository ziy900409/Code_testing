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

