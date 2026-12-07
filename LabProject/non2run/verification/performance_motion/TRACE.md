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

