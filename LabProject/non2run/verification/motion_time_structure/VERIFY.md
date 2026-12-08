# ?????? ? ????

???????????????? PROVISIONAL?KB?????? judge=null??????????

## ?????

?? 302 tests?failures=0?errors=0?exit=0?

??18??????15 ????????? assertion killed?errors=0?repository ?????????????????????

??????5????????????????4???????????????????????

## ??

#### case `switch_nonzero_origin`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [summarize:75](../../tools/motion_time_structure.py#L75)<br>`def summarize(speed, fs, threshold, config, offset=0):` | `threshold` | 5 |
| 2 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `threshold` | 5 |
| 3 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `minimum` | 0.1 |
| 4 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `gap` | 0.05 |
| 5 | [segment_speed:65](../../tools/motion_time_structure.py#L65)<br>`moving = s > threshold` | `moving` | <details><summary>先預測，再展開</summary>`(40)`<br>[False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 6 | segment_speed:72<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(40)`<br>[False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 7 | [summarize:77](../../tools/motion_time_structure.py#L77)<br>`moving = segment_speed(s, fs, threshold, config['minimum_move_s'], config['merge_low_gap_s'])` | `moving` | <details><summary>先預測，再展開</summary>`(40)`<br>[False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 8 | [summarize:78](../../tools/motion_time_structure.py#L78)<br>`segments = [dict(state='moving' if state else 'low_speed',` | `segments` | <details><summary>先預測，再展開</summary>[0] `state`: `low_speed`<br>`raw_interval`: [13, 33]<br>`time_interval_s`: [0.13, 0.33]<br>`duration_s`: 0.2<br>`censored`: True<br>[1] `state`: `moving`<br>`raw_interval`: [33, 53]<br>`time_interval_s`: [0.33, 0.53]<br>`duration_s`: 0.2<br>`censored`: True</details> |
| 9 | summarize:81<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`low_speed_fraction`: 0.5<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`threshold_mm_s`: 5<br>`exposure_s`: 0.4<br>`moving_intervals`: 20<br>`low_speed_intervals`: 20<br>`segments`: [0] `state`: `low_speed`<br>`raw_interval`: `[13, 33]`<br>`time_interval_s`: `[0.13, 0.33]`<br>`duration_s`: 0.2<br>`censored`: True<br>[1] `state`: `moving`<br>`raw_interval`: `[33, 53]`<br>`time_interval_s`: `[0.33, 0.53]`<br>`duration_s`: 0.2<br>`censored`: True</details> |

#### case `short_gap`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [summarize:75](../../tools/motion_time_structure.py#L75)<br>`def summarize(speed, fs, threshold, config, offset=0):` | `threshold` | 5 |
| 2 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `threshold` | 5 |
| 3 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `minimum` | 0.1 |
| 4 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `gap` | 0.05 |
| 5 | [segment_speed:65](../../tools/motion_time_structure.py#L65)<br>`moving = s > threshold` | `moving` | <details><summary>先預測，再展開</summary>`(44)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, False, False, False, False, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 6 | [segment_speed:68](../../tools/motion_time_structure.py#L68)<br>`moving[a:b] = True` | `moving` | <details><summary>先預測，再展開</summary>`(44)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 7 | segment_speed:72<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(44)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 8 | [summarize:77](../../tools/motion_time_structure.py#L77)<br>`moving = segment_speed(s, fs, threshold, config['minimum_move_s'], config['merge_low_gap_s'])` | `moving` | <details><summary>先預測，再展開</summary>`(44)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 9 | [summarize:78](../../tools/motion_time_structure.py#L78)<br>`segments = [dict(state='moving' if state else 'low_speed',` | `segments` | <details><summary>先預測，再展開</summary>[0] `state`: `moving`<br>`raw_interval`: [7, 51]<br>`time_interval_s`: [0.07, 0.51]<br>`duration_s`: 0.44<br>`censored`: True</details> |
| 10 | summarize:81<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`low_speed_fraction`: 0<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`threshold_mm_s`: 5<br>`exposure_s`: 0.44<br>`moving_intervals`: 44<br>`low_speed_intervals`: 0<br>`segments`: [0] `state`: `moving`<br>`raw_interval`: `[7, 51]`<br>`time_interval_s`: `[0.07, 0.51]`<br>`duration_s`: 0.44<br>`censored`: True</details> |


## ???

| ?? | ???? | ???? | ???judge | ?? |
|---|---|---|---|---|
| XY?????? | ?????????? | ?????????????recordings/rigidity_controls | rigid-body-cluster-tracking/null | ?? |
| ?????????? | ??cutoff????? | BA oracle?fs?boundary?????????? | residual-analysis-cutoff?numerical-differentiation-noise/null | ?? |
| ?????????????? | ????????? | threshold_sensitivity?perturbation_sensitivity | speed-threshold-identifiability/??? | ?? |
| CR1??????? | ??????? | ???statsmodels oracle???Score???? | clustered-within-person-inference/??? | ?? |

??????????????????????????????????????KB????status?

## ?????

| ??? | ?? | ?? |
|---|---|---|
| ?????? | | |
