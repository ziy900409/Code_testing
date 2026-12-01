#### case `invented_two_rates_and_reversed_denominators`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [compose_trial:68](../../tools/reproduction_synthetic.py#L68)<br>`window = task_window(motion, config['start'], config['seconds'], config['trigger_index'], analog)` | `window` | <details><summary>先預測，再展開</summary>`{'motion_start_index': 2, 'stage_start_recording_1based': 3, 'motion_interval_s': [0.2, 0.6000000000000001], 'motion_slice': [2, 6], 'trigger_analog_relative_index': 1, 'trigger_time_s': 0.1, 'emg_...`</details> |
| 2 | [compose_trial:83](../../tools/reproduction_synthetic.py#L83)<br>`dindex = denominator['channels'].index(channel['name'])` | `dindex` | <details><summary>先預測，再展開</summary>1</details> |
| 3 | [compose_trial:90](../../tools/reproduction_synthetic.py#L90)<br>`slope = linear_slope(block_times, blocks['values'][:, 0])` | `slope` | 82.31 |
| 4 | [compose_trial:83](../../tools/reproduction_synthetic.py#L83)<br>`dindex = denominator['channels'].index(channel['name'])` | `dindex` | <details><summary>先預測，再展開</summary>0</details> |
| 5 | [compose_trial:90](../../tools/reproduction_synthetic.py#L90)<br>`slope = linear_slope(block_times, blocks['values'][:, 0])` | `slope` | 81.33 |

