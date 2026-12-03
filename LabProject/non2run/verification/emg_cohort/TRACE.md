#### case `different_events`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `start_1based` | 101 |
| 2 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `motion_rate` | 100 |
| 3 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `trigger_index` | 400 |
| 4 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `analog_rate` | 2000 |
| 5 | task_emg_start:90<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>0.8</details> |

#### case `recording_zero`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `start_1based` | 1 |
| 2 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `motion_rate` | 100 |
| 3 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `trigger_index` | 0 |
| 4 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `analog_rate` | 2000 |
| 5 | task_emg_start:90<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>0</details> |
