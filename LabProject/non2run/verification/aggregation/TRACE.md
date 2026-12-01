#### case `invented_unequal_groups`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [aggregate_records:42](../../tools/reproduction_records.py#L42)<br>`mean = group_means([[r['value']] for r in members], ['group'] * len(members))['values'][0, 0]` | `mean` | <details><summary>先預測，再展開</summary>3</details> |
| 2 | [aggregate_records:42](../../tools/reproduction_records.py#L42)<br>`mean = group_means([[r['value']] for r in members], ['group'] * len(members))['values'][0, 0]` | `mean` | <details><summary>先預測，再展開</summary>9</details> |
| 3 | [aggregate_records:42](../../tools/reproduction_records.py#L42)<br>`mean = group_means([[r['value']] for r in members], ['group'] * len(members))['values'][0, 0]` | `mean` | <details><summary>先預測，再展開</summary>6</details> |
| 4 | aggregate_records:47<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `{'subject': 'invented_A', 'task': 'invented_task', 'condition': 'A', 'metric': 'invented_metric', 'unit': 'invented_unit', 'definition': 'invented_definition', 'value': 6.0, 'leaves': ['invented_0'...`</details> |

