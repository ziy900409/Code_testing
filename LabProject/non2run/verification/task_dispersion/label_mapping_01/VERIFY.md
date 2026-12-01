# Vicon label mapping 增量VERIFY

來源與因果範圍見 SPEC；原runner／tests bytes留baseline，只有reader欄名白名單與retry metadata變更，數學單元與舊trace逐bytes保持。

#### case `invented_native_vicon_labels`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [prepare_manifest:95](../../../tools/task_dispersion_run.py#L95)<br>`roles = {}` | `roles` | <details><summary>先預測，再展開</summary></details> |
| 2 | [prepare_manifest:98](../../../tools/task_dispersion_run.py#L98)<br>`found = [i for i, label in enumerate(labels) if label.split(':')[-1] in allowed]` | `found` | <details><summary>先預測，再展開</summary>[0]</details> |
| 3 | [prepare_manifest:101](../../../tools/task_dispersion_run.py#L101)<br>`roles[role] = found[0]` | `roles` | <details><summary>先預測，再展開</summary>`M2`: 0</details> |
| 4 | [prepare_manifest:98](../../../tools/task_dispersion_run.py#L98)<br>`found = [i for i, label in enumerate(labels) if label.split(':')[-1] in allowed]` | `found` | <details><summary>先預測，再展開</summary>[1]</details> |
| 5 | [prepare_manifest:101](../../../tools/task_dispersion_run.py#L101)<br>`roles[role] = found[0]` | `roles` | <details><summary>先預測，再展開</summary>`M2`: 0<br>`R.M.Finger1`: 1</details> |
| 6 | prepare_manifest:137<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `{'schema_version': 1, 'config': {'method': 'historical_definition_20s', 'seconds': 20, 'filter': {'order': 2, 'cutoff_hz': 12.468827930174562, 'padtype': 'odd', 'padlen': 9}, 'ellipse': {'area_fact...`<br>[1] `invented.c3d`: `sha256`: `2c0b02f58e1769a1e06e4863264850848893985f80a19c89290dea721cbdb742`<br>`size`: 38<br>`mtime_ns`: 1796138964677145400</details> |

| mutation | repo assertion | checks assertion | errors repo/checks | exit repo/checks |
|---|---:|---:|---|---|
| lost_native_mapping | 1 | 0 | 0 / 0 | 1 / 0 |
| swapped_roles | 1 | 0 | 0 / 0 | 1 / 0 |

M0兩欄與完整回歸詳CHECKS／REGRESSION；reds已扣除，errors不算kill。這只證明欄位解析，不能認證當年版本／實際貼點或所有研究方法。
