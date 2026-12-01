#### case `invented_unexplained_difference`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [compare_records:94](../../tools/reproduction_records.py#L94)<br>`difference = n['value'] - o['value']` | `difference` | <details><summary>先預測，再展開</summary>1</details> |
| 2 | [compare_records:95](../../tools/reproduction_records.py#L95)<br>`limit = tol['atol'] + tol['rtol'] * abs(o['value'])` | `limit` | <details><summary>先預測，再展開</summary>0.2</details> |

