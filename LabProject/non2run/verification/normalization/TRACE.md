#### case `invented_reversed_denominators`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [diagnostic_percent:17](../../tools/normalization.py#L17)<br>`aligned = np.array([denominators[denominator_channels.index(c)] for c in channels])` | `aligned` | <details><summary>先預測，再展開</summary>`(2)`<br>[4, 10]</details> |
| 2 | [diagnostic_percent:18](../../tools/normalization.py#L18)<br>`values = np.abs(data) / aligned * 100` | `values` | <details><summary>先預測，再展開</summary>`(2×2)`<br>[50, 50]<br>[200, 200]</details> |
| 3 | diagnostic_percent:21<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`values`: `(2×2)`<br>[50, 50]<br>[200, 200]<br>`channels`: [a, b]<br>`formal_usable`: False<br>`diagnostic_only`: True</details> |

