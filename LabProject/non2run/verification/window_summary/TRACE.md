#### case `invented_blocks_and_groups`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | describe:8<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`mean`: `(2)`<br>[2, 6]<br>`min`: `(2)`<br>[1, 4]<br>`max`: `(2)`<br>[3, 8]<br>`std`: `(2)`<br>[1, 2]</details> |
| 2 | [block_means:14](../../tools/window_summary.py#L14)<br>`width = int(fs * seconds)` | `width` | 2 |
| 3 | [block_means:17](../../tools/window_summary.py#L17)<br>`discarded = len(data) % width` | `discarded` | 1 |
| 4 | [block_means:20](../../tools/window_summary.py#L20)<br>`starts = np.arange(0, len(data) - width + 1, width, dtype=int)` | `starts` | `(3)`<br>[0, 2, 4] |
| 5 | [block_means:21](../../tools/window_summary.py#L21)<br>`values = np.stack([np.mean(data[i:i + width], axis=0) for i in starts])` | `values` | <details><summary>先預測，再展開</summary>`(3×1)`<br>[0.5]<br>[2.5]<br>[4.5]</details> |
| 6 | block_means:22<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`values`: `(3×1)`<br>[0.5]<br>[2.5]<br>[4.5]<br>`starts`: `(3)`<br>[0, 2, 4]<br>`discarded`: 1<br>`width`: 2</details> |
| 7 | event_summary:29<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`mean`: `(1)`<br>[4]<br>`max`: `(1)`<br>[9]</details> |
| 8 | [group_means:32](../../tools/window_summary.py#L32)<br>`def group_means(values, keys):` | `values` | [[2], [4], [10]] |
| 9 | [group_means:33](../../tools/window_summary.py#L33)<br>`values, keys = finite_array(values, 2), list(keys)` | `values` | <details><summary>先預測，再展開</summary>`(3×1)`<br>[2]<br>[4]<br>[10]</details> |
| 10 | [group_means:37](../../tools/window_summary.py#L37)<br>`result = np.stack([np.mean(values[[k == g for k in keys]], axis=0) for g in groups])` | `result` | <details><summary>先預測，再展開</summary>`(2×1)`<br>[3]<br>[10]</details> |
| 11 | group_means:39<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`keys`: [g, h]<br>`values`: `(2×1)`<br>[3]<br>[10]<br>`counts`: `(2)`<br>[2, 1]</details> |

