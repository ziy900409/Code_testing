#### case `two_identical_peak_times`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [peak_windows:17](../../tools/peak_windows.py#L17)<br>`bounds = np.column_stack([peak_times - before, peak_times + after])` | `bounds` | `(2×2)`<br>[0.3, 0.7]<br>[0.3, 0.7] |
| 2 | [peak_windows:20](../../tools/peak_windows.py#L20)<br>`indices = np.searchsorted(times, bounds, side='left')` | `indices` | `(2×2)`<br>[3, 7]<br>[3, 7] |
| 3 | [peak_windows:23](../../tools/peak_windows.py#L23)<br>`mean = np.array([np.mean(data[lo:hi]) for lo, hi in indices])` | `mean` | <details><summary>先預測，再展開</summary>`(2)`<br>[4.5, 4.5]</details> |
| 4 | [peak_windows:24](../../tools/peak_windows.py#L24)<br>`maximum = np.array([np.max(data[lo:hi]) for lo, hi in indices])` | `maximum` | <details><summary>先預測，再展開</summary>`(2)`<br>[6, 6]</details> |
| 5 | peak_windows:25<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`indices`: `(2×2)`<br>[3, 7]<br>[3, 7]<br>`mean`: `(2)`<br>[4.5, 4.5]<br>`max`: `(2)`<br>[6, 6]<br>`bounds`: `(2×2)`<br>[0.3, 0.7]<br>[0.3, 0.7]</details> |

