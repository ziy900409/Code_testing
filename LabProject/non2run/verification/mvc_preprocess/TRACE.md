#### case `signed_tiny_signal`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | rectify:7<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(4×1)`<br>[3]<br>[4]<br>[0]<br>[12]</details> |
| 2 | [moving_stats:15](../../tools/mvc_preprocess.py#L15)<br>`width = int(window_seconds * fs)` | `width` | 2 |
| 3 | [moving_stats:16](../../tools/mvc_preprocess.py#L16)<br>`step = int(width * (1 - overlap))` | `step` | 1 |
| 4 | [moving_stats:19](../../tools/mvc_preprocess.py#L19)<br>`starts = np.arange(0, len(data) - width + 1, step, dtype=int)` | `starts` | `(3)`<br>[0, 1, 2] |
| 5 | [moving_stats:21](../../tools/mvc_preprocess.py#L21)<br>`mean = np.mean(windows, axis=1)` | `mean` | <details><summary>先預測，再展開</summary>`(3×1)`<br>[3.5]<br>[2]<br>[6]</details> |
| 6 | [moving_stats:22](../../tools/mvc_preprocess.py#L22)<br>`rms = np.sqrt(np.mean(np.square(windows), axis=1))` | `rms` | <details><summary>先預測，再展開</summary>`(3×1)`<br>[3.536]<br>[2.828]<br>[8.485]</details> |
| 7 | moving_stats:25<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`mean`: `(3×1)`<br>[3.5]<br>[2]<br>[6]<br>`rms`: `(3×1)`<br>[3.536]<br>[2.828]<br>[8.485]<br>`starts`: `(3)`<br>[0, 1, 2]<br>`width`: 2<br>`step`: 1<br>`discarded`: 0</details> |
| 8 | rectify:7<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(2×1)`<br>[3]<br>[4]</details> |
| 9 | trial_maximum:30<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1)`<br>[4]</details> |
| 10 | trial_maximum:30<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1)`<br>[12]</details> |
| 11 | across_trials:34<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1)`<br>[12]</details> |

