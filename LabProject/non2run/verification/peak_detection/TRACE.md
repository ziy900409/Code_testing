#### case `ties_plateau_signed_peaks`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [local_peaks:11](../../tools/peak_detection.py#L11)<br>`lo, hi = [integer(v, minimum=0) for v in search]` | `lo` | 0 |
| 2 | [local_peaks:11](../../tools/peak_detection.py#L11)<br>`lo, hi = [integer(v, minimum=0) for v in search]` | `hi` | 8 |
| 3 | [local_peaks:16](../../tools/peak_detection.py#L16)<br>`search_data = data[lo:hi] if polarity == 'positive' else -data[lo:hi]` | `search_data` | <details><summary>先預測，再展開</summary>`(8)`<br>[0, 3, 0, 3, 3, 0, -4, 0]</details> |
| 4 | [local_peaks:17](../../tools/peak_detection.py#L17)<br>`indices, _ = find_peaks(search_data, height=height)` | `indices` | <details><summary>先預測，再展開</summary>`(2)`<br>[1, 3]</details> |
| 5 | local_peaks:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(2)`<br>[1, 3]</details> |
| 6 | [local_peaks:11](../../tools/peak_detection.py#L11)<br>`lo, hi = [integer(v, minimum=0) for v in search]` | `lo` | 0 |
| 7 | [local_peaks:11](../../tools/peak_detection.py#L11)<br>`lo, hi = [integer(v, minimum=0) for v in search]` | `hi` | 8 |
| 8 | [local_peaks:16](../../tools/peak_detection.py#L16)<br>`search_data = data[lo:hi] if polarity == 'positive' else -data[lo:hi]` | `search_data` | <details><summary>先預測，再展開</summary>`(8)`<br>[0, -3, 0, -3, -3, 0, 4, 0]</details> |
| 9 | [local_peaks:17](../../tools/peak_detection.py#L17)<br>`indices, _ = find_peaks(search_data, height=height)` | `indices` | <details><summary>先預測，再展開</summary>`(1)`<br>[6]</details> |
| 10 | local_peaks:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1)`<br>[6]</details> |

