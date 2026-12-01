#### case `short_constant_explicit_padding`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [butter_sos:7](../../tools/filtering.py#L7)<br>`def butter_sos(fs, order, cutoff, btype):` | `fs` | 100 |
| 2 | [butter_sos:7](../../tools/filtering.py#L7)<br>`def butter_sos(fs, order, cutoff, btype):` | `cutoff` | 10 |
| 3 | [butter_sos:8](../../tools/filtering.py#L8)<br>`fs = positive(fs)` | `fs` | 100 |
| 4 | [butter_sos:12](../../tools/filtering.py#L12)<br>`cutoff = np.atleast_1d(np.asarray(cutoff, dtype=float))` | `cutoff` | `(1)`<br>[10] |
| 5 | [butter_sos:18](../../tools/filtering.py#L18)<br>`sos = signal.butter(order, cutoff if count == 2 else cutoff[0], btype=btype, fs=fs, output='sos')` | `sos` | `(1×6)`<br>[0.06746, 0.1349, 0.06746, 1, -1.143, 0.4128] |
| 6 | butter_sos:19<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×6)`<br>[0.06746, 0.1349, 0.06746, 1, -1.143, 0.4128]</details> |
| 7 | [zero_phase:22](../../tools/filtering.py#L22)<br>`def zero_phase(data, sos, padtype, padlen):` | `sos` | `(1×6)`<br>[0.06746, 0.1349, 0.06746, 1, -1.143, 0.4128] |
| 8 | [zero_phase:22](../../tools/filtering.py#L22)<br>`def zero_phase(data, sos, padtype, padlen):` | `padlen` | 9 |
| 9 | [zero_phase:32](../../tools/filtering.py#L32)<br>`output = signal.sosfiltfilt(sos, data, axis=0, padtype=padtype, padlen=padlen)` | `output` | <details><summary>先預測，再展開</summary>`(12)`<br>[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]</details> |
| 10 | zero_phase:35<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(12)`<br>[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]</details> |

