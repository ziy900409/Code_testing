#### case `synthetic_landmarks`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [_triad:6](../../tools/segment_frames.py#L6)<br>`def _triad(y, cross_seed):` | `y` | `(3)`<br>[0, 2, 0] |
| 2 | [_triad:12](../../tools/segment_frames.py#L12)<br>`y = y / lengths[0]` | `y` | <details><summary>先預測，再展開</summary>`(3)`<br>[0, 1, 0]</details> |
| 3 | [_triad:13](../../tools/segment_frames.py#L13)<br>`x = np.cross(y, cross_seed / lengths[1])` | `x` | `(3)`<br>[0, 0, -1] |
| 4 | [_triad:17](../../tools/segment_frames.py#L17)<br>`z = np.cross(x, y)` | `z` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 0, 0]</details> |
| 5 | _triad:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 6 | arm_frame:25<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 7 | [_triad:6](../../tools/segment_frames.py#L6)<br>`def _triad(y, cross_seed):` | `y` | `(3)`<br>[0, 2, 0] |
| 8 | [_triad:12](../../tools/segment_frames.py#L12)<br>`y = y / lengths[0]` | `y` | <details><summary>先預測，再展開</summary>`(3)`<br>[0, 1, 0]</details> |
| 9 | [_triad:13](../../tools/segment_frames.py#L13)<br>`x = np.cross(y, cross_seed / lengths[1])` | `x` | `(3)`<br>[0, 0, -1] |
| 10 | [_triad:17](../../tools/segment_frames.py#L17)<br>`z = np.cross(x, y)` | `z` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 0, 0]</details> |
| 11 | _triad:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 12 | forearm_frame:31<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 13 | [_triad:6](../../tools/segment_frames.py#L6)<br>`def _triad(y, cross_seed):` | `y` | `(3)`<br>[0, -2, 0] |
| 14 | [_triad:12](../../tools/segment_frames.py#L12)<br>`y = y / lengths[0]` | `y` | <details><summary>先預測，再展開</summary>`(3)`<br>[0, -1, 0]</details> |
| 15 | [_triad:13](../../tools/segment_frames.py#L13)<br>`x = np.cross(y, cross_seed / lengths[1])` | `x` | `(3)`<br>[0, 0, -1] |
| 16 | [_triad:17](../../tools/segment_frames.py#L17)<br>`z = np.cross(x, y)` | `z` | <details><summary>先預測，再展開</summary>`(3)`<br>[-1, 0, 0]</details> |
| 17 | _triad:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, -1, 0]<br>[-1, 0, 0]</details> |
| 18 | forearm_frame:33<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, -1, 0]<br>[-1, 0, 0]</details> |
| 19 | [_triad:6](../../tools/segment_frames.py#L6)<br>`def _triad(y, cross_seed):` | `y` | `(3)`<br>[0, 1, 0] |
| 20 | [_triad:13](../../tools/segment_frames.py#L13)<br>`x = np.cross(y, cross_seed / lengths[1])` | `x` | `(3)`<br>[0, 0, -0.7071] |
| 21 | [_triad:16](../../tools/segment_frames.py#L16)<br>`x = x / np.linalg.norm(x)` | `x` | `(3)`<br>[0, 0, -1] |
| 22 | [_triad:17](../../tools/segment_frames.py#L17)<br>`z = np.cross(x, y)` | `z` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 0, 0]</details> |
| 23 | _triad:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 24 | hand_frame:39<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |

