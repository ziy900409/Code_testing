#### case `eleven_intervals_offset13`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [packed_masks:170](../../../tools/motion_time_robustness_io.py#L170)<br>`def packed_masks(path, masks, fs, offset):` | `fs` | 180 |
| 2 | [packed_masks:170](../../../tools/motion_time_robustness_io.py#L170)<br>`def packed_masks(path, masks, fs, offset):` | `offset` | 13 |
| 3 | [packed_masks:171](../../../tools/motion_time_robustness_io.py#L171)<br>`names=list(masks);lengths=[len(masks[n]) for n in names]` | `n` | <details><summary>先預測，再展開</summary>`one`</details> |
| 4 | [packed_masks:173](../../../tools/motion_time_robustness_io.py#L173)<br>`n=lengths[0]` | `n` | <details><summary>先預測，再展開</summary>11</details> |
| 5 | [packed_masks:174](../../../tools/motion_time_robustness_io.py#L174)<br>`packed=np.stack([np.packbits(np.asarray(masks[nm],bool),bitorder='little') for nm in names])` | `packed` | <details><summary>先預測，再展開</summary>`(1×2)`<br>[77, 5]</details> |
| 6 | packed_masks:176<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`None`</details> |

