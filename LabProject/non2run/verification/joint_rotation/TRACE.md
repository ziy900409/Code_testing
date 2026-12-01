#### case `static_noncommuting`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [relative_rotation:12](../../tools/joint_rotation.py#L12)<br>`relative = proximal @ np.swapaxes(distal, -1, -2)` | `relative` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[0.766, 0, -0.6428], [-0.3214, 0.866, -0.383], [0.5567, 0.5, 0.6634]]]</details> |
| 2 | [relative_rotation:15](../../tools/joint_rotation.py#L15)<br>`offset = od if offset_proximal is None else rotations(offset_proximal, batch=False) @ od.T` | `offset` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0.766, 0, -0.6428]<br>[-0.3214, 0.866, -0.383]<br>[0.5567, 0.5, 0.6634]</details> |
| 3 | [relative_rotation:16](../../tools/joint_rotation.py#L16)<br>`relative = offset.T @ relative` | `relative` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]</details> |
| 4 | relative_rotation:17<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]</details> |

#### case `no_offsets`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [relative_rotation:12](../../tools/joint_rotation.py#L12)<br>`relative = proximal @ np.swapaxes(distal, -1, -2)` | `relative` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[0.766, 0, -0.6428], [-0.3214, 0.866, -0.383], [0.5567, 0.5, 0.6634]]]</details> |
| 2 | relative_rotation:17<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[0.766, 0, -0.6428], [-0.3214, 0.866, -0.383], [0.5567, 0.5, 0.6634]]]</details> |

