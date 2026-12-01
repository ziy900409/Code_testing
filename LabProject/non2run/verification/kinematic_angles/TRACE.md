#### case `vectors_and_mixed_rotation`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [angle_between:8](../../tools/kinematic_angles.py#L8)<br>`def angle_between(a, b):` | `a` | [[1, 0, 0], [1, 0, 0]] |
| 2 | [angle_between:8](../../tools/kinematic_angles.py#L8)<br>`def angle_between(a, b):` | `b` | [[0, 2, 0], [-1, 0, 0]] |
| 3 | [angle_between:9](../../tools/kinematic_angles.py#L9)<br>`a, b = [finite_array(v, 2, last=3) for v in (a, b)]` | `a` | `(2×3)`<br>[1, 0, 0]<br>[1, 0, 0] |
| 4 | [angle_between:9](../../tools/kinematic_angles.py#L9)<br>`a, b = [finite_array(v, 2, last=3) for v in (a, b)]` | `b` | `(2×3)`<br>[0, 2, 0]<br>[-1, 0, 0] |
| 5 | [angle_between:15](../../tools/kinematic_angles.py#L15)<br>`a, b = a / lengths_a[:, None], b / lengths_b[:, None]` | `b` | `(2×3)`<br>[0, 1, 0]<br>[-1, 0, 0] |
| 6 | [angle_between:16](../../tools/kinematic_angles.py#L16)<br>`cosine = np.clip(np.sum(a * b, axis=1), -1, 1)` | `cosine` | <details><summary>先預測，再展開</summary>`(2)`<br>[0, -1]</details> |
| 7 | angle_between:17<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(2)`<br>[90, 180]</details> |
| 8 | [euler_angles:30](../../tools/kinematic_angles.py#L30)<br>`angles = Rotation.from_matrix(matrix).as_euler(seq, degrees=True)` | `angles` | <details><summary>先預測，再展開</summary>`(1×3)`<br>[20, 30, -10]</details> |
| 9 | euler_angles:33<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×3)`<br>[20, 30, -10]</details> |

