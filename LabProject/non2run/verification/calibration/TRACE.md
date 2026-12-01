#### case `translated_cluster`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [cluster_basis:8](../../tools/calibration.py#L8)<br>`v1, other = first - origin, plane - origin` | `v1` | `(3)`<br>[1, 0, 0] |
| 2 | [cluster_basis:13](../../tools/calibration.py#L13)<br>`v2 = np.cross(v1, other)` | `v2` | `(3)`<br>[0, 0, 1] |
| 3 | [cluster_basis:17](../../tools/calibration.py#L17)<br>`v3 = np.cross(v1, v2)` | `v3` | `(3)`<br>[0, -1, 0] |
| 4 | [cluster_basis:18](../../tools/calibration.py#L18)<br>`basis = np.stack([v1, v2, v3])` | `basis` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 5 | cluster_basis:19<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 6 | [transform_point:22](../../tools/calibration.py#L22)<br>`def transform_point(point, origin, basis, direction):` | `basis` | `(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0] |
| 7 | [transform_point:26](../../tools/calibration.py#L26)<br>`result = basis @ (point - origin)` | `result` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 3, -2]</details> |
| 8 | transform_point:31<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 3, -2]</details> |
| 9 | [cluster_basis:8](../../tools/calibration.py#L8)<br>`v1, other = first - origin, plane - origin` | `v1` | `(3)`<br>[1, 0, 0] |
| 10 | [cluster_basis:13](../../tools/calibration.py#L13)<br>`v2 = np.cross(v1, other)` | `v2` | `(3)`<br>[0, 0, 1] |
| 11 | [cluster_basis:17](../../tools/calibration.py#L17)<br>`v3 = np.cross(v1, v2)` | `v3` | `(3)`<br>[0, -1, 0] |
| 12 | [cluster_basis:18](../../tools/calibration.py#L18)<br>`basis = np.stack([v1, v2, v3])` | `basis` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 13 | cluster_basis:19<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 14 | [transform_point:22](../../tools/calibration.py#L22)<br>`def transform_point(point, origin, basis, direction):` | `basis` | `(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0] |
| 15 | [transform_point:28](../../tools/calibration.py#L28)<br>`result = basis.T @ point + origin` | `result` | <details><summary>先預測，再展開</summary>`(3)`<br>[2, 4, 6]</details> |
| 16 | transform_point:31<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3)`<br>[2, 4, 6]</details> |
| 17 | [cluster_basis:8](../../tools/calibration.py#L8)<br>`v1, other = first - origin, plane - origin` | `v1` | `(3)`<br>[1, 0, 0] |
| 18 | [cluster_basis:13](../../tools/calibration.py#L13)<br>`v2 = np.cross(v1, other)` | `v2` | `(3)`<br>[0, 0, 1] |
| 19 | [cluster_basis:17](../../tools/calibration.py#L17)<br>`v3 = np.cross(v1, v2)` | `v3` | `(3)`<br>[0, -1, 0] |
| 20 | [cluster_basis:18](../../tools/calibration.py#L18)<br>`basis = np.stack([v1, v2, v3])` | `basis` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 21 | cluster_basis:19<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 22 | [transform_point:22](../../tools/calibration.py#L22)<br>`def transform_point(point, origin, basis, direction):` | `basis` | `(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0] |
| 23 | [transform_point:28](../../tools/calibration.py#L28)<br>`result = basis.T @ point + origin` | `result` | <details><summary>先預測，再展開</summary>`(3)`<br>[3, 4, 6]</details> |
| 24 | transform_point:31<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3)`<br>[3, 4, 6]</details> |
| 25 | [virtual_marker:39](../../tools/calibration.py#L39)<br>`result = np.stack([transform_point(local, o, cluster_basis(o, f, p), 'local_to_global')` | `result` | <details><summary>先預測，再展開</summary>`(2×3)`<br>[2, 4, 6]<br>[3, 4, 6]</details> |
| 26 | virtual_marker:41<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(2×3)`<br>[2, 4, 6]<br>[3, 4, 6]</details> |
| 27 | zup_to_yup:46<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×3)`<br>[2, 6, -4]</details> |

