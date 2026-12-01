#### case `invented_recording_window`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [marker_window:18](../../tools/task_dispersion.py#L18)<br>`lo, hi = interval(axis, start / fs, start / fs + seconds)` | `lo` | <details><summary>先預測，再展開</summary>2</details> |
| 2 | [marker_window:18](../../tools/task_dispersion.py#L18)<br>`lo, hi = interval(axis, start / fs, start / fs + seconds)` | `hi` | <details><summary>先預測，再展開</summary>202</details> |
| 3 | marker_window:22<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`raw`: `(200×2×3)` range [0, 0]<br>`residuals`: `(200×2)` range [0, 0]<br>`raw_indices`: [2, 202]<br>`times`: `(200)` range [0.2, 20.1]<br>`fs`: 10<br>`seconds`: 20</details> |

#### case `invented_geometry`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [ellipse_geometry:34](../../tools/task_dispersion.py#L34)<br>`eigenvalues, eigenvectors = np.linalg.eigh(covariance)` | `eigenvalues` | `(2)`<br>[0.6667, 2.667] |
| 2 | [ellipse_geometry:36](../../tools/task_dispersion.py#L36)<br>`eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]` | `eigenvalues` | `(2)`<br>[2.667, 0.6667] |
| 3 | [ellipse_geometry:39](../../tools/task_dispersion.py#L39)<br>`semiaxes = radius_factor * np.sqrt(eigenvalues)` | `semiaxes` | <details><summary>先預測，再展開</summary>`(2)`<br>[4.001, 2]</details> |
| 4 | ellipse_geometry:42<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`{'center': array([0., 0.]), 'covariance': array([[2.66666667, 0.        ],
       [0.        , 0.66666667]]), 'eigenvalues': array([2.66666667, 0.66666667]), 'eigenvectors': array([[1., 0.],
      ...`</details> |

