#### case `invented_axis_ellipse`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [ellipse_metrics:11](../../tools/ellipse_metrics.py#L11)<br>`center = np.mean(points, axis=0)` | `center` | `(2)`<br>[0, 0] |
| 2 | [ellipse_metrics:12](../../tools/ellipse_metrics.py#L12)<br>`covariance = np.cov(points, rowvar=False, ddof=1)` | `covariance` | `(2×2)`<br>[2.667, 0]<br>[0, 0.6667] |
| 3 | [ellipse_metrics:16](../../tools/ellipse_metrics.py#L16)<br>`eigenvalues, eigenvectors = np.linalg.eigh(covariance)` | `eigenvalues` | `(2)`<br>[0.6667, 2.667] |
| 4 | [ellipse_metrics:19](../../tools/ellipse_metrics.py#L19)<br>`area = area_factor * np.pi * np.sqrt(np.prod(eigenvalues))` | `area` | <details><summary>先預測，再展開</summary>25.09</details> |
| 5 | [ellipse_metrics:28](../../tools/ellipse_metrics.py#L28)<br>`ratio = np.sqrt(max(eigenvalues) / min(eigenvalues))` | `ratio` | <details><summary>先預測，再展開</summary>2</details> |
| 6 | ellipse_metrics:29<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`area`: 25.09<br>`ratio`: 2<br>`center`: `(2)`<br>[0, 0]<br>`eigenvalues`: `(2)`<br>[0.6667, 2.667]</details> |

