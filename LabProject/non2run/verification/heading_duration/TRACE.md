#### case `yaw_and_local_motion`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [analyse_heading_window:46](../../tools/heading_duration.py#L46)<br>`def analyse_heading_window(window, length_to_mm=1.):` | `length_to_mm` | 1 |
| 2 | [analyse_heading_window:63](../../tools/heading_duration.py#L63)<br>`theta = heading_angles(filtered[:, :3, :2])` | `theta` | `(1000)` range [0, 0.999] |
| 3 | [analyse_heading_window:64](../../tools/heading_duration.py#L64)<br>`relative = (filtered[:, 1] - filtered[:, 3]) * length_to_mm` | `relative` | `(1000×3)` range [-5, 12.02] |
| 4 | [analyse_heading_window:65](../../tools/heading_duration.py#L65)<br>`xy = to_heading_frame(relative[:, :2], theta)` | `xy` | <details><summary>先預測，再展開</summary>`(1000×2)` range [-5, 11]</details> |
| 5 | [analyse_heading_window:66](../../tools/heading_duration.py#L66)<br>`area = ellipse_metrics(xy, 5.99, 2.45, 'axes')['area']` | `area` | <details><summary>先預測，再展開</summary>9.478</details> |
| 6 | analyse_heading_window:67<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`raw`: `(1000×4×3)` range [-12.61, 20]<br>`filtered`: `(1000×4×3)` range [-12.61, 20]<br>`filter_sos`: `(1×6)`<br>[0.2917, 0.5835, 0.2917, 1, -0.004589, 0.1716]<br>`heading_theta`: `(1000)` range [0, 0.999]<br>`heading_xy`: `(1000×2)` range [-5, 11]<br>`relative_xyz`: `(1000×3)` range [-5, 12.02]<br>`heading_area`: 9.478<br>`raw_indices`: [0, 1000]<br>`length_to_mm`: 1<br>`area_factor`: 5.99<br>`radius_factor`: 2.45<br>`unit`: `mm^2`</details> |

#### case `metre_coordinates`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [analyse_heading_window:46](../../tools/heading_duration.py#L46)<br>`def analyse_heading_window(window, length_to_mm=1.):` | `length_to_mm` | 1000 |
| 2 | [analyse_heading_window:63](../../tools/heading_duration.py#L63)<br>`theta = heading_angles(filtered[:, :3, :2])` | `theta` | `(1000)` range [0, 0.999] |
| 3 | [analyse_heading_window:64](../../tools/heading_duration.py#L64)<br>`relative = (filtered[:, 1] - filtered[:, 3]) * length_to_mm` | `relative` | `(1000×3)` range [-5, 12.02] |
| 4 | [analyse_heading_window:65](../../tools/heading_duration.py#L65)<br>`xy = to_heading_frame(relative[:, :2], theta)` | `xy` | <details><summary>先預測，再展開</summary>`(1000×2)` range [-5, 11]</details> |
| 5 | [analyse_heading_window:66](../../tools/heading_duration.py#L66)<br>`area = ellipse_metrics(xy, 5.99, 2.45, 'axes')['area']` | `area` | <details><summary>先預測，再展開</summary>9.478</details> |
| 6 | analyse_heading_window:67<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`raw`: `(1000×4×3)` range [-0.01261, 0.02]<br>`filtered`: `(1000×4×3)` range [-0.01261, 0.02]<br>`filter_sos`: `(1×6)`<br>[0.2917, 0.5835, 0.2917, 1, -0.004589, 0.1716]<br>`heading_theta`: `(1000)` range [0, 0.999]<br>`heading_xy`: `(1000×2)` range [-5, 11]<br>`relative_xyz`: `(1000×3)` range [-5, 12.02]<br>`heading_area`: 9.478<br>`raw_indices`: [0, 1000]<br>`length_to_mm`: 1000<br>`area_factor`: 5.99<br>`radius_factor`: 2.45<br>`unit`: `mm^2`</details> |

