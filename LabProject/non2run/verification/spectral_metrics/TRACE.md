#### case `non_power_of_two_and_slope`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [spectral_median:17](../../tools/spectral_metrics.py#L17)<br>`frequencies = np.fft.rfftfreq(len(data), d=1 / fs)` | `frequencies` | `(16)`<br>[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] |
| 2 | [spectral_median:18](../../tools/spectral_metrics.py#L18)<br>`mass = magnitude if weighting == 'amplitude' else magnitude ** 2` | `mass` | `(16)`<br>[1.654e-15, 1.809e-15, 2.786e-15, 15, 2.834e-15, 1.951e-15, 1.873e-15, 1.716e-15, 1.626e-15, 2.717e-15, 1.336e-15, 2.199e-15, 2.375e-15, 2.786e-15, 1.459e-15, 2.565e-15] |
| 3 | [spectral_median:22](../../tools/spectral_metrics.py#L22)<br>`index = np.searchsorted(np.cumsum(mass), total / 2, side='left')` | `index` | <details><summary>先預測，再展開</summary>3</details> |
| 4 | spectral_median:23<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>3</details> |
| 5 | [spectral_median:12](../../tools/spectral_metrics.py#L12)<br>`count = 2 ** (len(data).bit_length() - 1) // 2` | `count` | 8 |
| 6 | [spectral_median:14](../../tools/spectral_metrics.py#L14)<br>`frequencies = np.linspace(0, np.ceil(fs / 2), count)` | `frequencies` | `(8)`<br>[0, 2.143, 4.286, 6.429, 8.571, 10.71, 12.86, 15] |
| 7 | [spectral_median:18](../../tools/spectral_metrics.py#L18)<br>`mass = magnitude if weighting == 'amplitude' else magnitude ** 2` | `mass` | `(8)`<br>[1.853e-15, 2.107e-15, 2.32e-15, 15, 2.694e-15, 1.676e-15, 2.004e-15, 2.954e-15] |
| 8 | [spectral_median:22](../../tools/spectral_metrics.py#L22)<br>`index = np.searchsorted(np.cumsum(mass), total / 2, side='left')` | `index` | <details><summary>先預測，再展開</summary>3</details> |
| 9 | spectral_median:23<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>6.429</details> |
| 10 | [linear_slope:30](../../tools/spectral_metrics.py#L30)<br>`slope = float(linregress(x, y).slope)` | `slope` | <details><summary>先預測，再展開</summary>2</details> |
| 11 | linear_slope:33<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>2</details> |

