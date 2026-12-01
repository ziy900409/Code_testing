#### case `invented_anova`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | condition_anova:56<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`n_subjects`: 4<br>`conditions`: [I, B, HS, DA]<br>`correction`: `none`<br>`effect_size`: `ng2`<br>`table`: [0] `{'Source': 'condition', 'SS': 35.1875, 'DF': 3, 'MS': 11.729166666666666, 'F': 5.686868686868687, 'p-unc': 0.018304420994724093, 'ng2': 0.5590863952333665, 'eps': 0.4579264589076297}`<br>[1] `{'Source': 'Error', 'SS': 18.5625, 'DF': 9, 'MS': 2.0625, 'F': None, 'p-unc': None, 'ng2': None, 'eps': None}`<br>`selected_p`: `p-unc`</details> |

#### case `invented_paired_comparisons`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [paired_comparisons:68](../../tools/dispersion_statistics.py#L68)<br>`differences = matrix[:, a] - matrix[:, b]` | `differences` | `(4)`<br>[1, 2, 3, 4] |
| 2 | [paired_comparisons:69](../../tools/dispersion_statistics.py#L69)<br>`sd = float(np.std(differences, ddof=1))` | `sd` | <details><summary>先預測，再展開</summary>1.291</details> |
| 3 | [paired_comparisons:75](../../tools/dispersion_statistics.py#L75)<br>`mean = float(np.mean(differences))` | `mean` | <details><summary>先預測，再展開</summary>2.5</details> |
| 4 | [paired_comparisons:68](../../tools/dispersion_statistics.py#L68)<br>`differences = matrix[:, a] - matrix[:, b]` | `differences` | `(4)`<br>[3, 3, 6, 3] |
| 5 | [paired_comparisons:69](../../tools/dispersion_statistics.py#L69)<br>`sd = float(np.std(differences, ddof=1))` | `sd` | <details><summary>先預測，再展開</summary>1.5</details> |
| 6 | [paired_comparisons:75](../../tools/dispersion_statistics.py#L75)<br>`mean = float(np.mean(differences))` | `mean` | <details><summary>先預測，再展開</summary>3.75</details> |
| 7 | [paired_comparisons:68](../../tools/dispersion_statistics.py#L68)<br>`differences = matrix[:, a] - matrix[:, b]` | `differences` | `(4)`<br>[4, 4, 1, 5] |
| 8 | [paired_comparisons:69](../../tools/dispersion_statistics.py#L69)<br>`sd = float(np.std(differences, ddof=1))` | `sd` | <details><summary>先預測，再展開</summary>1.732</details> |
| 9 | [paired_comparisons:75](../../tools/dispersion_statistics.py#L75)<br>`mean = float(np.mean(differences))` | `mean` | <details><summary>先預測，再展開</summary>3.5</details> |
| 10 | [paired_comparisons:68](../../tools/dispersion_statistics.py#L68)<br>`differences = matrix[:, a] - matrix[:, b]` | `differences` | `(4)`<br>[2, 1, 3, -1] |
| 11 | [paired_comparisons:69](../../tools/dispersion_statistics.py#L69)<br>`sd = float(np.std(differences, ddof=1))` | `sd` | <details><summary>先預測，再展開</summary>1.708</details> |
| 12 | [paired_comparisons:75](../../tools/dispersion_statistics.py#L75)<br>`mean = float(np.mean(differences))` | `mean` | <details><summary>先預測，再展開</summary>1.25</details> |
| 13 | [paired_comparisons:68](../../tools/dispersion_statistics.py#L68)<br>`differences = matrix[:, a] - matrix[:, b]` | `differences` | `(4)`<br>[3, 2, -2, 1] |
| 14 | [paired_comparisons:69](../../tools/dispersion_statistics.py#L69)<br>`sd = float(np.std(differences, ddof=1))` | `sd` | <details><summary>先預測，再展開</summary>2.16</details> |
| 15 | [paired_comparisons:75](../../tools/dispersion_statistics.py#L75)<br>`mean = float(np.mean(differences))` | `mean` | <details><summary>先預測，再展開</summary>1</details> |
| 16 | [paired_comparisons:68](../../tools/dispersion_statistics.py#L68)<br>`differences = matrix[:, a] - matrix[:, b]` | `differences` | `(4)`<br>[1, 1, -5, 2] |
| 17 | [paired_comparisons:69](../../tools/dispersion_statistics.py#L69)<br>`sd = float(np.std(differences, ddof=1))` | `sd` | <details><summary>先預測，再展開</summary>3.202</details> |
| 18 | [paired_comparisons:75](../../tools/dispersion_statistics.py#L75)<br>`mean = float(np.mean(differences))` | `mean` | <details><summary>先預測，再展開</summary>-0.25</details> |
| 19 | paired_comparisons:82<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `{'A': 'I', 'B': 'B', 'n': 4, 'df': 3, 'mean_difference': 2.5, 't': 3.872983346207417, 'p_unc': 0.030466291662170977, 'p_bonf': 0.18279774997302586, 'family_size': 6, 'marginal_ci': [0.4457397432394...`<br>[1] `{'A': 'I', 'B': 'HS', 'n': 4, 'df': 3, 'mean_difference': 3.75, 't': 5.0, 'p_unc': 0.015392438073302294, 'p_bonf': 0.09235462843981376, 'family_size': 6, 'marginal_ci': [1.3631652710372193, 6.13683...`<br>[2] `{'A': 'I', 'B': 'DA', 'n': 4, 'df': 3, 'mean_difference': 3.5, 't': 4.041451884327381, 'p_unc': 0.027261854409361318, 'p_bonf': 0.1635711264561679, 'family_size': 6, 'marginal_ci': [0.7439206534443...`<br>[3] `{'A': 'B', 'B': 'HS', 'n': 4, 'df': 3, 'mean_difference': 1.25, 't': 1.4638501094227998, 'p_unc': 0.23944259863600298, 'p_bonf': 1.0, 'family_size': 6, 'marginal_ci': [-1.467530883796015, 3.9675308...`<br>[4] `{'A': 'B', 'B': 'DA', 'n': 4, 'df': 3, 'mean_difference': 1.0, 't': 0.9258200997725515, 'p_unc': 0.4228262617721025, 'p_bonf': 1.0, 'family_size': 6, 'marginal_ci': [-2.4374348818583083, 4.43743488...`<br>[5] `{'A': 'HS', 'B': 'DA', 'n': 4, 'df': 3, 'mean_difference': -0.25, 't': -0.15617376188860607, 'p_unc': 0.8858135831331021, 'p_bonf': 1.0, 'family_size': 6, 'marginal_ci': [-5.344399767922682, 4.8443...`</details> |

