#### case `mixed_directions`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [describe_ratios:112](../../tools/emg_condition_activity.py#L112)<br>`n = len(d)` | `n` | 4 |
| 2 | [describe_ratios:113](../../tools/emg_condition_activity.py#L113)<br>`up = int(np.sum(d > 0)) if directions is None else list(directions).count('increase')` | `up` | 2 |
| 3 | [describe_ratios:114](../../tools/emg_condition_activity.py#L114)<br>`down = int(np.sum(d < 0)) if directions is None else list(directions).count('decrease')` | `down` | 1 |
| 4 | [describe_ratios:115](../../tools/emg_condition_activity.py#L115)<br>`equal = n-up-down` | `equal` | 1 |
| 5 | [describe_ratios:127](../../tools/emg_condition_activity.py#L127)<br>`half = stats.t.ppf(.975, n-1)*d.std(ddof=1)/np.sqrt(n)` | `half` | <details><summary>先預測，再展開</summary>2.054</details> |
| 6 | [describe_ratios:130](../../tools/emg_condition_activity.py#L130)<br>`p = float(stats.binomtest(up, up+down, p=.5, alternative='two-sided').pvalue)` | `p` | <details><summary>先預測，再展開</summary>1</details> |
| 7 | describe_ratios:136<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`n`: 4<br>`increased`: 2<br>`decreased`: 1<br>`exact_equal`: 1<br>`direction_consistency`: 0.5<br>`mean_log2_ratio`: 0.5<br>`median_log2_ratio`: 0.5<br>`q1_log2_ratio`: -0.25<br>`q3_log2_ratio`: 1.25<br>`min_log2_ratio`: -1<br>`max_log2_ratio`: 2<br>`ci_low`: -1.554<br>`ci_high`: 2.554<br>`p_sign`: 1<br>`p_sign_bonferroni`: 1<br>`ci_status`: `POINTWISE_T_EXPLORATORY`<br>`geometric_ratio`: 1.414<br>`ratio_ci_low`: 0.3405<br>`ratio_ci_high`: 5.874<br>`ci_crosses_zero`: True</details> |

#### case `positive_directions`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [describe_ratios:112](../../tools/emg_condition_activity.py#L112)<br>`n = len(d)` | `n` | 4 |
| 2 | [describe_ratios:113](../../tools/emg_condition_activity.py#L113)<br>`up = int(np.sum(d > 0)) if directions is None else list(directions).count('increase')` | `up` | 4 |
| 3 | [describe_ratios:114](../../tools/emg_condition_activity.py#L114)<br>`down = int(np.sum(d < 0)) if directions is None else list(directions).count('decrease')` | `down` | 0 |
| 4 | [describe_ratios:115](../../tools/emg_condition_activity.py#L115)<br>`equal = n-up-down` | `equal` | 0 |
| 5 | [describe_ratios:127](../../tools/emg_condition_activity.py#L127)<br>`half = stats.t.ppf(.975, n-1)*d.std(ddof=1)/np.sqrt(n)` | `half` | <details><summary>先預測，再展開</summary>0.4926</details> |
| 6 | [describe_ratios:130](../../tools/emg_condition_activity.py#L130)<br>`p = float(stats.binomtest(up, up+down, p=.5, alternative='two-sided').pvalue)` | `p` | <details><summary>先預測，再展開</summary>0.125</details> |
| 7 | describe_ratios:136<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`n`: 4<br>`increased`: 4<br>`decreased`: 0<br>`exact_equal`: 0<br>`direction_consistency`: 1<br>`mean_log2_ratio`: 0.375<br>`median_log2_ratio`: 0.3<br>`q1_log2_ratio`: 0.175<br>`q3_log2_ratio`: 0.5<br>`min_log2_ratio`: 0.1<br>`max_log2_ratio`: 0.8<br>`ci_low`: -0.1176<br>`ci_high`: 0.8676<br>`p_sign`: 0.125<br>`p_sign_bonferroni`: 1<br>`ci_status`: `POINTWISE_T_EXPLORATORY`<br>`geometric_ratio`: 1.297<br>`ratio_ci_low`: 0.9217<br>`ratio_ci_high`: 1.825<br>`ci_crosses_zero`: True</details> |

