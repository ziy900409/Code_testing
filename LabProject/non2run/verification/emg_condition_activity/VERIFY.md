# 條件活動計算 · 檢核

實作基線與四種錯誤突變均以合成資料執行；方法層維持暫定，不替研究者核可。

## 實作證據

```json
[
  {
    "case": "M0",
    "tests": 6,
    "exit_code": 0,
    "assertion_failures": 0,
    "errors": 0,
    "accepted": true
  },
  {
    "case": "trial_sum_instead_of_mean",
    "tests": 6,
    "exit_code": 1,
    "assertion_failures": 1,
    "errors": 0,
    "accepted": true
  },
  {
    "case": "ratio_inversion",
    "tests": 6,
    "exit_code": 1,
    "assertion_failures": 1,
    "errors": 0,
    "accepted": true
  },
  {
    "case": "zero_baseline_gate_removed",
    "tests": 6,
    "exit_code": 1,
    "assertion_failures": 1,
    "errors": 0,
    "accepted": true
  },
  {
    "case": "multiplicity_family_wrong",
    "tests": 6,
    "exit_code": 1,
    "assertion_failures": 1,
    "errors": 0,
    "accepted": true
  }
]
```

判準：M0零失敗；四種錯誤皆由既有新單元測試的assertion拒絕，非crash。
已知答案涵蓋不平衡試次、不同試次ID、完整集合、旗標排除、零分母、缺條件、單位不符、重複資料、固定增益、方向計數、獨立SciPy t區間、手算二項分布、共同人集合。

## 方法層

|決策|替代與影響證據|依賴概念judge|判定|
|---|---|---|---|
|正式正規化主指標不可估計，原RMS比值僅探索|raw-MVC候選分母不升格；正式主表明列缺口|mvc-denominator-provenance：未建立|暫定|
|人內先平均試次，再比B|錯用sum的突變被拒絕；不平衡試次合成已知答案|repeated-measures-aggregation：未建立|依使用者指示，實作通過|
|t區間、精確符號與固定96比較|獨立SciPy區間、手算二項；不同檢定估計對象分開|small-sample-paired-inference：未建立|探索|
|完整試次與既有flatline敏感度|研究stage逐格列樣本集合及共同人效果；不依結果刪人|quality-selection：未建立|探索|
|前三通道依覆蓋、notch穩定及方向一致排序|完整八通道排名與相關表保留，不用p值|exploratory-feature-selection：未建立|探索，非獨立驗證|

## 學習需求

MVC有效分母、觸發延遲漂移、小樣本區間、符號檢定估計對象及指標冗餘的judge尚未建立；來源為既有KB主線learner狀態與本專案既有EMG檢核。只列需求，不寫入研究者手寫理解。

## 合成line trace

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


## 研究者方法判定

|項目|研究者判定|
|---|---|
|本輪探索方法|待研究者判定；不阻止使用者已授權的探索執行|
