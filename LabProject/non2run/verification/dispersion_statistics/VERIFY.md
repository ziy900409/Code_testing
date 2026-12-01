# dispersion_statistics · 實作驗證

基線 89a4afa；事前規格 [SPEC.md](SPEC.md)；候選 2ec841e；實際執行數字由本文件產生器擷取。
SPEC 先於程式；executable checks／oracles 在程式後首次正式驗收前建立，同一agent，非獨立agent盲實作。
研究者已明確選歷史定義重現；方法judge仍暫定，這是允許附限制重現數值的範圍選擇，不代填KB理解。

## 1. 結論

實作層：合成已知答案、line trace、M0／mutation與回歸通過。檔案層：真實來源／oracle結果另存研究根目錄，方法與因果限制分列。[執行驗證 CHECKS／label_mapping_01/CHECKS／REGRESSION]

## 2. 符號

`raw_indices`＝原始半開樣本界限；fs＝來源Hz；xy＝M2−finger原XY；area＝長度²；matrix＝人×I/B/HS/DA的試次均值；F／p／效果量依明示方法。

## 3. 合成line trace（工具原文）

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

## 4. 執行驗證

| run | tests | assertions | errors | skips | exit |
|---|---:|---:|---:|---:|---:|
| M0 repo importers | 8 | 0 | 0 | 0 | 0 |
| M0 independent checks | 5 | 0 | 0 | 0 | 0 |
| current full regression | 117 | 0 | 0 | 1 | 0 |

| mutation | repo new assertion | checks new assertion | repo/checks new errors | repo/checks exit |
|---|---:|---:|---|---|
| trial_sum_not_mean | 1 | 0 | 0 / 0 | 1 / 0 |
| missing_trial_silently_allowed | 1 | 0 | 0 / 0 | 1 / 0 |
| subjects_conditions_exchanged | 1 | 1 | 0 / 0 | 1 / 1 |
| paired_test_as_independent | 1 | 1 | 0 / 0 | 1 / 1 |
| bonferroni_omitted | 1 | 1 | 0 / 0 | 1 / 1 |
| subject_pairing_reversed | 0 | 1 | 0 / 0 | 0 / 1 |

M0 reds按test ID扣除；errors／crash不算kill。repo欄為所有import新模組的test_task_dispersion；完整repo另列。
初版浮點atol=0及未關NPZ的harness失敗留 IMPLEMENTATION_PRECHECK；按既定1e-10及context manager修正，不計為科學缺陷或mutation kill。
原reader只認nominal欄名的真實preflight失敗另留舊研究階段，固定候選Vicon映射增量驗收見label_mapping_01；舊CHECKS／trace保持。

```json
{
  "new_task_dispersion.Checks.test_covariance_and_geometry_hand_answer": {
    "eigenvalues": [
      2.6666666666666665,
      0.6666666666666666
    ],
    "area": 25.143213204230314,
    "ratio": 2.0
  },
  "new_task_dispersion.Checks.test_exact_raw_indices": {
    "raw_indices": [
      2,
      202
    ],
    "n": 200
  },
  "new_task_dispersion.Checks.test_filter_ba_oracle_and_subtraction": {
    "max_ba_error": 1.7763568394002505e-15,
    "reported_area": 18.91185867932975,
    "geometry_area": 18.951324160713995
  },
  "new_dispersion_statistics.Checks.test_anova_ss_f_and_df": {
    "SS": 35.1875,
    "F": 5.686868686868687,
    "p": 0.018304420994724093,
    "df1": 3,
    "df2": 9
  },
  "new_dispersion_statistics.Checks.test_every_pair_preserves_pairing_family_and_ci": {
    "A": "I",
    "B": "B",
    "n": 4,
    "df": 3,
    "mean_difference": 2.5,
    "t": 3.872983346207417,
    "p_unc": 0.030466291662170977,
    "p_bonf": 0.18279774997302586,
    "family_size": 6,
    "marginal_ci": [
      0.4457397432394794,
      4.554260256760521
    ],
    "simultaneous_ci": [
      -1.5224440155859975,
      6.5224440155859975
    ],
    "confidence": 0.95,
    "paired_dz": 1.9364916731037085,
    "paired_dz_ci": null,
    "effect_definition": "paired dz diagnostic; historical pairwise default hedges is separately retained"
  }
}
```

## 5. 方法／impact

| 決策 | 替代 | impact | judge／判定 |
|---|---|---|---|
| 原濾波與5.99報告／2.45畫圖 | 新係數／新前處理 | 下方IMPACT | 使用者選歷史重現；方法judge暫定 |
| 人內試次等權／每任務Bonferroni family6 | leaf加權／跨任務family12 | 下方IMPACT | 使用者選歷史重現；群組等同性限制保留 |

```json
{
  "assumptions": "Invented complete matrix; family12 is an alternative, not the selected per-task protocol.",
  "family6_p": 0.18279774997302586,
  "family12_p": 0.3655954999460517,
  "difference_mean": 2.5,
  "method_judge": "PROVISIONAL"
}
```

## 6. 限制與研究者判定

原統計runtime未證實；不同儀器的原XY物理可比性／模型適用性不由軟體驗收證明；20秒／Vicon data起點是新確認，故不宣稱與舊15秒／其他起點數值完全相同。
數值可解讀為本次明示歷史定義與新確認窗／起點下的重現，不能以面積較小直接判表現較好。
KB需求見 verification/kb-drafts；沒有替研究者寫理解或更新status.judge。
| 項目 | 研究者判定 |
|---|---|
| 方法judge | 待研究者；範圍選擇不代填整體核可 |
