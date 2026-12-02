# 人內／人間統計 · VERIFY

基線 eb0f80e；研究者本輪定義與限制見 SPEC；KB origin/main 本輪fetch，judge未提升。

## 1. 結論

實作層：新合成判準與獨立函式庫核對通過；真實代表、全批、來源及模型核對見研究目錄新封存。方法層維持暫定，沒有代填研究者理解或judge。

## 2. 符號

`u=I2−I1, v=M2−M1, theta=3D degrees; theta_W=條件角度−個人平均; theta_B=個人平均−總平均; beta_W=Score/degree`。

## 3. 合成執行追蹤（工具原文）

#### case `invented_equal_trial_means`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [aggregate_pairs:26](../../tools/finger_angle_statistics.py#L26)<br>`result = []` | `result` | <details><summary>先預測，再展開</summary>[]</details> |
| 2 | [aggregate_pairs:28](../../tools/finger_angle_statistics.py#L28)<br>`row = dict(subject=subject,condition=condition,n_trials=len(group),trials=sorted(group.trial.tolist()))` | `row` | <details><summary>先預測，再展開</summary>`subject`: `invented`<br>`condition`: `I`<br>`n_trials`: 2<br>`trials`: [a, b]</details> |
| 3 | [aggregate_pairs:29](../../tools/finger_angle_statistics.py#L29)<br>`for endpoint in ENDPOINTS:` | `endpoint` | `mean_angle` |
| 4 | [aggregate_pairs:32](../../tools/finger_angle_statistics.py#L32)<br>`vals = group[endpoint].to_numpy(dtype=float)` | `vals` | `(2)`<br>[10, 30] |
| 5 | [aggregate_pairs:34](../../tools/finger_angle_statistics.py#L34)<br>`row[endpoint] = float(np.mean(vals)) if np.isfinite(vals).all() else None` | `row` | <details><summary>先預測，再展開</summary>`subject`: `invented`<br>`condition`: `I`<br>`n_trials`: 2<br>`trials`: [a, b]<br>`mean_angle`: 20</details> |
| 6 | [aggregate_pairs:29](../../tools/finger_angle_statistics.py#L29)<br>`for endpoint in ENDPOINTS:` | `endpoint` | `sd_angle` |
| 7 | [aggregate_pairs:32](../../tools/finger_angle_statistics.py#L32)<br>`vals = group[endpoint].to_numpy(dtype=float)` | `vals` | `(2)`<br>[1, 3] |
| 8 | [aggregate_pairs:34](../../tools/finger_angle_statistics.py#L34)<br>`row[endpoint] = float(np.mean(vals)) if np.isfinite(vals).all() else None` | `row` | <details><summary>先預測，再展開</summary>`subject`: `invented`<br>`condition`: `I`<br>`n_trials`: 2<br>`trials`: [a, b]<br>`mean_angle`: 20<br>`sd_angle`: 2</details> |
| 9 | [aggregate_pairs:29](../../tools/finger_angle_statistics.py#L29)<br>`for endpoint in ENDPOINTS:` | `endpoint` | `Score` |
| 10 | [aggregate_pairs:32](../../tools/finger_angle_statistics.py#L32)<br>`vals = group[endpoint].to_numpy(dtype=float)` | `vals` | `(2)`<br>[20, 40] |
| 11 | [aggregate_pairs:34](../../tools/finger_angle_statistics.py#L34)<br>`row[endpoint] = float(np.mean(vals)) if np.isfinite(vals).all() else None` | `row` | <details><summary>先預測，再展開</summary>`subject`: `invented`<br>`condition`: `I`<br>`n_trials`: 2<br>`trials`: [a, b]<br>`mean_angle`: 20<br>`sd_angle`: 2<br>`Score`: 30</details> |
| 12 | [aggregate_pairs:29](../../tools/finger_angle_statistics.py#L29)<br>`for endpoint in ENDPOINTS:` | `endpoint` | `accuracy` |
| 13 | [aggregate_pairs:32](../../tools/finger_angle_statistics.py#L32)<br>`vals = group[endpoint].to_numpy(dtype=float)` | `vals` | `(2)`<br>[0.5, 0.7] |
| 14 | [aggregate_pairs:34](../../tools/finger_angle_statistics.py#L34)<br>`row[endpoint] = float(np.mean(vals)) if np.isfinite(vals).all() else None` | `row` | <details><summary>先預測，再展開</summary>`subject`: `invented`<br>`condition`: `I`<br>`n_trials`: 2<br>`trials`: [a, b]<br>`mean_angle`: 20<br>`sd_angle`: 2<br>`Score`: 30<br>`accuracy`: 0.6</details> |
| 15 | [aggregate_pairs:29](../../tools/finger_angle_statistics.py#L29)<br>`for endpoint in ENDPOINTS:` | `endpoint` | `hitcount` |
| 16 | [aggregate_pairs:32](../../tools/finger_angle_statistics.py#L32)<br>`vals = group[endpoint].to_numpy(dtype=float)` | `vals` | `(2)`<br>[3, 5] |
| 17 | [aggregate_pairs:34](../../tools/finger_angle_statistics.py#L34)<br>`row[endpoint] = float(np.mean(vals)) if np.isfinite(vals).all() else None` | `row` | <details><summary>先預測，再展開</summary>`subject`: `invented`<br>`condition`: `I`<br>`n_trials`: 2<br>`trials`: [a, b]<br>`mean_angle`: 20<br>`sd_angle`: 2<br>`Score`: 30<br>`accuracy`: 0.6<br>`hitcount`: 4</details> |
| 18 | [aggregate_pairs:29](../../tools/finger_angle_statistics.py#L29)<br>`for endpoint in ENDPOINTS:` | `endpoint` | `heading_area` |
| 19 | [aggregate_pairs:35](../../tools/finger_angle_statistics.py#L35)<br>`result.append(row)` | `result` | <details><summary>先預測，再展開</summary>[0] `subject`: `invented`<br>`condition`: `I`<br>`n_trials`: 2<br>`trials`: [a, b]<br>`mean_angle`: 20<br>`sd_angle`: 2<br>`Score`: 30<br>`accuracy`: 0.6<br>`hitcount`: 4</details> |
| 20 | aggregate_pairs:36<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[0] `subject`: `invented`<br>`condition`: `I`<br>`n_trials`: 2<br>`trials`: [a, b]<br>`mean_angle`: 20<br>`sd_angle`: 2<br>`Score`: 30<br>`accuracy`: 0.6<br>`hitcount`: 4</details> |


#### case `invented_within_between_REML`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [fit_association:65](../../tools/finger_angle_statistics.py#L65)<br>`x = design.to_numpy(dtype=float)` | `x` | `(64×3)` range [-8.25, 8.25] |
| 2 | [fit_association:78](../../tools/finger_angle_statistics.py#L78)<br>`covariance = np.asarray(fit.cov_params())[:x.shape[1],:x.shape[1]]` | `covariance` | `(3×3)`<br>[5.449, 6.202e-33, 4.09e-16]<br>[-5.81e-18, 0.01713, 3.214e-19]<br>[6.358e-16, 3.214e-18, 0.2119] |
| 3 | [fit_association:83](../../tools/finger_angle_statistics.py#L83)<br>`parameters = np.asarray(fit.fe_params)` | `parameters` | <details><summary>先預測，再展開</summary>`(3)`<br>[65.44, 2.474, -0.9941]</details> |
| 4 | [fit_association:86](../../tools/finger_angle_statistics.py#L86)<br>`se = np.sqrt(np.diag(covariance))` | `se` | <details><summary>先預測，再展開</summary>`(3)`<br>[2.334, 0.1309, 0.4604]</details> |
| 5 | [fit_association:91](../../tools/finger_angle_statistics.py#L91)<br>`ratio = float(np.asarray(fit.cov_re)[0,0]/fit.scale)` | `ratio` | <details><summary>先預測，再展開</summary>17.13</details> |



## 4. 執行檢查

| 欄位 | tests | assertion | errors | exit |
|---|---:|---:|---:|---:|
| M0 repo | 13 | 0 | 0 | 0 |
| M0 checks | 7 | 0 | 0 | 0 |
| 全回歸 | 149 | 0 | 0 | 0 |



| mutation | repo新assertions | checks新assertions | repo/checks errors | repo/checks exit |
|---|---:|---:|---|---|
| pooled_instead_within | 3 | 3 | 0 / 0 | 1 / 1 |
| wrong_trial_mean | 1 | 1 | 0 / 0 | 1 / 1 |
| narrow_ci | 1 | 2 | 0 / 0 | 1 / 1 |
| omit_between | 3 | 4 | 0 / 0 | 1 / 1 |
| ignore_nonconvergence | 1 | 1 | 0 / 0 | 1 / 1 |
| wrong_contrast_adjustment | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds按test ID扣除；crash/error不是成功揭露。前版pair_by_position有error而非assertion，未當通過；初版與中間ACCEPTANCE原樣保留。

另有IO_INCREMENT：通道decoder-surrogate造成UTF-8序列化失敗；可逆JSON escape、metadata結構及拒絕覆寫三類mutation各由assertion揭露。AST證明角度/模型數值步驟未改，原研究INCOMPLETE保留，recovery逐bytes接續，不重算角度/模型。

統計彙整的主要完整性欄僅angle/Score，次要缺值只阻擋自身endpoint；此規則在真實角度前固定，trace_accepted與原trace差異見TRACE_DIFF/TRACE_INCREMENT，合成平均與集合不變。

角度採SciPy cosine distance/BA filtfilt/scalar atan2；統計採手算人內斜率/獨立block GLS與一維REML profile，Wald CI與多重比較另驗。[執行驗證 checks.py、ACCEPTANCE_ACCEPTED.json]

SPEC先寫，repo判準先於實作；暫存解析參考數值子集鑑別及獨立check module在實作後、真實角度前完成；同agent，不宣稱盲實作。SPEC_REFERENCE只驗數值子集，不等同完整來源契約。

## 5. 方法與impact

| 決策 | 替代 | impact | 概念／judge | 判定 |
|---|---|---|---|---|
| 四點3D時間mean、既有截窗後濾波 | 最大角/忽略第四點/先濾整段 | 下方IMPACT | marker-segment-angle未建立；residual-analysis-cutoff=null | 研究量按使用者，生理與方法暫定 |
| 人內/間分解、REML/Wald、條件調整分列 | pooled/小樣本校正/只挑顯著 | 下方IMPACT | repeated-measures-association等未建立 | 暫定；非因果 |

```json

{
  "assumption": "All subjects, scores and geometry are invented.",
  "pooled_slope": -0.47017570661398805,
  "within_slope": 2.473828471140432,
  "between_slope": -0.9940932478773414,
  "condition_adjusted_within": 3.277966546734563,
  "normal95_halfwidth": 0.2565210073678005,
  "illustrative_t_groups_minus_one_halfwidth": 0.2789651181824869,
  "illustrative_t_is_not_a_validated_small_sample_MixedLM_correction": true,
  "equal_trial_mean_example": 20,
  "unequal_example_weights": [
    1,
    3
  ],
  "unequal_weight_mean_example": 25
}

```

## 6. 學習與缺件

見 ../finger_angle_score_execution/KB-NEEDS.md；不改只收NTSU的KB queue，不代寫理解。貼點、計分時間戳、Score算法、歷史runtime及EMG/MVC具體缺件留研究報告。

來源預檢缺表現值/手指無效後、未看角度結果前，依使用者有效配對指示明列缺失規則；不宣稱規則在未知缺值時已預註冊。

## 7. 導航

[SPEC](SPEC.md) · [checks](checks.py) · [impact](impact.py)；真實值/CI/例外/圖只在研究目錄。

## 8. 研究者判定

| 項 | 判定與依據 |
|---|---|
| 方法judge／生理解讀 | 待研究者填寫，未代填 |
