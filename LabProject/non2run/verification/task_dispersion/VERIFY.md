# task_dispersion · 實作驗證

基線 89a4afa；事前規格 [IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md)；候選 2ec841e；實際執行數字由本文件產生器擷取。
SPEC 先於程式；executable checks／oracles 在程式後首次正式驗收前建立，同一agent，非獨立agent盲實作。
研究者已明確選歷史定義重現；方法judge仍暫定，這是允許附限制重現數值的範圍選擇，不代填KB理解。

## 1. 結論

實作層：合成已知答案、line trace、M0／mutation與回歸通過。檔案層：真實來源／oracle結果另存研究根目錄，方法與因果限制分列。[執行驗證 CHECKS／label_mapping_01/CHECKS／REGRESSION]

## 2. 符號

`raw_indices`＝原始半開樣本界限；fs＝來源Hz；xy＝M2−finger原XY；area＝長度²；matrix＝人×I/B/HS/DA的試次均值；F／p／效果量依明示方法。

## 3. 合成line trace（工具原文）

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

## 4. 執行驗證

| run | tests | assertions | errors | skips | exit |
|---|---:|---:|---:|---:|---:|
| M0 repo importers | 8 | 0 | 0 | 0 | 0 |
| M0 independent checks | 5 | 0 | 0 | 0 | 0 |
| current full regression | 117 | 0 | 0 | 1 | 0 |

| mutation | repo new assertion | checks new assertion | repo/checks new errors | repo/checks exit |
|---|---:|---:|---|---|
| start_off_by_one | 1 | 1 | 0 / 0 | 1 / 1 |
| invalid_residual_ignored | 1 | 0 | 0 / 0 | 1 / 0 |
| population_covariance | 2 | 2 | 0 / 0 | 1 / 1 |
| inverse_axis_ratio | 1 | 1 | 0 / 0 | 1 / 1 |
| filter_cutoff_not_forwarded | 0 | 1 | 0 / 0 | 0 / 1 |
| relative_addition | 1 | 1 | 0 / 0 | 1 / 1 |
| lost_failed_expected_job | 1 | 0 | 0 / 0 | 1 / 0 |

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
  "assumptions": "Invented four-point coordinates, not study values.",
  "area_radius_245": 25.143213204230314,
  "area_radius_250": 26.179938779914945,
  "historical_reported_area": 25.090853326670484,
  "ratio_unchanged": true,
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
