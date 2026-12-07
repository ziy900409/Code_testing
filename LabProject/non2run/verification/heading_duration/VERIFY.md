# heading_duration · 實作檢核

## 1. 結論

實作層：合成已知答案與獨立 oracle 通過；方法層：PROVISIONAL，沒有代研究者核可。
依據為 [M0／突變原始紀錄](../performance_motion/evidence_02/CHECKS.json)；失敗的第一輪驗收保留在 evidence_01，不改寫。
M0 repo=28項、assertion=0、errors=0；每種突變都由 repo assertion 及受控 checks FAIL 揭露。
omit_centering 另有舊／新測試的 errors，分欄記錄，不把例外當 kill；獨立 checks 先驗模型狀態，沒有以 crash 冒充成功。

## 2. 單元與規格

heading：四點原生座標→mm²；對比：每人條件平均→B−C原單位；一致性：逐試次成績→sample SD；模型：同一有效集合→FE／CR1。
定義、單位、界限、容差及方法項見本單元規格，總入口見 [ANALYSIS_SPEC](../performance_motion/ANALYSIS_SPEC.md)。

## 3. 執行追蹤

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



## 4. 已執行 checks

```text
PASS full_window samples=7500
PASS yaw_complex_oracle max_error=1.199040866595169e-14
PASS scale_squared ratio=100.00000000000004
```

| 突變 | repo assertion | repo errors | checks FAIL | checks errors | assertion揭露 |
|---|---:|---:|---:|---:|---|
| yaw_sign | 2 | 0 | 1 | 0 | True |
| short_150_window | 2 | 0 | 1 | 0 | True |
| length_not_squared | 1 | 0 | 1 | 0 | True |
| reverse_contrast | 2 | 0 | 1 | 0 | True |
| condition_sum | 1 | 0 | 1 | 0 | True |
| wrong_repeat_ddof | 2 | 0 | 1 | 0 | True |
| single_trial_zero | 3 | 0 | 1 | 0 | True |
| omit_centering | 3 | 2 | 1 | 0 | True |
| omit_CR1_correction | 3 | 0 | 1 | 0 | True |

## 5. 方法項與影響

| 決策 | 替代方案 | 合成影響實測 | 依賴概念 | status.judge | 判定 |
|---|---|---|---|---|---|
| 移除水平yaw | 全域XY | IMPACT.json heading_area / global_xy_area | 座標與估計對象 | 未建立 | 暫定 |
| 面積係數5.99 | 6 | IMPACT.json area_factor_5_99 / area_factor_6 | covariance橢圓 | 未建立 | 暫定 |
| 跨試次ddof=1 | ddof=0 | IMPACT.json score_repeat_sd_ddof1 / mistaken_ddof0 | 樣本SD | 未建立 | 暫定 |
| 受試者等權 | 按錄製加權 | IMPACT.json subject_equal_mean_difference / mistaken_recording_weighted_difference | 配對估計對象 | 未建立 | 暫定 |

影響數值只在 [IMPACT.json](../performance_motion/IMPACT.json)，由 impact.py 執行；為假設的合成軌跡，不是實測人體合理範圍。[執行驗證 checks.py]

## 6. 學習需求與研究者判定

yaw不代表完整3D姿態、時間SD與跨試次SD不同、群聚CR1的小樣本近似、不劣性margin須有獨立依據。只留本專案，不寫其他KB、不提升judge。

| 項目 | 研究者判定 |
|---|---|
| 方法適用性 | |
| 研究假設 | |
