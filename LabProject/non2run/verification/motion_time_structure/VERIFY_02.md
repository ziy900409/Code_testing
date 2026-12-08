# 動作時間結構 · 工程檢核02

實作驗收與研究方法分開；方法均 PROVISIONAL。KB 的微分、濾波與剛性追蹤概念 judge 均 null，不代研究者核可。

## 執行結果

全庫 302 tests，failures=0，errors=0，exit=0。
正式18項合成檢查；15 種突變在暫存副本皆被 assertion 攔下，errors=0。
repository 套件引用同一驗收案例；數值 oracle 為獨立 BA 濾波、逐元素片段掃描及 statsmodels。
參考階段只對5項片段／時間／索引案例進行鑑別，4種突變攔截；不宣稱整條管線都有獨立參考實作。
首份 VERIFY.md 的繁中字串受 PowerShell stdin 編碼損壞，僅保留為失敗工程產物；本檔以 UTF-8 Python 檔案輸出修正，不覆寫原件。

## 方法項

| 決策 | 替代方案 | 影響範圍 | 概念／judge | 判定 |
|---|---|---|---|---|
| 三標記群XY等權質心 | 其他標記群／實體中心 | 研究區recordings/rigidity_controls | rigid-body-cluster-tracking/null | 暫定 |
| 原濾波及前向區間速度 | 其他cutoff／中央差分 | BA oracle、原生fs及邊界敏感度 | residual-analysis-cutoff、numerical-differentiation-noise/null | 暫定 |
| 固定門檻網格、最短片段／合併 | 獨立靜止真值門檻 | threshold_sensitivity及perturbation_sensitivity | speed-threshold-identifiability/待建立 | 暫定 |
| CR1與八項比較家族 | 其他小群聚方法 | 純合成statsmodels oracle；真實Score閘門未開 | clustered-within-person-inference/待建立 | 暫定 |

學習需求只留本專案：靜止真值、噪聲共模、微分邊界、時間分母與群聚模型；不更新KB，不提升status。

## 執行追蹤（render原文）

#### case `switch_nonzero_origin`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [summarize:75](../../tools/motion_time_structure.py#L75)<br>`def summarize(speed, fs, threshold, config, offset=0):` | `threshold` | 5 |
| 2 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `threshold` | 5 |
| 3 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `minimum` | 0.1 |
| 4 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `gap` | 0.05 |
| 5 | [segment_speed:65](../../tools/motion_time_structure.py#L65)<br>`moving = s > threshold` | `moving` | <details><summary>先預測，再展開</summary>`(40)`<br>[False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 6 | segment_speed:72<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(40)`<br>[False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 7 | [summarize:77](../../tools/motion_time_structure.py#L77)<br>`moving = segment_speed(s, fs, threshold, config['minimum_move_s'], config['merge_low_gap_s'])` | `moving` | <details><summary>先預測，再展開</summary>`(40)`<br>[False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 8 | [summarize:78](../../tools/motion_time_structure.py#L78)<br>`segments = [dict(state='moving' if state else 'low_speed',` | `segments` | <details><summary>先預測，再展開</summary>[0] `state`: `low_speed`<br>`raw_interval`: [13, 33]<br>`time_interval_s`: [0.13, 0.33]<br>`duration_s`: 0.2<br>`censored`: True<br>[1] `state`: `moving`<br>`raw_interval`: [33, 53]<br>`time_interval_s`: [0.33, 0.53]<br>`duration_s`: 0.2<br>`censored`: True</details> |
| 9 | summarize:81<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`low_speed_fraction`: 0.5<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`threshold_mm_s`: 5<br>`exposure_s`: 0.4<br>`moving_intervals`: 20<br>`low_speed_intervals`: 20<br>`segments`: [0] `state`: `low_speed`<br>`raw_interval`: `[13, 33]`<br>`time_interval_s`: `[0.13, 0.33]`<br>`duration_s`: 0.2<br>`censored`: True<br>[1] `state`: `moving`<br>`raw_interval`: `[33, 53]`<br>`time_interval_s`: `[0.33, 0.53]`<br>`duration_s`: 0.2<br>`censored`: True</details> |

#### case `short_gap`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [summarize:75](../../tools/motion_time_structure.py#L75)<br>`def summarize(speed, fs, threshold, config, offset=0):` | `threshold` | 5 |
| 2 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `threshold` | 5 |
| 3 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `minimum` | 0.1 |
| 4 | [segment_speed:59](../../tools/motion_time_structure.py#L59)<br>`def segment_speed(speed, fs, threshold, minimum, gap):` | `gap` | 0.05 |
| 5 | [segment_speed:65](../../tools/motion_time_structure.py#L65)<br>`moving = s > threshold` | `moving` | <details><summary>先預測，再展開</summary>`(44)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, False, False, False, False, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 6 | [segment_speed:68](../../tools/motion_time_structure.py#L68)<br>`moving[a:b] = True` | `moving` | <details><summary>先預測，再展開</summary>`(44)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 7 | segment_speed:72<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(44)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 8 | [summarize:77](../../tools/motion_time_structure.py#L77)<br>`moving = segment_speed(s, fs, threshold, config['minimum_move_s'], config['merge_low_gap_s'])` | `moving` | <details><summary>先預測，再展開</summary>`(44)`<br>[True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]</details> |
| 9 | [summarize:78](../../tools/motion_time_structure.py#L78)<br>`segments = [dict(state='moving' if state else 'low_speed',` | `segments` | <details><summary>先預測，再展開</summary>[0] `state`: `moving`<br>`raw_interval`: [7, 51]<br>`time_interval_s`: [0.07, 0.51]<br>`duration_s`: 0.44<br>`censored`: True</details> |
| 10 | summarize:81<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`low_speed_fraction`: 0<br>`moving_speed_median`: 10<br>`low_speed_fraction_status`: `COMPUTED_PROVISIONAL`<br>`moving_speed_median_status`: `COMPUTED_PROVISIONAL`<br>`threshold_mm_s`: 5<br>`exposure_s`: 0.44<br>`moving_intervals`: 44<br>`low_speed_intervals`: 0<br>`segments`: [0] `state`: `moving`<br>`raw_interval`: `[7, 51]`<br>`time_interval_s`: `[0.07, 0.51]`<br>`duration_s`: 0.44<br>`censored`: True</details> |



## 研究者判定

| 方法項 | 判定 | 日期 |
|---|---|---|
| 全部暫定方法 | | |
