# 四任務探索 · 實作層檢核

本單元沒有替研究者核可方法或填寫理解。真實資料、實際納入與結果只在研究區。
新增duration組裝與joint模型已執行合成檢查；舊角度／統計單元不重跑證據產生器。

## 已執行回歸

| 範圍 | 測試數 | 退出碼 |
|---|---:|---:|
| test_asymmetry_exploration.py | 10 | 0 |
| test_finger*.py | 26 | 0 |

## 暫存副本突變

| 注入錯誤 | 退出碼 | assertion failures | errors |
|---|---:|---:|---:|
| M0 | 0 | 0 | 0 |
| shorten_long_window | 1 | 2 | 0 |
| ignore_fourth_marker | 1 | 3 | 0 |
| first_trial_instead_of_mean | 1 | 1 | 0 |
| omit_emg_centering | 1 | 1 | 0 |
| omit_product_term | 1 | 1 | 0 |
| include_boolean_measurements | 1 | 1 | 0 |

各突變只改暫存tools副本，M0沒有紅燈。Crash不算殺死突變；原始輸出見CHECKS.json。

## 合成影響量

```json
[
  {
    "seconds": 20,
    "mean_angle": 29.999999999999996,
    "sd_angle": 3.552713678800501e-15,
    "original_indices": [
      0,
      2000
    ],
    "basis": "Assumed synthetic two-posture sequence."
  },
  {
    "seconds": 150,
    "mean_angle": 82.00000000000003,
    "sd_angle": 20.39290460264142,
    "original_indices": [
      0,
      15000
    ],
    "basis": "Assumed synthetic two-posture sequence."
  }
]
```

上述兩段姿勢與切換時間皆為假設，非真實受試者數值。

## 執行追蹤

#### case `explicit_long_task`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [duration_angles:82](../../tools/asymmetry_exploration.py#L82)<br>`raw, residual = p[lo:hi].copy(), r[lo:hi].copy()` | `raw` | `(15000×4×3)` range [0, 4] |
| 2 | [duration_angles:89](../../tools/asymmetry_exploration.py#L89)<br>`filtered = np.empty_like(raw)` | `filtered` | `(15000×4×3)` range [0, 0] |
| 3 | [duration_angles:92](../../tools/asymmetry_exploration.py#L92)<br>`filtered[:, marker, coordinate] = zero_phase(` | `filtered` | `(15000×4×3)` range [0, 1] |
| 4 | [duration_angles:92](../../tools/asymmetry_exploration.py#L92)<br>`filtered[:, marker, coordinate] = zero_phase(` | `filtered` | `(15000×4×3)` range [0, 3] |
| 5 | [duration_angles:92](../../tools/asymmetry_exploration.py#L92)<br>`filtered[:, marker, coordinate] = zero_phase(` | `filtered` | `(15000×4×3)` range [0, 4] |
| 6 | [duration_angles:94](../../tools/asymmetry_exploration.py#L94)<br>`u, v = filtered[:, 1]-filtered[:, 0], filtered[:, 3]-filtered[:, 2]` | `u` | <details><summary>先預測，再展開</summary>`(15000×3)` range [0, 1]</details> |
| 7 | [duration_angles:94](../../tools/asymmetry_exploration.py#L94)<br>`u, v = filtered[:, 1]-filtered[:, 0], filtered[:, 3]-filtered[:, 2]` | `v` | <details><summary>先預測，再展開</summary>`(15000×3)` range [0, 1]</details> |
| 8 | [duration_angles:95](../../tools/asymmetry_exploration.py#L95)<br>`angles = angle_between(u, v)` | `angles` | <details><summary>先預測，再展開</summary>`(15000)` range [45, 45]</details> |
| 9 | duration_angles:98<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`raw`: `(15000×4×3)` range [0, 4]<br>`residuals`: `(15000×4)` range [0, 0]<br>`filtered`: `(15000×4×3)` range [0, 4]<br>`angles`: `(15000)` range [45, 45]<br>`u`: `(15000×3)` range [0, 1]<br>`v`: `(15000×3)` range [0, 1]<br>`sos`: `(1×6)`<br>[0.09723, 0.1945, 0.09723, 1, -0.9453, 0.3342]<br>`raw_indices`: [0, 15000]<br>`mean_angle`: 45<br>`sd_angle`: 0</details> |



## 方法項

| 項目 | 決策／替代 | 影響範圍 | 狀態 |
|---|---|---|---|
| 正式窗 | GridShot150秒、其餘20秒／錯用同窗 | IMPACT.json | 研究者明示窗長；來源起點限制保留 |
| 角度 | MR四點3D／解剖平面角 | 已知角、第四點、旋轉、20秒逐array一致 | 幾何定義明示；生理與filter方法暫定 |
| 模型 | 人內／間REML+產品／混合人內間或漏產品 | block-REML oracle、centering與產品突變 | 暫定，小群組Wald限制 |
| EMG | 來源可追溯舊表／原始重算 | 同集合重算，160比較固定家族 | 探索來源獲授權；單位、同步、MVC與生理解讀暫定 |
| 中介 | 係數差／因果間接效果 | 僅保留同樣本baseline與joint係數 | 不作因果中介判定 |

## 學習需求與研究者判定

[待建立概念](kb-drafts/KB-WRITES.md)；方法judge未提升。研究者判定欄保留空白。
| 方法項 | 研究者判定 |
|---|---|
| 正式方法適切性 | |

## 增量缺陷修正

首次工作簿組裝遇到openpyxl EmptyCell無coordinate；改用明示列欄座標並新增缺值／公式合成測試。
retry紀錄曾早於目的地初始化而拒絕啟動；已調整順序並新增保留前次bytes的合成入口測試。
未完成研究目錄不覆寫；修正後使用新研究目錄。
