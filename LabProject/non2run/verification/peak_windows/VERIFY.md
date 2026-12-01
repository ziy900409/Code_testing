# peak_windows · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[peak_windows](../../tools/peak_windows.py#L6)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 2 項已知答案／邊界檢查及 3 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`peak_windows(data, times, peak_times, before, after, fs, grid_tolerance)`
單通道 data/times=(N,) 原時間秒、peak_times=(K,) 同一已同步時間基準；before>=0/after>0 秒，fs Hz，grid_tolerance 以 samples 明示；輸出 indices=(K,2) 半開、mean/max=(K,) 與原訊號同單位。
ai-extracted 來源：plotFig_function 335–363、577–610；既有 cortex_timing。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `two_identical_peak_times`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [peak_windows:17](../../tools/peak_windows.py#L17)<br>`bounds = np.column_stack([peak_times - before, peak_times + after])` | `bounds` | `(2×2)`<br>[0.3, 0.7]<br>[0.3, 0.7] |
| 2 | [peak_windows:20](../../tools/peak_windows.py#L20)<br>`indices = np.searchsorted(times, bounds, side='left')` | `indices` | `(2×2)`<br>[3, 7]<br>[3, 7] |
| 3 | [peak_windows:23](../../tools/peak_windows.py#L23)<br>`mean = np.array([np.mean(data[lo:hi]) for lo, hi in indices])` | `mean` | <details><summary>先預測，再展開</summary>`(2)`<br>[4.5, 4.5]</details> |
| 4 | [peak_windows:24](../../tools/peak_windows.py#L24)<br>`maximum = np.array([np.max(data[lo:hi]) for lo, hi in indices])` | `maximum` | <details><summary>先預測，再展開</summary>`(2)`<br>[6, 6]</details> |
| 5 | peak_windows:25<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`indices`: `(2×2)`<br>[3, 7]<br>[3, 7]<br>`mean`: `(2)`<br>[4.5, 4.5]<br>`max`: `(2)`<br>[6, 6]<br>`bounds`: `(2×2)`<br>[0.3, 0.7]<br>[0.3, 0.7]</details> |

## 4. 執行驗收（自動產生）

| 欄位 | run | assertions | errors | skipped | exit |
|---|---:|---:|---:|---:|---:|
| 目前 repo 回歸 | 94 | 0 | 0 | 1 | 0 |
| 暫存 M0 repo | 94 | 0 | 0 | 1 | 0 |
| 暫存 M0 checks | 2 | 0 | 0 | 0 | 0 |
| 目前 checks | 2 | 0 | 0 | 0 | 0 |
| 參考已知答案子集 | 1 | 0 | 0 | 0 | 0 |

| 正式注入 | repo 新 assertion | checks 新 assertion | 新 errors repo/checks | exit repo/checks |
|---|---:|---:|---|---|
| include_right_endpoint | 1 | 1 | 0 / 0 | 1 / 1 |
| window_mean_sum | 1 | 1 | 0 / 0 | 1 / 1 |
| clip_incomplete | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：無。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.PeakWindows.test_edge_support_and_clock_rejection": {
    "exact_support_indices": [
      [
        0,
        8
      ]
    ]
  },
  "checks_catalog.PeakWindows.test_known_half_open_and_multiple_fs": {
    "indices": [
      [
        3,
        7
      ],
      [
        3,
        7
      ]
    ],
    "different_fs_indices": [
      [
        9,
        13
      ],
      [
        12,
        17
      ],
      [
        22,
        32
      ]
    ]
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | 秒窗及 formal task search 待決；新 API 不做 motion/EMG 同步，peak_times 必須由既有定義取得；peak-window-definition judge未取得 | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "short_indices": [
      [
        36,
        44
      ]
    ],
    "long_indices": [
      [
        30,
        50
      ]
    ],
    "short_max": [
      43.0
    ],
    "long_max": [
      49.0
    ],
    "legacy_fixed_ten_center": 200,
    "timestamp_center": 40
  },
  "method_approval": "NONE",
  "real_imvc_computed": false
}
```

## 6. 學習、缺件及限制

[KB-WRITES](../kb-drafts/KB-WRITES.md) 只列需求，不代寫理解／judge。
尚缺實際產出版本、此步正式參數／姿勢／時窗與研究者方法判定；真實逐通道 fs/cutoff、原始 MVC、峰窗與端到端核對未執行。
候選純函式核對另見 [CANDIDATE_CHECKS](../computation_inventory/CANDIDATE_CHECKS.json)；歷史 adaptive selector 只做靜態盤點。
初版參考／mutation 的非通過紀錄保留在 SPEC_PRECHECK／CHECKS_PRECHECK（有該檔者）；不把例外算成功。

## 7. 分支導航

[已知答案與拒絕分支](checks.py) · [完整 checks 原碼](../computation_inventory/checks_catalog.py) · [repo 測試](../../tests/test_scientific_units.py) · [替代方案](impact.py)

## 8. 研究者判定

| 項目 | 判定與依據 |
|---|---|
| M1／M2 | 待研究者填寫，未代填 |
