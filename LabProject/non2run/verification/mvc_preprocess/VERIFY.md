# mvc_preprocess · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[rectify](../../tools/mvc_preprocess.py#L6)、[moving_stats](../../tools/mvc_preprocess.py#L10)、[trial_maximum](../../tools/mvc_preprocess.py#L29)、[across_trials](../../tools/mvc_preprocess.py#L33)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 3 項已知答案／邊界檢查及 5 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`rectify(data); moving_stats(data, fs, window_seconds, overlap); trial_maximum(data); across_trials(maxima)`
所有 data=(N,C)，maxima=(trials,C)，N/C/trials>0；同一 data 必須已具共用 fs，非同步通道須各自 (N,1) 呼叫；rectify／窗 mean／RMS 同輸入單位，maximum=(C,)。
ai-extracted 來源：EMG_function 130–226、454–483；non2run_emg_processing 110/167。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `signed_tiny_signal`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | rectify:7<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(4×1)`<br>[3]<br>[4]<br>[0]<br>[12]</details> |
| 2 | [moving_stats:15](../../tools/mvc_preprocess.py#L15)<br>`width = int(window_seconds * fs)` | `width` | 2 |
| 3 | [moving_stats:16](../../tools/mvc_preprocess.py#L16)<br>`step = int(width * (1 - overlap))` | `step` | 1 |
| 4 | [moving_stats:19](../../tools/mvc_preprocess.py#L19)<br>`starts = np.arange(0, len(data) - width + 1, step, dtype=int)` | `starts` | `(3)`<br>[0, 1, 2] |
| 5 | [moving_stats:21](../../tools/mvc_preprocess.py#L21)<br>`mean = np.mean(windows, axis=1)` | `mean` | <details><summary>先預測，再展開</summary>`(3×1)`<br>[3.5]<br>[2]<br>[6]</details> |
| 6 | [moving_stats:22](../../tools/mvc_preprocess.py#L22)<br>`rms = np.sqrt(np.mean(np.square(windows), axis=1))` | `rms` | <details><summary>先預測，再展開</summary>`(3×1)`<br>[3.536]<br>[2.828]<br>[8.485]</details> |
| 7 | moving_stats:25<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`mean`: `(3×1)`<br>[3.5]<br>[2]<br>[6]<br>`rms`: `(3×1)`<br>[3.536]<br>[2.828]<br>[8.485]<br>`starts`: `(3)`<br>[0, 1, 2]<br>`width`: 2<br>`step`: 1<br>`discarded`: 0</details> |
| 8 | rectify:7<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(2×1)`<br>[3]<br>[4]</details> |
| 9 | trial_maximum:30<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1)`<br>[4]</details> |
| 10 | trial_maximum:30<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1)`<br>[12]</details> |
| 11 | across_trials:34<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1)`<br>[12]</details> |

## 4. 執行驗收（自動產生）

| 欄位 | run | assertions | errors | skipped | exit |
|---|---:|---:|---:|---:|---:|
| 目前 repo 回歸 | 94 | 0 | 0 | 1 | 0 |
| 暫存 M0 repo | 94 | 0 | 0 | 1 | 0 |
| 暫存 M0 checks | 3 | 0 | 0 | 0 | 0 |
| 目前 checks | 3 | 0 | 0 | 0 | 0 |
| 參考已知答案子集 | 2 | 0 | 0 | 0 | 0 |

| 正式注入 | repo 新 assertion | checks 新 assertion | 新 errors repo/checks | exit repo/checks |
|---|---:|---:|---|---|
| omit_rectification | 1 | 2 | 0 / 0 | 1 / 1 |
| window_sum | 1 | 2 | 0 / 0 | 1 / 1 |
| mean_square_not_rms | 1 | 2 | 0 / 0 | 1 / 1 |
| point_minimum | 1 | 1 | 0 / 0 | 1 / 1 |
| cross_trial_minimum | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：無。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.MvcPreprocess.test_pulse_plateau_sine_and_order": {
    "single_point": 8.0,
    "pulse_window_max": 4.0,
    "sine_rms": 0.7071067811865476,
    "rectify_before": 1.0,
    "rectify_after": 0.0
  },
  "checks_catalog.MvcPreprocess.test_small_arrays": {
    "mean": [
      [
        3.5
      ],
      [
        2.0
      ],
      [
        6.0
      ]
    ],
    "rms": [
      [
        3.5355339059327378
      ],
      [
        2.8284271247461903
      ],
      [
        8.48528137423857
      ]
    ],
    "width": 2,
    "step": 1
  },
  "checks_catalog.MvcPreprocess.test_tail_and_invalid": {
    "discarded": 1
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | 原 fs 帶通→notch→abs→低通→resample 的 MVC lowpass 路徑；moving/RMS 在 resample 後，沒有新重取樣；window/overlap/最大定義尚待 MVC provenance judge | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "point_max": [
      8.0
    ],
    "window_mean_max": 4.0,
    "window_rms_max": 5.656854249492381,
    "rectification_order_mean_difference": 0.601649359437954,
    "overlap_rows": [
      5,
      9,
      81
    ]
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
