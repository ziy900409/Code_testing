# window_summary · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[describe](../../tools/window_summary.py#L6)、[block_means](../../tools/window_summary.py#L12)、[event_summary](../../tools/window_summary.py#L25)、[group_means](../../tools/window_summary.py#L32)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 3 項已知答案／邊界檢查及 4 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`describe(data); block_means(data, fs, seconds, tail); event_summary(means, maxima); group_means(values, keys)`
data/means/maxima=(N,C) 同指標單位；describe 每通道 mean/min/max/std；block 輸出 (blocks,C) 及 starts/discarded；event mean=事件窗mean之mean、max=事件窗max之max；keys 長度N，依首次出現順序等權群組 mean。
ai-extracted 來源：non3run_LargeFlick 341、407、493、515；plotFig 361–407；Statistic_table 86、147。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `invented_blocks_and_groups`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | describe:8<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`mean`: `(2)`<br>[2, 6]<br>`min`: `(2)`<br>[1, 4]<br>`max`: `(2)`<br>[3, 8]<br>`std`: `(2)`<br>[1, 2]</details> |
| 2 | [block_means:14](../../tools/window_summary.py#L14)<br>`width = int(fs * seconds)` | `width` | 2 |
| 3 | [block_means:17](../../tools/window_summary.py#L17)<br>`discarded = len(data) % width` | `discarded` | 1 |
| 4 | [block_means:20](../../tools/window_summary.py#L20)<br>`starts = np.arange(0, len(data) - width + 1, width, dtype=int)` | `starts` | `(3)`<br>[0, 2, 4] |
| 5 | [block_means:21](../../tools/window_summary.py#L21)<br>`values = np.stack([np.mean(data[i:i + width], axis=0) for i in starts])` | `values` | <details><summary>先預測，再展開</summary>`(3×1)`<br>[0.5]<br>[2.5]<br>[4.5]</details> |
| 6 | block_means:22<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`values`: `(3×1)`<br>[0.5]<br>[2.5]<br>[4.5]<br>`starts`: `(3)`<br>[0, 2, 4]<br>`discarded`: 1<br>`width`: 2</details> |
| 7 | event_summary:29<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`mean`: `(1)`<br>[4]<br>`max`: `(1)`<br>[9]</details> |
| 8 | [group_means:32](../../tools/window_summary.py#L32)<br>`def group_means(values, keys):` | `values` | [[2], [4], [10]] |
| 9 | [group_means:33](../../tools/window_summary.py#L33)<br>`values, keys = finite_array(values, 2), list(keys)` | `values` | <details><summary>先預測，再展開</summary>`(3×1)`<br>[2]<br>[4]<br>[10]</details> |
| 10 | [group_means:37](../../tools/window_summary.py#L37)<br>`result = np.stack([np.mean(values[[k == g for k in keys]], axis=0) for g in groups])` | `result` | <details><summary>先預測，再展開</summary>`(2×1)`<br>[3]<br>[10]</details> |
| 11 | group_means:39<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`keys`: [g, h]<br>`values`: `(2×1)`<br>[3]<br>[10]<br>`counts`: `(2)`<br>[2, 1]</details> |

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
| sample_not_population_sd | 1 | 1 | 0 / 0 | 1 / 1 |
| event_mean_max | 1 | 1 | 0 / 0 | 1 / 1 |
| event_max_mean | 1 | 1 | 0 / 0 | 1 / 1 |
| group_sum | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：無。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.WindowSummary.test_axis_population_std_and_groups": {
    "mean": [
      2.0,
      6.0
    ],
    "std": [
      1.0,
      2.0
    ],
    "groups": [
      [
        3.0
      ],
      [
        10.0
      ]
    ]
  },
  "checks_catalog.WindowSummary.test_blocks_events_and_negatives": {
    "blocks": [
      [
        0.5
      ],
      [
        2.5
      ],
      [
        4.5
      ]
    ],
    "event_mean": [
      4.0
    ],
    "event_max": [
      9.0
    ],
    "signed_negative_max": [
      -2.0
    ]
  },
  "checks_catalog.WindowSummary.test_missing_and_no_implicit_group": {
    "rejections": 6
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | 逐事件／試次／受試者等權的層級需 explicit keys 與研究設計；負峰 signed max 非幅值 max；aggregation-levels judge未取得 | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "equal_trial_mean": 3.0,
    "equal_group_mean": 4.5,
    "signed_negative_max": [
      -2.0
    ],
    "negative_amplitude_max": 4,
    "explicit_tail_discarded": 1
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
