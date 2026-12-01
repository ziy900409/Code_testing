# filtering · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[butter_sos](../../tools/filtering.py#L7)、[zero_phase](../../tools/filtering.py#L22)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 4 項已知答案／邊界檢查及 2 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`butter_sos(fs, order, cutoff, btype); zero_phase(data, sos, padtype, padlen)`
data=(N,) 每次一通道；fs Hz、cutoff Hz；sos=(sections,6)，輸出 (N,) 與輸入同單位。
ai-extracted 來源：EMG_function 367–403；Kinematic_function 996–1000。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `short_constant_explicit_padding`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [butter_sos:7](../../tools/filtering.py#L7)<br>`def butter_sos(fs, order, cutoff, btype):` | `fs` | 100 |
| 2 | [butter_sos:7](../../tools/filtering.py#L7)<br>`def butter_sos(fs, order, cutoff, btype):` | `cutoff` | 10 |
| 3 | [butter_sos:8](../../tools/filtering.py#L8)<br>`fs = positive(fs)` | `fs` | 100 |
| 4 | [butter_sos:12](../../tools/filtering.py#L12)<br>`cutoff = np.atleast_1d(np.asarray(cutoff, dtype=float))` | `cutoff` | `(1)`<br>[10] |
| 5 | [butter_sos:18](../../tools/filtering.py#L18)<br>`sos = signal.butter(order, cutoff if count == 2 else cutoff[0], btype=btype, fs=fs, output='sos')` | `sos` | `(1×6)`<br>[0.06746, 0.1349, 0.06746, 1, -1.143, 0.4128] |
| 6 | butter_sos:19<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×6)`<br>[0.06746, 0.1349, 0.06746, 1, -1.143, 0.4128]</details> |
| 7 | [zero_phase:22](../../tools/filtering.py#L22)<br>`def zero_phase(data, sos, padtype, padlen):` | `sos` | `(1×6)`<br>[0.06746, 0.1349, 0.06746, 1, -1.143, 0.4128] |
| 8 | [zero_phase:22](../../tools/filtering.py#L22)<br>`def zero_phase(data, sos, padtype, padlen):` | `padlen` | 9 |
| 9 | [zero_phase:32](../../tools/filtering.py#L32)<br>`output = signal.sosfiltfilt(sos, data, axis=0, padtype=padtype, padlen=padlen)` | `output` | <details><summary>先預測，再展開</summary>`(12)`<br>[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]</details> |
| 10 | zero_phase:35<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(12)`<br>[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]</details> |

## 4. 執行驗收（自動產生）

| 欄位 | run | assertions | errors | skipped | exit |
|---|---:|---:|---:|---:|---:|
| 目前 repo 回歸 | 94 | 0 | 0 | 1 | 0 |
| 暫存 M0 repo | 94 | 0 | 0 | 1 | 0 |
| 暫存 M0 checks | 4 | 0 | 0 | 0 | 0 |
| 目前 checks | 4 | 0 | 0 | 0 | 0 |
| 參考已知答案子集 | 2 | 0 | 0 | 0 | 0 |

| 正式注入 | repo 新 assertion | checks 新 assertion | 新 errors repo/checks | exit repo/checks |
|---|---:|---:|---|---|
| cutoff_shift | 1 | 3 | 0 / 0 | 1 / 1 |
| one_way_phase | 1 | 3 | 0 / 0 | 1 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：無。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.Filtering.test_gain": {
    "gains": {
      "2": 0.9999032323245348,
      "20": 0.49999999999999983,
      "80": 0.0022533371571819972
    }
  },
  "checks_catalog.Filtering.test_notch_and_padding": {
    "notch_gain": 1.0590836752870978e-09
  },
  "checks_catalog.Filtering.test_oracle_and_phase": {
    "peak_index": 250,
    "ba_max_error": 4.5102810375396984e-17
  },
  "checks_catalog.Filtering.test_per_channel_nyquist_and_boundaries": {
    "accepted_rates": [
      1200,
      2048
    ],
    "rejected_rates": [
      400,
      1000
    ]
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | 階數／cutoff／notch 順序與雙向邊界；替代單向或未補償截止，impact 合成量測；residual-analysis-cutoff judge=null | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "one_way_rms": 0.49999999999999983,
    "two_way_rms": 0.3535533905932736,
    "padding_max_difference": 0.6384441454609938,
    "uncorrected_vs_candidate_cutoff_gain": [
      0.4999999999999996,
      0.7111771893017064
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
