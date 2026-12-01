# spectral_metrics · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[spectral_median](../../tools/spectral_metrics.py#L7)、[linear_slope](../../tools/spectral_metrics.py#L26)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 2 項已知答案／邊界檢查及 3 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`spectral_median(data, fs, weighting, grid); linear_slope(x, y)`
data=(N,) 已完成明示前處理／完整窗，N>=4；fs Hz；回 median scalar Hz；x/y=(N,),N>=2，同值 x 拒絕，斜率單位 y單位/x單位，x 需呼叫者明示秒或列。
ai-extracted 來源：EMG_function 806–900、922、992。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `non_power_of_two_and_slope`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [spectral_median:17](../../tools/spectral_metrics.py#L17)<br>`frequencies = np.fft.rfftfreq(len(data), d=1 / fs)` | `frequencies` | `(16)`<br>[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] |
| 2 | [spectral_median:18](../../tools/spectral_metrics.py#L18)<br>`mass = magnitude if weighting == 'amplitude' else magnitude ** 2` | `mass` | `(16)`<br>[1.654e-15, 1.809e-15, 2.786e-15, 15, 2.834e-15, 1.951e-15, 1.873e-15, 1.716e-15, 1.626e-15, 2.717e-15, 1.336e-15, 2.199e-15, 2.375e-15, 2.786e-15, 1.459e-15, 2.565e-15] |
| 3 | [spectral_median:22](../../tools/spectral_metrics.py#L22)<br>`index = np.searchsorted(np.cumsum(mass), total / 2, side='left')` | `index` | <details><summary>先預測，再展開</summary>3</details> |
| 4 | spectral_median:23<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>3</details> |
| 5 | [spectral_median:12](../../tools/spectral_metrics.py#L12)<br>`count = 2 ** (len(data).bit_length() - 1) // 2` | `count` | 8 |
| 6 | [spectral_median:14](../../tools/spectral_metrics.py#L14)<br>`frequencies = np.linspace(0, np.ceil(fs / 2), count)` | `frequencies` | `(8)`<br>[0, 2.143, 4.286, 6.429, 8.571, 10.71, 12.86, 15] |
| 7 | [spectral_median:18](../../tools/spectral_metrics.py#L18)<br>`mass = magnitude if weighting == 'amplitude' else magnitude ** 2` | `mass` | `(8)`<br>[1.853e-15, 2.107e-15, 2.32e-15, 15, 2.694e-15, 1.676e-15, 2.004e-15, 2.954e-15] |
| 8 | [spectral_median:22](../../tools/spectral_metrics.py#L22)<br>`index = np.searchsorted(np.cumsum(mass), total / 2, side='left')` | `index` | <details><summary>先預測，再展開</summary>3</details> |
| 9 | spectral_median:23<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>6.429</details> |
| 10 | [linear_slope:30](../../tools/spectral_metrics.py#L30)<br>`slope = float(linregress(x, y).slope)` | `slope` | <details><summary>先預測，再展開</summary>2</details> |
| 11 | linear_slope:33<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>2</details> |

## 4. 執行驗收（自動產生）

| 欄位 | run | assertions | errors | skipped | exit |
|---|---:|---:|---:|---:|---:|
| 目前 repo 回歸 | 94 | 0 | 0 | 1 | 0 |
| 暫存 M0 repo | 94 | 0 | 0 | 1 | 0 |
| 暫存 M0 checks | 2 | 0 | 0 | 0 | 0 |
| 目前 checks | 2 | 0 | 0 | 0 | 0 |
| 參考已知答案子集 | 2 | 0 | 0 | 0 | 0 |

| 正式注入 | repo 新 assertion | checks 新 assertion | 新 errors repo/checks | exit repo/checks |
|---|---:|---:|---|---|
| exchange_mass | 1 | 1 | 0 / 0 | 1 / 1 |
| erase_candidate_grid | 0 | 1 | 0 / 0 | 0 / 1 |
| slope_intercept | 0 | 1 | 0 / 0 | 0 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：erase_candidate_grid、slope_intercept。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.SpectralMetrics.test_distinguish_mass_and_grid": {
    "amplitude": 5.0,
    "power": 2.0,
    "fft_grid": 3.0,
    "candidate_grid": 6.428571428571429
  },
  "checks_catalog.SpectralMetrics.test_known_bins_slope_and_invalid": {
    "slope": 2.0,
    "nyquist_bin": 4,
    "dc_bin": 0
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | 幅度 vs 功率、FFT bins vs 歷史 linspace、完整正式窗及斜率每列/秒仍未決，無正式預設；spectral-median-definition judge未取得 | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "amplitude_hz": 5.0,
    "power_hz": 2.0,
    "candidate_grid_hz": 5.161290322580645,
    "slope_per_row": 2.0,
    "slope_per_second": 1.0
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
