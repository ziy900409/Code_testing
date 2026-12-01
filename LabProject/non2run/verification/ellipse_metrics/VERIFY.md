# ellipse_metrics · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[ellipse_metrics](../../tools/ellipse_metrics.py#L6)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 2 項已知答案／邊界檢查及 3 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`ellipse_metrics(points, area_factor, radius_factor, ratio_mode)`
points=(N,2) 明確平面座標，N>=3；area_factor/radius_factor>0 無單位；輸出 area 為長度²、ratio 無單位、center同長度、eigenvalues長度²。
ai-extracted 來源：gen_function_001 253–303；同名 gen_function 定位見 inventory。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `invented_axis_ellipse`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [ellipse_metrics:11](../../tools/ellipse_metrics.py#L11)<br>`center = np.mean(points, axis=0)` | `center` | `(2)`<br>[0, 0] |
| 2 | [ellipse_metrics:12](../../tools/ellipse_metrics.py#L12)<br>`covariance = np.cov(points, rowvar=False, ddof=1)` | `covariance` | `(2×2)`<br>[2.667, 0]<br>[0, 0.6667] |
| 3 | [ellipse_metrics:16](../../tools/ellipse_metrics.py#L16)<br>`eigenvalues, eigenvectors = np.linalg.eigh(covariance)` | `eigenvalues` | `(2)`<br>[0.6667, 2.667] |
| 4 | [ellipse_metrics:19](../../tools/ellipse_metrics.py#L19)<br>`area = area_factor * np.pi * np.sqrt(np.prod(eigenvalues))` | `area` | <details><summary>先預測，再展開</summary>25.09</details> |
| 5 | [ellipse_metrics:28](../../tools/ellipse_metrics.py#L28)<br>`ratio = np.sqrt(max(eigenvalues) / min(eigenvalues))` | `ratio` | <details><summary>先預測，再展開</summary>2</details> |
| 6 | ellipse_metrics:29<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`area`: 25.09<br>`ratio`: 2<br>`center`: `(2)`<br>[0, 0]<br>`eigenvalues`: `(2)`<br>[0.6667, 2.667]</details> |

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
| population_covariance | 1 | 1 | 0 / 0 | 1 / 1 |
| area_without_sqrt | 1 | 2 | 0 / 0 | 1 / 1 |
| inverse_axis_ratio | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：無。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.EllipseMetrics.test_invariance_scale_and_degenerate": {
    "area_ratio_after_scale": 4.0,
    "rigid_area_error": 0.0
  },
  "checks_catalog.EllipseMetrics.test_known_covariance_area_ratio": {
    "area": 37.63627999000572,
    "ratio": 2.0,
    "eigenvalues": [
      0.9999999999999998,
      3.999999999999999
    ]
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | 5.99／2.45來源及是否為研究所需橢圓未有 judge；candidate ratio 舊行為非正式軸比；ellipse-covariance-definition judge未取得 | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "candidate_ratio": 2.0,
    "translated_candidate_ratio": 2.0002499791699213,
    "axes_ratio": 2.0,
    "coefficient_area_ratio": 1.0020868113522539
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
