# calibration · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[cluster_basis](../../tools/calibration.py#L6)、[transform_point](../../tools/calibration.py#L22)、[virtual_marker](../../tools/calibration.py#L34)、[zup_to_yup](../../tools/calibration.py#L44)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 3 項已知答案／邊界檢查及 3 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`cluster_basis(origin, first, plane); transform_point(point, origin, basis, direction); virtual_marker(local, origins, firsts, planes); zup_to_yup(points)`
單點 (3,)；basis=(3,3) 列為局部軸，global→local=basis@(point-origin)，逆向=basis.T@local+origin；virtual 輸入 (N,3) 同列原 frame，輸出 (N,3)；長度單位原樣。
ai-extracted 來源：Kinematic_function 555–634、862–946。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `translated_cluster`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [cluster_basis:8](../../tools/calibration.py#L8)<br>`v1, other = first - origin, plane - origin` | `v1` | `(3)`<br>[1, 0, 0] |
| 2 | [cluster_basis:13](../../tools/calibration.py#L13)<br>`v2 = np.cross(v1, other)` | `v2` | `(3)`<br>[0, 0, 1] |
| 3 | [cluster_basis:17](../../tools/calibration.py#L17)<br>`v3 = np.cross(v1, v2)` | `v3` | `(3)`<br>[0, -1, 0] |
| 4 | [cluster_basis:18](../../tools/calibration.py#L18)<br>`basis = np.stack([v1, v2, v3])` | `basis` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 5 | cluster_basis:19<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 6 | [transform_point:22](../../tools/calibration.py#L22)<br>`def transform_point(point, origin, basis, direction):` | `basis` | `(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0] |
| 7 | [transform_point:26](../../tools/calibration.py#L26)<br>`result = basis @ (point - origin)` | `result` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 3, -2]</details> |
| 8 | transform_point:31<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 3, -2]</details> |
| 9 | [cluster_basis:8](../../tools/calibration.py#L8)<br>`v1, other = first - origin, plane - origin` | `v1` | `(3)`<br>[1, 0, 0] |
| 10 | [cluster_basis:13](../../tools/calibration.py#L13)<br>`v2 = np.cross(v1, other)` | `v2` | `(3)`<br>[0, 0, 1] |
| 11 | [cluster_basis:17](../../tools/calibration.py#L17)<br>`v3 = np.cross(v1, v2)` | `v3` | `(3)`<br>[0, -1, 0] |
| 12 | [cluster_basis:18](../../tools/calibration.py#L18)<br>`basis = np.stack([v1, v2, v3])` | `basis` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 13 | cluster_basis:19<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 14 | [transform_point:22](../../tools/calibration.py#L22)<br>`def transform_point(point, origin, basis, direction):` | `basis` | `(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0] |
| 15 | [transform_point:28](../../tools/calibration.py#L28)<br>`result = basis.T @ point + origin` | `result` | <details><summary>先預測，再展開</summary>`(3)`<br>[2, 4, 6]</details> |
| 16 | transform_point:31<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3)`<br>[2, 4, 6]</details> |
| 17 | [cluster_basis:8](../../tools/calibration.py#L8)<br>`v1, other = first - origin, plane - origin` | `v1` | `(3)`<br>[1, 0, 0] |
| 18 | [cluster_basis:13](../../tools/calibration.py#L13)<br>`v2 = np.cross(v1, other)` | `v2` | `(3)`<br>[0, 0, 1] |
| 19 | [cluster_basis:17](../../tools/calibration.py#L17)<br>`v3 = np.cross(v1, v2)` | `v3` | `(3)`<br>[0, -1, 0] |
| 20 | [cluster_basis:18](../../tools/calibration.py#L18)<br>`basis = np.stack([v1, v2, v3])` | `basis` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 21 | cluster_basis:19<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0]</details> |
| 22 | [transform_point:22](../../tools/calibration.py#L22)<br>`def transform_point(point, origin, basis, direction):` | `basis` | `(3×3)`<br>[1, 0, 0]<br>[0, 0, 1]<br>[0, -1, 0] |
| 23 | [transform_point:28](../../tools/calibration.py#L28)<br>`result = basis.T @ point + origin` | `result` | <details><summary>先預測，再展開</summary>`(3)`<br>[3, 4, 6]</details> |
| 24 | transform_point:31<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3)`<br>[3, 4, 6]</details> |
| 25 | [virtual_marker:39](../../tools/calibration.py#L39)<br>`result = np.stack([transform_point(local, o, cluster_basis(o, f, p), 'local_to_global')` | `result` | <details><summary>先預測，再展開</summary>`(2×3)`<br>[2, 4, 6]<br>[3, 4, 6]</details> |
| 26 | virtual_marker:41<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(2×3)`<br>[2, 4, 6]<br>[3, 4, 6]</details> |
| 27 | zup_to_yup:46<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×3)`<br>[2, 6, -4]</details> |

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
| origin_sign | 1 | 2 | 0 / 0 | 1 / 1 |
| inverse_transpose | 0 | 2 | 0 / 0 | 0 / 1 |
| zup_sign | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：inverse_transpose。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.Calibration.test_degenerate_and_missing": {
    "rejected_degenerate_cases": 6
  },
  "checks_catalog.Calibration.test_known_transform": {
    "basis": [
      [
        1.0,
        0.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
      ],
      [
        0.0,
        -1.0,
        0.0
      ]
    ],
    "local": [
      1.0,
      3.0,
      -2.0
    ]
  },
  "checks_catalog.Calibration.test_rigid_equivariance_and_virtual_rows": {
    "max_reconstruction_error": 1.7763568394002505e-15
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | 虛擬肘靜態 local 參考值／姿勢／列來源未決；候選第6列不成正式預設；rigid-body-cluster-tracking judge=null | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "local": [
      1.0,
      3.0,
      -2.0
    ],
    "omitted_origin": [
      4.0,
      8.0,
      -6.0
    ],
    "reference_local_change_global_norm": 1.0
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
