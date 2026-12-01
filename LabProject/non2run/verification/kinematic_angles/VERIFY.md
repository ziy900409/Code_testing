# kinematic_angles · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[angle_between](../../tools/kinematic_angles.py#L8)、[euler_angles](../../tools/kinematic_angles.py#L20)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 2 項已知答案／邊界檢查及 2 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`angle_between(a, b); euler_angles(rotations, sequence, convention)`
a/b=(N,3) 兩個有方向向量，回 (N,) degrees [0,180]；rotations=(N,3,3) 列慣例的相對旋轉數值，sequence 明示3個不同軸，convention intrinsic/extrinsic；回 (N,3) degrees。
ai-extracted 來源：Kinematic_function 235–377、796–858、1019–1072。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `vectors_and_mixed_rotation`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [angle_between:8](../../tools/kinematic_angles.py#L8)<br>`def angle_between(a, b):` | `a` | [[1, 0, 0], [1, 0, 0]] |
| 2 | [angle_between:8](../../tools/kinematic_angles.py#L8)<br>`def angle_between(a, b):` | `b` | [[0, 2, 0], [-1, 0, 0]] |
| 3 | [angle_between:9](../../tools/kinematic_angles.py#L9)<br>`a, b = [finite_array(v, 2, last=3) for v in (a, b)]` | `a` | `(2×3)`<br>[1, 0, 0]<br>[1, 0, 0] |
| 4 | [angle_between:9](../../tools/kinematic_angles.py#L9)<br>`a, b = [finite_array(v, 2, last=3) for v in (a, b)]` | `b` | `(2×3)`<br>[0, 2, 0]<br>[-1, 0, 0] |
| 5 | [angle_between:15](../../tools/kinematic_angles.py#L15)<br>`a, b = a / lengths_a[:, None], b / lengths_b[:, None]` | `b` | `(2×3)`<br>[0, 1, 0]<br>[-1, 0, 0] |
| 6 | [angle_between:16](../../tools/kinematic_angles.py#L16)<br>`cosine = np.clip(np.sum(a * b, axis=1), -1, 1)` | `cosine` | <details><summary>先預測，再展開</summary>`(2)`<br>[0, -1]</details> |
| 7 | angle_between:17<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(2)`<br>[90, 180]</details> |
| 8 | [euler_angles:30](../../tools/kinematic_angles.py#L30)<br>`angles = Rotation.from_matrix(matrix).as_euler(seq, degrees=True)` | `angles` | <details><summary>先預測，再展開</summary>`(1×3)`<br>[20, 30, -10]</details> |
| 9 | euler_angles:33<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×3)`<br>[20, 30, -10]</details> |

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
| angle_unit | 1 | 1 | 0 / 0 | 1 / 1 |
| ignore_intrinsic | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：無。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.KinematicAngles.test_euler_reconstruct_and_singularity": {
    "reconstruction_errors": {
      "XYZ": 1.1102230246251565e-16,
      "xyz": 1.1102230246251565e-16,
      "ZXY": 1.1102230246251565e-16,
      "zxy": 1.1102230246251565e-16,
      "ZYX": 1.1102230246251565e-16,
      "zyx": 1.1102230246251565e-16
    }
  },
  "checks_catalog.KinematicAngles.test_vectors_and_four_points": {
    "angles": [
      0.0,
      90.0,
      180.0
    ],
    "four_point": 90.0
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | source elbow zyx/wrist zxy：手寫公式與 SciPy 小寫含義不同，不擅選正式 convention；euler-sequence-joint-angles judge=null | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "four_point_degrees": [
      90.0
    ],
    "historical_fourth_ignored": [
      45.00000000000001
    ],
    "intrinsic": [
      [
        19.999999999999996,
        29.999999999999993,
        -10.0
      ]
    ],
    "extrinsic": [
      [
        17.413295244070103,
        31.473185030993157,
        0.3517594513993721
      ]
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
