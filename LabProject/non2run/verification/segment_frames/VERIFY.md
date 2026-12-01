# segment_frames · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[arm_frame](../../tools/segment_frames.py#L21)、[forearm_frame](../../tools/segment_frames.py#L28)、[hand_frame](../../tools/segment_frames.py#L37)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 3 項已知答案／邊界檢查及 2 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`arm_frame(shoulder, lateral, medial, arm_rule); forearm_frame(lateral, medial, ulnar, radial, side); hand_frame(ulnar, radial, finger)`
每個 landmark=(3,) 同座標／長度單位，輸出 dimensionless (3,3)，列為 local axes；側別明示 right/left。
ai-extracted 來源：Kinematic_function 47–191。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `synthetic_landmarks`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [_triad:6](../../tools/segment_frames.py#L6)<br>`def _triad(y, cross_seed):` | `y` | `(3)`<br>[0, 2, 0] |
| 2 | [_triad:12](../../tools/segment_frames.py#L12)<br>`y = y / lengths[0]` | `y` | <details><summary>先預測，再展開</summary>`(3)`<br>[0, 1, 0]</details> |
| 3 | [_triad:13](../../tools/segment_frames.py#L13)<br>`x = np.cross(y, cross_seed / lengths[1])` | `x` | `(3)`<br>[0, 0, -1] |
| 4 | [_triad:17](../../tools/segment_frames.py#L17)<br>`z = np.cross(x, y)` | `z` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 0, 0]</details> |
| 5 | _triad:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 6 | arm_frame:25<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 7 | [_triad:6](../../tools/segment_frames.py#L6)<br>`def _triad(y, cross_seed):` | `y` | `(3)`<br>[0, 2, 0] |
| 8 | [_triad:12](../../tools/segment_frames.py#L12)<br>`y = y / lengths[0]` | `y` | <details><summary>先預測，再展開</summary>`(3)`<br>[0, 1, 0]</details> |
| 9 | [_triad:13](../../tools/segment_frames.py#L13)<br>`x = np.cross(y, cross_seed / lengths[1])` | `x` | `(3)`<br>[0, 0, -1] |
| 10 | [_triad:17](../../tools/segment_frames.py#L17)<br>`z = np.cross(x, y)` | `z` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 0, 0]</details> |
| 11 | _triad:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 12 | forearm_frame:31<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 13 | [_triad:6](../../tools/segment_frames.py#L6)<br>`def _triad(y, cross_seed):` | `y` | `(3)`<br>[0, -2, 0] |
| 14 | [_triad:12](../../tools/segment_frames.py#L12)<br>`y = y / lengths[0]` | `y` | <details><summary>先預測，再展開</summary>`(3)`<br>[0, -1, 0]</details> |
| 15 | [_triad:13](../../tools/segment_frames.py#L13)<br>`x = np.cross(y, cross_seed / lengths[1])` | `x` | `(3)`<br>[0, 0, -1] |
| 16 | [_triad:17](../../tools/segment_frames.py#L17)<br>`z = np.cross(x, y)` | `z` | <details><summary>先預測，再展開</summary>`(3)`<br>[-1, 0, 0]</details> |
| 17 | _triad:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, -1, 0]<br>[-1, 0, 0]</details> |
| 18 | forearm_frame:33<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, -1, 0]<br>[-1, 0, 0]</details> |
| 19 | [_triad:6](../../tools/segment_frames.py#L6)<br>`def _triad(y, cross_seed):` | `y` | `(3)`<br>[0, 1, 0] |
| 20 | [_triad:13](../../tools/segment_frames.py#L13)<br>`x = np.cross(y, cross_seed / lengths[1])` | `x` | `(3)`<br>[0, 0, -0.7071] |
| 21 | [_triad:16](../../tools/segment_frames.py#L16)<br>`x = x / np.linalg.norm(x)` | `x` | `(3)`<br>[0, 0, -1] |
| 22 | [_triad:17](../../tools/segment_frames.py#L17)<br>`z = np.cross(x, y)` | `z` | <details><summary>先預測，再展開</summary>`(3)`<br>[1, 0, 0]</details> |
| 23 | _triad:18<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |
| 24 | hand_frame:39<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0, 0, -1]<br>[0, 1, 0]<br>[1, 0, 0]</details> |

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
| cross_direction | 1 | 1 | 0 / 0 | 1 / 1 |
| left_as_right | 0 | 1 | 0 / 0 | 0 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：left_as_right。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.SegmentFrames.test_common_transform": {
    "equivariance_errors": [
      1.1102230246251565e-16,
      1.1102230246251565e-16,
      2.220446049250313e-16
    ]
  },
  "checks_catalog.SegmentFrames.test_known_axes_and_sides": {
    "arm": [
      [
        0.0,
        0.0,
        -1.0
      ],
      [
        0.0,
        1.0,
        0.0
      ],
      [
        1.0,
        -0.0,
        0.0
      ]
    ],
    "determinants": [
      1.0,
      1.0,
      1.0,
      1.0
    ]
  },
  "checks_catalog.SegmentFrames.test_no_assumed_arm_or_bad_landmark": {
    "rejections": 3
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | arm 軸提案與側別／貼點／解剖軸含義待研究者判定；候選退化不自動授權選新軸；rigid-body-cluster-tracking judge=null | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "historical_determinant": 0.0,
    "historical_orthogonality_error": 1.4142135623730951,
    "proposal_determinant": 1.0,
    "proposal_method_approved": false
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
