# joint_rotation · 檢核

基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：[relative_rotation](../../tools/joint_rotation.py#L6)。
固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。
KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。

## 1. 結論

實作層：合成判準通過；本單元 2 項已知答案／邊界檢查及 2 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]
方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。

## 2. 符號表與來源

`relative_rotation(proximal, distal, offset_proximal, offset_distal)`
proximal/distal=(N,3,3) 列 local axes，offset 各為 (3,3) 或均 None；輸出 (N,3,3) 無單位。
ai-extracted 來源：Kinematic_function 193–232。輸入窗／單位由呼叫者固定，詳 SPEC。

## 3. 合成執行追蹤（工具原文）

#### case `static_noncommuting`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [relative_rotation:12](../../tools/joint_rotation.py#L12)<br>`relative = proximal @ np.swapaxes(distal, -1, -2)` | `relative` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[0.766, 0, -0.6428], [-0.3214, 0.866, -0.383], [0.5567, 0.5, 0.6634]]]</details> |
| 2 | [relative_rotation:15](../../tools/joint_rotation.py#L15)<br>`offset = od if offset_proximal is None else rotations(offset_proximal, batch=False) @ od.T` | `offset` | <details><summary>先預測，再展開</summary>`(3×3)`<br>[0.766, 0, -0.6428]<br>[-0.3214, 0.866, -0.383]<br>[0.5567, 0.5, 0.6634]</details> |
| 3 | [relative_rotation:16](../../tools/joint_rotation.py#L16)<br>`relative = offset.T @ relative` | `relative` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]</details> |
| 4 | relative_rotation:17<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]</details> |

#### case `no_offsets`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [relative_rotation:12](../../tools/joint_rotation.py#L12)<br>`relative = proximal @ np.swapaxes(distal, -1, -2)` | `relative` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[0.766, 0, -0.6428], [-0.3214, 0.866, -0.383], [0.5567, 0.5, 0.6634]]]</details> |
| 2 | relative_rotation:17<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(1×3×3)`<br>[[[0.766, 0, -0.6428], [-0.3214, 0.866, -0.383], [0.5567, 0.5, 0.6634]]]</details> |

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
| distal_transpose | 1 | 2 | 0 / 0 | 1 / 1 |
| offset_direction | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。
repo 未揭露、獨立 checks 揭露的注入：無。不把兩欄混成同一覆蓋率。
SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。

### 已知答案量測（執行產物）

```json
{
  "checks_catalog.JointRotation.test_global_rotation_and_rejections": {
    "global_invariance_error": 6.661338147750939e-16
  },
  "checks_catalog.JointRotation.test_offsets_noncommuting": {
    "neutral_error": 2.220446049250313e-16,
    "raw": [
      [
        0.7660444431189781,
        0.0,
        -0.6427876096865394
      ],
      [
        -0.3213938048432696,
        0.8660254037844387,
        -0.383022221559489
      ],
      [
        0.5566703992264195,
        0.49999999999999994,
        0.6634139481689385
      ]
    ]
  }
}
```

## 5. 方法與替代影響

| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |
|---|---|---|---|---|
| M1 | static offset 方向及使用姿勢尚待判定；euler-sequence-joint-angles judge=null | 下方 IMPACT | 未達 judge／未取得 | 暫定 |
| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |

```json
{
  "assumptions": "All amplitudes, rates, landmarks, windows, thresholds and grouping keys below are synthetic assumptions, not study observations or formal defaults.",
  "alternatives": {
    "offset_vs_none_matrix_norm": 1.1870267098322977,
    "static_corrected": [
      [
        1.0000000000000002,
        0.0,
        0.0
      ],
      [
        0.0,
        1.0,
        0.0
      ],
      [
        0.0,
        0.0,
        1.0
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
