# MVC 參考表 · 實作與方法分層檢核

基線 `3e86dd6cc0dce62d72a11921422858e485000097`；函式：[audit_reference](../../tools/mvc_reference.py#L9)、[align_reference](../../tools/mvc_reference.py#L53)。
事前判準：[SPEC.md](SPEC.md)；KB `origin/main a5cb69ab9edaba5d951831fd12896ad221bfeb51`，兩項 MVC 概念未建立／judge 未取得。

## 1. 結論

實作判準由下方執行證據通過；方法維持暫定，未將 cache 診斷提升為正式 reference。[執行驗證 CHECKS.json、REGRESSION.json]

## 2. 符號表

| 符號 | 變數 | shape／單位 | 意義 |
|---|---|---|---|
| c | channel | scalar／label | 原始精確通道名稱 |
| d_c | denominator | scalar／原表單位 | 唯一摘要列原 cell |
| m_c | maximum | scalar／原表單位 | 同通道所有來源列最大值 |
| D | denominators | requested 長度／原表單位 | 依要求名稱順序的分母 |

## 3. 合成追蹤

輸入為 a/b 合成表、摘要列置中、要求重排、公式摘要與不存在名稱；沒有真實數值。
#### case `reordered_request`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [audit_reference:25](../../tools/mvc_reference.py#L25)<br>`summary_index=summaries[0]` | `summary_index` | 1 |
| 2 | [audit_reference:35](../../tools/mvc_reference.py#L35)<br>`denominator=rows[summary_index][column]` | `denominator` | <details><summary>先預測，再展開</summary>20</details> |
| 3 | [audit_reference:45](../../tools/mvc_reference.py#L45)<br>`maximum=max(values)` | `maximum` | 20 |
| 4 | [audit_reference:35](../../tools/mvc_reference.py#L35)<br>`denominator=rows[summary_index][column]` | `denominator` | <details><summary>先預測，再展開</summary>4</details> |
| 5 | [audit_reference:45](../../tools/mvc_reference.py#L45)<br>`maximum=max(values)` | `maximum` | 4 |
| 6 | audit_reference:50<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`passed`: True<br>`errors`: []<br>`channels`: [b, a]<br>`denominators`: `b`: 20<br>`a`: 4<br>`maxima`: `b`: 20<br>`a`: 4<br>`summary_row_index`: 1</details> |
| 7 | [align_reference:59](../../tools/mvc_reference.py#L59)<br>`missing=[c for c in requested if c not in reference['denominators']]` | `missing` | [] |
| 8 | [align_reference:62](../../tools/mvc_reference.py#L62)<br>`denominators=[reference['denominators'][channel] for channel in requested]` | `denominators` | <details><summary>先預測，再展開</summary>[4, 20]</details> |
| 9 | align_reference:63<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`passed`: True<br>`reason`: `exact_names_only`<br>`channels`: [a, b]<br>`denominators`: [4, 20]</details> |

#### case `formula_rejected`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [audit_reference:25](../../tools/mvc_reference.py#L25)<br>`summary_index=summaries[0]` | `summary_index` | 1 |
| 2 | [audit_reference:35](../../tools/mvc_reference.py#L35)<br>`denominator=rows[summary_index][column]` | `denominator` | <details><summary>先預測，再展開</summary>`=MAX(B2:B2)`</details> |
| 3 | audit_reference:50<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`passed`: False<br>`errors`: [0] `channel`: `a`<br>`reason`: `invalid_denominator`<br>`channels`: [a]<br>`denominators`: <br>`maxima`: <br>`summary_row_index`: 1</details> |
| 4 | align_reference:56<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`passed`: False<br>`reason`: `invalid_reference`<br>`denominators`: []</details> |

#### case `unresolved_request`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [audit_reference:25](../../tools/mvc_reference.py#L25)<br>`summary_index=summaries[0]` | `summary_index` | 1 |
| 2 | [audit_reference:35](../../tools/mvc_reference.py#L35)<br>`denominator=rows[summary_index][column]` | `denominator` | <details><summary>先預測，再展開</summary>20</details> |
| 3 | [audit_reference:45](../../tools/mvc_reference.py#L45)<br>`maximum=max(values)` | `maximum` | 20 |
| 4 | [audit_reference:35](../../tools/mvc_reference.py#L35)<br>`denominator=rows[summary_index][column]` | `denominator` | <details><summary>先預測，再展開</summary>4</details> |
| 5 | [audit_reference:45](../../tools/mvc_reference.py#L45)<br>`maximum=max(values)` | `maximum` | 4 |
| 6 | audit_reference:50<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`passed`: True<br>`errors`: []<br>`channels`: [b, a]<br>`denominators`: `b`: 20<br>`a`: 4<br>`maxima`: `b`: 20<br>`a`: 4<br>`summary_row_index`: 1</details> |
| 7 | [align_reference:59](../../tools/mvc_reference.py#L59)<br>`missing=[c for c in requested if c not in reference['denominators']]` | `missing` | [other] |
| 8 | align_reference:61<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`passed`: False<br>`reason`: `exact_mapping_unresolved`<br>`missing`: [other]<br>`denominators`: []</details> |

## 4. 實作驗收（腳本產生）

實際工作樹回歸：76 項、通過 75、跳過 1、assertion 0、errors 0、退出碼 0。
暫存 M0 全體 repo：76 項、跳過 1、assertion 0、errors 0、退出碼 0。
獨立已知答案：3 項、assertion 0、errors 0、退出碼 0。

| 正式模組注入 | repo 新 assertion | checks 新 assertion | 新 errors（repo／checks） | 退出碼（repo／checks） |
|---|---:|---:|---|---|
| last_row | 1 | 1 | 0 / 0 | 1 / 1 |
| shared_denominator | 1 | 1 | 0 / 0 | 1 / 1 |
| positional_mapping | 1 | 1 | 0 / 0 | 1 / 1 |
| ignore_mismatch | 1 | 1 | 0 / 0 | 1 / 1 |
| zero_accepted | 1 | 1 | 0 / 0 | 1 / 1 |
| missing_skipped | 1 | 1 | 0 / 0 | 1 / 1 |

全部由 assertion 揭露：True；來源穩定：True；M0 reds 已扣除：True。
參考實作 SPEC_CHECKS 保留；上表獨立針對正式模組。errors／crash 不算 kill；既有 symlink 權限跳過保留。
已知答案手算見 [checks.py](checks.py)；公式／cache／shared XML 與缺值拒絕見 [合成測試](../../tests/test_mvc_reference_xml.py)。

## 5. 方法與影響

| 項 | 決策 | 替代方案 | 實測影響 | 依賴概念／status.judge | 判定 |
|---|---|---|---|---|---|
| M1 | 精確唯一通道名及要求順序 | 按位置或套候選字典 | 下方 IMPACT | mvc-reference-channel-identity／未取得 | 暫定；實際通道／肌群未核可 |
| M2 | 逐通道所有來源列最大值／唯一摘要 | 採最後列或跨通道共用最大值 | 下方 IMPACT | mvc-denominator-provenance／未取得 | 暫定；原試次、濾波／包絡／最大窗另待證據 |
| M3 | 嚴格拒絕公式與缺值 | 接受 cache 或略過缺值 | 下方 IMPACT | mvc-denominator-provenance／未取得 | 暫定；診斷一致仍不升格 |
```json
{
  "assumptions": "Invented a/b channels, source values and cache; no laboratory observations.",
  "labelled_order": [
    4.0,
    20.0
  ],
  "positional_order": [
    20.0,
    4.0
  ],
  "positional_changed_denominators": 2,
  "shared_maximum_order": [
    20.0,
    20.0
  ],
  "shared_changed_denominators": 1,
  "last_source_vs_labelled_summary_changed": 1,
  "strict_formula_passed": false,
  "assumed_cache_replacement_passed": true,
  "formula_alignment_reason": "invalid_reference",
  "missing_source_passed": false,
  "after_dropping_missing_passed": true,
  "real_normalizations_computed": 0
}
```

## 6. 學習與檔案證據

概念／必要來源／卡住項目見 [KB-WRITES](../kb-drafts/KB-WRITES.md)；未擴寫限定其他研究專案的 KB 佇列。
真實 cell、數值與完整報告只在研究根目錄：現行 `6.Reproducibility/mvc_reference_20261201_04/`；`_01` 原封存、`_02` 失敗 INCOMPLETE、`_03` 前版成功封存均保留。
檔案層：獨立 XML／Decimal／pandas、逐格 raw/cache、候選 AST 與前後 hash 核對；公式拒絕保持，未推論通道錯配。
因果層：本次拒絕由原 cell 公式型態解釋；不證明當年使用、cache 重算時間、原 MVC 計算或硬體完整性。
研究者官方轉換來源確認已接受；當年版本／選項未決，舊五項 NOT_RUN 不變。

## 7. 未追蹤分支導航

[結構／缺值／非正分母測試](../../tests/test_mvc_reference.py) · [全部拒絕分支來源](../../tools/mvc_reference.py) · [獨立檔案 reader](verify_report.py)

## 8. 研究者判定

| 項目 | 判定與依據 |
|---|---|
| M1／M2／M3 方法核可 | 待研究者，未代填 |
