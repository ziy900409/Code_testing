# 動作時間關聯來源 · 事前規格

2026-12-10；以上層 frozen SPEC/config 為準。方法 PROVISIONAL；本單元只驗來源、配對及展開，不估關聯。

## 介面與已知答案

`resolve_sources(root,c)` 回已固定路徑、references 與 status；`source_preflight(root,c,progress=...)` 回 manifest；`verify_unchanged(root,manifest)` 重驗來源與 seal。`normalize_rows(recordings,primary_tables,secondary_tables,c)` 回完整長表 list，獨立判準由 validation/checks.py 提供。

| 合成輸入 | 預期 | 判準 |
|---|---|---|
| sealed DAG 指定入口，所有 validator 指向正確 report | 只沿該圖取得來源 | 手列 path+seal |
| 篡改 seal／validator pointer／空 checks 或 False check | 拒絕 | 封存與驗證的契約 |
| workbook cells value/type/cache/location 任一改變 | 拒絕 | 逐格完全相等 |
| workbook bytes 改變，全部 verified cells 一樣 | 記 revision 可接受 | 唯一包裝例外 |
| staging／motion bytes 改變 | 拒絕 | 無例外 |
| Cortex GridShot capture≠staging，只有 staging 對 score | 用唯一 staging 配對 | 既驗 helper 政策 |
| 重複 score key | 全部隔離，保留 audit | 不任選資料 |
| 原不可估母錄製 | 全場景 None 與原原因 | 母集合保持 |
| 無moving median=None 且fraction=1 | fraction仍保留 | 指標各自可估 |
| 原可算分支未知缺列、重複scenario、metadata不符 | 拒絕 | 來源完整性 |
| 混合端點缺失：GridShot無hittcount欄、另一LargeFlick錄製Score空格（2026-12-10追加） | 缺失端點在pairs／matched／每列皆為None（非NaN），status各為NOT_AVAILABLE_COLUMN／MISSING_OR_NONNUMERIC；同錄製其他端點與他錄製原值保留 | None是合法缺失；pandas僅作key驗證／重複隔離，配對沿用原始dict |
| list形checks中passed=True列的`errors`欄（2026-12-11追加）：缺、int 0、空list`[]` vs 非空list、非0 int、bool（True/False）、None、字串、dict、float 0.0 | 前三者接受；其餘一律`UPSTREAM_CHECKS_NOT_PASS`；passed／error／exit_code與audit_summary規則不變 | `errors=[]`是「無錯誤訊息」的合法紀錄；bool與float 0.0不再視為0（刻意收緊） |

## 合理範圍與方法項

fraction∈[0,1]、speed有限非負；Score有限、accuracy[0,100]、hittcount非負整數；None合法，bool／numeric string／NaN／inf拒絕。配對不宣稱時間同步，動作窗不當計分時長，沒有每秒速率。

來源同一母錄製的 metadata 與原 provenance 必須一致；保留原始 unavailable 原因、metric status/reason、row pointer。來源 table 必須完整覆蓋 configured scenario；明確 unsupported 分支才可展開 placeholder。

## 工程證據與交接

獨立 normalizer known checks 先於 production，scratch reference 不交實作者。IO synthetic tests 以 sealed DAG 與實際 workbook bytes 測來源合約；沿既驗 readers/helper 是 dependency reuse，不稱獨立解析 oracle。M0 及 faults 分 failures/errors/exit，error 不算 kill。

真實資料／例外只放研究區新私有階段；repo 只合成證據。實作不讀 C3D，不要求 heading/finger/M4，不重建 M2，不改舊來源／設定／證據。root 整合前提供 VERIFY、測試結果、source hash 與已知限制。
