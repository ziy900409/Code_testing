# 彙整與統計 · 事前規格

2026-12-01；計畫基線 ce558a8；固定候選 2ec841e；尚無正式統計方法核可。
候選 Statistic_table.py 86／147 為等權 mean，182 為 rm_anova(dv=column,within=mouse,subject=subject,detailed=True)，188 為 pairwise_ttests(...,padjust=bonf)；僅 ai-extracted 靜態線索，不能證明歷史實際納入、版本、假設與完整設定。
候選 statistic.R 為空檔；當前檔案不冒充候選。來源 bytes／locators 另封存，不執行頂端 I/O。

## 設計與未決方法

| 必備項 | 目前判定 | 受影響結果 |
|---|---|---|
| 實驗單位與重複量測 | 十二研究對象已知，個體來源對應／條件結構未認證 | 所有正式統計 |
| 試次內→條件內→個體內順序 | 需明列 exact keys、每層權重／有效數；不得以樣本或試次代人 | 平均與標準誤 |
| 變項／對比／假設 | 未具備事前清單 | 模型與多重比較 |
| 缺失／排除／離群／有效試次 | 未具備規則，不按結果決定 | 納入集合與配對 |
| 模型／檢定與假設檢查 | 歷史碼僅候選，研究方法未決 | p 值／修正 |
| 效果量／CI／精度／隨機設定 | 未決；沒有自行新增 bootstrap、種子或預設 | 所有推論與報告 |

## 介面與已知答案

`aggregate_records(rows, levels)` 只供合成／明示診斷；每 row 有 subject、task、condition、trial、metric、unit、definition、value、lineage。
levels 明示逐層保留的 exact keys，必含 subject／task／condition／metric／unit／definition；不准跨人、跨單位／定義，原 row 唯一，非有限或缺失拒絕。
第一層 trial 級完整指標輸入；後層僅對前層 mean 等權平均，不自動選擇權重或捨棄 row。每組保留 leaf lineage 與每層 counts。
合成已知答案：同人條件 A 兩試次 0／6，條件 B 一試次 9；A=3、B=9，不能合成一個 trial 加權平均 5。兩人相同 trial 標籤不混用。
不同 task／unit／definition 不合併；重複、NaN、缺配對與遺漏 manifest 工作拒絕；打亂列序後 exact-key 結果一致。
formal summarize 只讀 seal hash 明示且通過 verify 的 metric archives；輸出實際納入清單與拒絕，來源未決不產生正式平均。
statistics 先檢查輸入與方法，方法缺時封存 METHOD_UNRESOLVED，輸出無統計量／p／效果量／CI，不用零或空檔表示成功。
本輪不實作未核可的統計檢定，故無可驗的正式統計量／效果量；後續獨立 SPEC 決定後補手算及函式庫 oracle 再實作。

## sci-code-verify

聚合重用已驗 group_means；新 hierarchy orchestration 仍驗 hand answer／trace／impact、M0 後 mean 權重／分組／重複 mutation。
⏰ aggregation-levels 概念未建立／judge 未取得；等權只是合成假設，不能升格正式方法。KB 需求留本 repo。
trace／數字由腳本產生；實作通過、檔案、因果與研究者核可分欄，VERIFY 不代填判定。
