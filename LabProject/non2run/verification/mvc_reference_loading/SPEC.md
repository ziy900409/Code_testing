# MVC 歷史讀取與通道來源鏈 · 事前規格

2026-12-01；起始 HEAD `e5ed1807872a3646436b3f1b133f33e598a034b9`。
科學候選固定 `2ec841e6373529f807b6a1c1b56a57ead5189eef`；候選不等於已證明的當年產出版本。
KB origin/main `a5cb69ab9edaba5d951831fd12896ad221bfeb51`；MVC 兩概念未建立，status.judge 未取得。

## 1. 範圍與權限

先訂規格再實作；舊 mvc_reference 程式、CHECKS、guards、trace 與所有研究封存保持不動。
只靜態讀取固定 git blob／AST；不 import、編譯執行歷史函式或主程式，不計算真實 iMVC。
新正式模組僅提供嚴格讀取及有來源的精確對應；不提供公式/cache 接受權限，也不提供研究方法核可入口。
既有 XML／shared formula／Decimal 診斷以原函式重用，單獨標示 diagnostic_only，不向新 loader 注入 cache。

## 2. 輸入、輸出及原因碼

`load_reference(path, *, sheet, expected_sha256)`：必須指定精確工作表名稱及原 bytes SHA-256。
檔案單次讀入 immutable bytes，再以 openpyxl data_only=False 讀取；保存 actual hash、sheet、headers、rows、逐格 coordinate／型態／raw value。
沿用 audit_reference；輸出 reference（嚴格稽核結果）、status、reason、source、cells、denominator_candidate、formal_usable=False。
missing_source：檔案不存在；missing_source_evidence：缺 sheet/hash；source_hash_mismatch：bytes 不符；sheet_unresolved：精確表名不存在；unreadable_source：格式無法讀取；invalid_reference：原稽核未通過。
候選分母只表示嚴格檔案算術通過；不表示原 MVC 計算／適用性或當年實際載入已證明。
`resolve_chain(loaded, raw_channels, naming_pairs, processed_channels, *, evidence)`：命名採原始 pairs，不先轉 dict 丟掉重複。
每筆 naming／processing 證據包含 commit、path、symbol、line、end_line、blob_hash；processing 另含 selected_source_proven 布林。
external 為每個 raw 名稱對應的文件證據 list（path、sha256、locator）；僅保存「提供文件」，不代判實際貼點。
輸出逐通道 raw → renamed → processed_index → mvc_column → summary_cell，並分列 code_status、file_status、external_status、reasons。
輸出保留 raw 要求順序；audit 與 align 均不可繞過；alignment 失敗時分母為空，不能把 invalid_reference 說成錯配。
missing_naming、ambiguous_naming、name_collision、invalid_raw_channels、invalid_processed_channels、missing_code_evidence、processing_unresolved、exact_mapping_unresolved、external_mapping_unresolved 分開記錄。
重複 key 即使同值仍為歧義；不同 raw 映成同名為碰撞；缺 identity pair 也不得自行補 identity。
processed_channels=None 或 selected_source_proven 非 True，仍可保存條件式名稱／檔案關係，code_status 必須 unresolved。
formal_usable 永遠 False；本單元沒有 researcher judge 的可用性授權機制。文件關係、候選分母、diagnostic_passed 與正式 reference 四者分開。

## 3. 已知答案及鑑別

合成 raw u/v、名稱 a/b，表格欄序 b/a、已知摘要 a=4、b=20、摘要置中；要求 u/v 應得 [4,20]，processed_index 可為 [1,0]。
答案由手列來源值及 cell 座標推出，checks.py 不呼叫正式 helper 計算期待值；repo tests 另立不同數值與名稱的 fixture。
合成缺 pair、重複 key、同名碰撞、重複 raw／processed、無來源定位、條件式處理來源、外部文件缺失均須 unresolved；不按位置／模糊／肌群推測。
無效摘要、缺值與非有限值須 invalid_reference；公式有 cache／無 cache 一律不成為候選分母。
舊 diagnose_summary 重用測試：正常 cache、缺 cache、過期 cache、錯誤範圍、缺來源；即使診斷通過 formal_usable 仍 False。
正式模組 mutation 先 M0，再注入 hash 不符被忽略、第一表取代明示表、按位置對應、缺 pair 補 identity、碰撞放行、條件式來源放行、cache 取代公式、跳過 audit。
repo tests 與獨立 checks 分欄記 assertion、errors、退出碼，扣除 M0 reds；crash 不算 kill。

## 4. 合理範圍、方法及交付

唯一數值範圍為舊 audit 的有限正值與所有來源列最大值相等；不設事後生理門檻。
M1 ⏰：來源同一性／條件式歷史順序；替代為忽略路徑覆蓋，impact 只用合成情境；mvc-reference-channel-identity，暫定。
M2 ⏰：精確命名與外部貼點證據分開；替代為位置／模糊配對；mvc-reference-channel-identity，暫定。
M3 ⏰：公式嚴格拒絕；替代為 cache 自動提升；mvc-denominator-provenance，暫定。
來源報告逐結論列固定 commit、file、symbol／行號及 Git blob hash／SHA-256；原始碼快照與真實清單只寫研究目錄。
同一 selection 必須逐 bytes 保留；所有研究階段（含 INCOMPLETE）保留。新階段只可建立不存在的目錄，外部寫入必須經權限工具。
來源前後 hash／size／mtime、新舊封存、UTF-8、資料隔離、index／commit bytes 與記錄 hash 一致才 commit，不 push。
實作、檔案、因果與方法判定分列；缺實際產出版本／原 MVC 計算／公式更新紀錄／貼點證據時明列未決。
方法學習需求沿用 ../kb-drafts/KB-WRITES.md；研究者判定空白。同步、正式窗、EMG 重取樣與目標頻率不變。
