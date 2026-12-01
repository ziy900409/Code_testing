# MVC 參考表 · 事前驗收

2026-12-01；基線 `3e86dd6`；候選歷史版本保持 `2ec841e6373529f807b6a1c1b56a57ead5189eef`。
依研究者新確認，既有轉換均使用 Delsys 官方工具；此來源事實不提供當年版本／選項或缺失成因的確認。
受控重新匯出只阻擋匯出成因的追加比較，不阻擋本單元。舊 CHECKS／trace／真實階段不覆寫。

## 範圍與介面

只核對既有同一 selection 兩套來源的 MVC 彙整表與已保存通道名；不跑歷史驅動、不濾波、不重取樣、不重算真實 iMVC。
`audit_reference(headers, rows)` 接收原表格值：FileName、可選 time、其餘原通道欄；摘要標籤必須精確為 Max value。
保存原 Excel cell locator、row 順序、公式及 cache；遇公式、缺值、非有限或非數值不以零／skipna 代替。
每通道摘要須為有限正值；逐原始檔列的最大值須與唯一摘要列一致。摘要不必在末列；不把最後一列自動當分母。
重複欄名、缺／多個摘要、沒有來源列、空或重複來源標籤、非有限／缺值／公式均明確拒絕。
`align_reference(reference, requested)` 只接受唯一且精確同名的 requested 通道；保留要求順序與對應分母，不按欄位位置、模糊／去字首或肌群猜測配對。
沒有精確對應只表示需要通道／肌群 mapping，不表示原研究錯配；不得用另一通道補足。
可從固定 Git blob 以 AST 只讀保存候選命名字典及其覆蓋情況；字典作為歷史碼證據，不核可實際貼點／通道，不套入正式訊號。

## 已知答案及鑑別

合成通道 a/b、兩來源列與手列 Max value，欄位重排與摘要列非末列不影響結果；a/b 請求重排必須同步重排分母。
合成已知最大值由 Python max／手算獨立核對；驗收先在暫存參考實作與錯誤副本執行，再實作正式模組。
錯誤副本：最後列作摘要、跨通道共用最大值、忽略名稱按位置、忽略摘要不符、零分母被接受、缺值被略過。
M0 先通過；mutation 的 assertion、errors 與退出碼分列，errors 不作揭露成功。
真實輸出合理範圍只用有限正分母與表格算術一致；不設生理閾值，不把超過 100% 自動視為錯誤。

## 方法與來源界線

| 層 | 判準 | 限制 |
|---|---|---|
| 實作 | 原表最大值／唯一標籤／精確映射合成驗收 | 不證實 MVC 生理適用性 |
| 檔案 | 舊 selection 與 seal、工作簿／通道來源前後 hash、原 cell | 不證實當年實際載入或原始 MVC 計算 |
| 因果 | positional／labelled 合成差異量測 | 未實際錯配前不宣稱既有結果錯配 |
| 方法 | MVC 試次、肌群、濾波／包絡／最大窗定義另待確認 | 新確認只涵蓋官方轉換來源 |

⏰ 濾波、MVC 最大窗及跨設備通道／肌群對應未取得研究者 judge；不建立正式正規化結果。
KB 沿本 session 已讀的 origin/main；新概念 mvc-reference-channel-identity、mvc-denominator-provenance 未取得 judge，需求留 VERIFY。
同步 start-1、analog 相對 index/fs、t_EMG=t_C3D-T 與既有正式窗／頻率保持不變。
程式及合成證據只存 non2run；真實文件確認、cell、數值、操作與報告只存全新 mvc_reference 研究階段。

## 續接診斷與正式驗收（2026-12-01，先定判準）

診斷只讀既有封存與原 XLSX ZIP/XML；原表、既有 probe 及嚴格公式拒絕規則保持不動。
先重現 errors，再依序檢驗：原 cell 型態觸發拒絕、cache 缺失／過期、MAX 範圍錯誤、摘要定位／reader 錯誤。
獨立 XML reader 由 workbook relationships 找第一工作表，保留原 XML bytes、公式、cache、cell locator；不得執行 Excel 或任意公式。
僅診斷完整匹配的同欄 MAX(起格:迄格)：範圍須恰為所有來源列且排除摘要列，原值須全部有限數值。
以 Decimal 原 XML token 最大值、cache token 與 pandas max(skipna=False) 分列核對；cache 一致只作檔案算術證據，不核可公式作正式分母。
逐格獨立重讀與舊 cells／原工作簿／副本 hash 比對，來源前後 hash／size／mtime、舊 seal 及候選 AST 命名字典全部核對。
新診斷輸出須為不存在的研究階段，含 INCOMPLETE、例外保存與最後 FINAL_HASHES；完整性成功不表示 reference 或方法通過。
合成 fixture 先覆蓋公式有／無 cache、過期 cache、錯誤範圍與缺值，不能以診斷失敗作 reader 成功。
共用公式以原 XML shared index／master ref 定位；只支援同一摘要列、master 同欄 MAX 相對引用的水平平移，保留原 f text／attributes 與展開值；缺 master、範圍外或其他公式拒絕，不猜公式。
正式模組 M0 跑全體 repo tests 及既有 checks；相同六類 mutation 在暫存完整 tools/tests 副本執行，兩欄 assertion／errors／exit 分列，扣除 M0 reds。
trace 覆蓋重排、有效與公式拒絕、有效／無效／未解決 alignment；impact 僅用合成假設比較定位、跨通道共用、cache 接受與缺值略過。
新計算只產生診斷／合成證據，沒有真實正規化；新 VERIFY、來源 hashes、UTF-8／隔離／新舊封存 guards 全通過後才 commit，不 push。
