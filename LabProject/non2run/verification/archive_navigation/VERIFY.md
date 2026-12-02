# 封存導航驗收

驗收對象是導航的目錄、狀態、來源關係與版本保存，不是科學數值或研究方法。規格見 [SPEC.md](SPEC.md)，操作見 [ARCHIVE_NAVIGATION.md](../../ARCHIVE_NAVIGATION.md)。

可重跑 `python -B LabProject/non2run/verification/archive_navigation/run_checks.py`。本入口只產生這個新單元的合成 ACCEPTANCE.json，不重跑舊證據產生器。現有分析環境可直接使用，無新增依賴。

19 項合成測試涵蓋 stage 與所有子目錄完整列舉、穩定／重複 id、跨平台路徑拒絕、symlink／junction、導航斷鏈、未知／舊 hash 格式、重複 manifest target／JSON key、缺檔／bytes mismatch、metadata 損毀、list 型 CHECKS、current 依據、M–R／I–M 衝突、跨主題來源證據重用、artifact hash 與 stage seal 分別處理、父 INCOMPLETE 與 batch／child 狀態獨立、失敗嘗試個別檔案 hash、前後科學封存 bytes、舊導航保存、不覆寫快照、唯讀 check 不寫檔、失敗快照保留、產生器不改動 reviewed policy、圖表入口去重及 CLI 建立／查詢／唯讀檢查實際 subprocess 路徑。

程式只匯入標準函式庫，合成 fixture 不含真實研究路徑／受試者檔名，新增文件使用 UTF-8；機器可讀結果見 [ACCEPTANCE.json](ACCEPTANCE.json)。

真實資料盤點、各階段用途判讀、來源 hash、manifest 查核範圍與時間、目錄／連結問題、前後檔案集合及未決項全部保存在研究區 navigation 快照。既有 manifest 不改、不重新簽署。PASS_LISTED_FILES 不保證未列入檔案；observed seal 不補作歷史固定 pin。早期紀錄缺少固定 pin 時保持 UNPINNED。研究方法未決內容不因檔案封存提升。

工程解析器初版對 list 型 CHECKS、檔案層依賴與父目錄內 batch seal 的誤判，已由新增合成測試覆蓋；研究區首版快照保留，修正版寫入另一個新快照。科學封存沒有為了導航而更動。
