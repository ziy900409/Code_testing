# 封存導航規格

範圍是封存導航與來源鏈，不執行科學計算。通用程式只使用標準函式庫，不匯入科學模組，不讀取訊號值、表格 cells 或模型估計值。研究 policy、實際狀態與檢查詳細內容只在研究根目錄。

使用 reviewed policy 指定 definition、role、current_for／historical_for／supporting_for、data_completeness、method_status、獨立驗證範圍與有具體 scope 的接續關係。原 run metadata 與 policy 判讀分欄保存。current 必有用途、定義、存在的依據與已核對 manifest；I–M 不得成為 M–R 當前角度。原 metadata 定義衝突必須揭露。沒有研究者／方法依據的封存不得升格為方法核可。

所有 stage 都有穩定 id；上層階段、含 stage-control marker 的子階段逐一列出，其餘子目錄完整列目錄。每個階段獨立判讀 INCOMPLETE，不繼承父失敗。manifest 僅檢查列入檔案；支援舊 map／record-list，未知不猜。依賴用記錄的固定 seal 核對；無固定 hash 保留 UNPINNED。原始來源 hash 只核對宣告範圍，不聲稱全研究來源完整。

以新快照保存本次生成內容與既有導航 bytes，禁止覆寫既存快照。before／after inventory 檢查研究檔案集合與 bytes 未變。獨立於研究 seal 管理導航，不建立全根科學 seal。一般 console 不洩漏真實例外。query／check 不寫檔。實際寫研究區須用權限工具。

合成驗收需涵蓋：舊 hash 格式、未知格式、重複／損毀 metadata、安全路徑、symlink／junction 拒絕、缺檔／bytes mismatch、重複 id、斷鏈、目錄完整性、current 依據、M–R／I–M 區分、父子狀態、快照不可覆寫、導航舊 bytes 保留、唯讀 check 無寫入、來源 opaque bytes 核對與前後封存集合不變。
