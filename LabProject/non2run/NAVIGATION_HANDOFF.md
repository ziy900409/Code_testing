# 研究導航交接

## GridShot 150 秒 JASA 疲勞支線補充（2026-12-10）

新增規劃中之十二人（Vicon + Cortex）GridShot 150 秒 EMG 疲勞斜率探索支線：先讀 [GridShot JASA HANDOFF](verification/gridshot_jasa_fatigue/HANDOFF.md) 與 [SPEC](verification/gridshot_jasa_fatigue/SPEC.md)。目前僅完成事前規格起草與研究區 Cortex 唯讀預檢封存（尚未實作或執行真實分析）；既有研究區導航快照未重建，不應因此忽略本支線，亦不可將預檢誤認為已完成科學交付。

追溯原始 EMG 重算及已完成的 M–R 角度探索時，先讀 [原始流程操作說明](verification/emg_cohort/README.md)。下列條件活動交接是後續支線；兩者出版 metadata 欄名及檢定不同，不能猜同一 schema 或混用 p 值。原始／條件流程均不因舊導航尚未列入就視為未完成。

## 條件活動補充：下一輪先讀（2026-12-03）

本輪實作提交 `c4a4c01`，原始 EMG 核心提交 `3602347`；[條件活動 HANDOFF](verification/emg_condition_activity/HANDOFF.md) 記錄目前完成狀態、入口與未決方法。研究區既有導航 POLICY／CATALOG 未在本輪重建，不能因舊導航未列出本輪階段就認定產物不存在，也不能依目錄日期自行提升 current。

先核對本輪獨立核對封存的 `run.json`：PASS、report 相對路徑與 report_seal_sha256；再核對該報告的 `FINAL_HASHES.json`、`run.json`、`publication_provenance.json` 及分析階段的 `input_archives.json`。讀取實際研究路徑的程序與多候選處理見 HANDOFF。若要維護研究區導航，另經既有 reviewed policy／新快照流程，不直接改已封存目錄。

本輪已完成條件活動探索，正式 MVC 主指標仍不可估計；通道對應文件與 Vicon 編號差異已有研究者確認，Cortex 延遲／漂移無紀錄。以下為較早導航交接，保留其當時狀態。

先讀研究區 `6.Reproducibility/README.md`、`navigation/CURRENT.md` 與主題頁；工程入口見 [操作說明](ARCHIVE_NAVIGATION.md)。歷史提案保留在 PROGRESS 與 REPRODUCTION_PLAN 下方，不能代替當前導航。

起始 HEAD 已核對為 b88e069；本輪沒有假定參考提交等於 HEAD。已有 heading staged 變更與 PROGRESS staged／unstaged 內容，需以獨立 index 提交導航增量，原 index blobs 與工作檔保留。沒有 push、安裝依賴、接硬體、第三方通訊或重跑舊證據產生器。

實際階段名、來源配對、固定 seal、檢查紀錄、歷史／current 判定只在研究區 POLICY、CATALOG 與快照，不複製到合成 fixture。重跑 build 使用新的唯一快照；check 完全唯讀。先看當次 CHECKS 和 archive_invariance，再根據研究問題選 report／tables／checks／code／SPEC／VERIFY。

M–R 與 I–M 已分開；來源證據可跨歷史定義重用，但角度有效性與角度結果不可混用。獨立數學／統計核對適用同一資料的實作驗收，不能宣稱新的獨立研究驗證。Heading 選定研究量與舊全域面積／診斷重算分開；EMG 儲存品質與正式 RMS／%MVC 可用性分開。方法未決內容必須保留，詳見研究主題頁。
