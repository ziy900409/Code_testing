# Cortex 時間與同步定義

## 原始 EMG 流程的續接範圍（2026-12-03）

四任務整段 EMG 已採研究者確認時長：GridShot 150 秒，其餘三任務 20 秒；Vicon 第一樣本為任務起點。這些是任務定義，不是 Cortex 同步延遲／漂移的驗證。
新流程已實作執行 `S=(start−1)/fm`、`T=trigger_index/fa`、各通道觀測時間窗 `[S−T,S−T+D)`；不重扣 first_frame、不按固定倍率取點、不補時間或縮短正式窗。缺失／非均勻時鐘與負起點明列拒絕，唯一歷史觸發候選仍僅暫定。
後續條件支線的研究者補充為沒有 Cortex 延遲／漂移紀錄；仍未建立可用的硬體同步證據。貼點對應的新來源只提高通道來源可信度，不解決時鐘與觸發。版本、規格與封存追溯見 [原始 EMG HANDOFF](verification/emg_cohort/HANDOFF.md)。下方「窗長待決」等文字屬當時階段紀錄。

更新：2026-11-30（Europe/Amsterdam）。依據：研究者在本次對話補充的實驗事實。
本文件優先於先前診斷的事件假設；不改寫已完成報告或合成測試證據。

## 研究者已確認

| 項目 | 定義 | 後續實作要求 |
|---|---|---|
| C3D 時間零 | Cortex 開始錄製 | 動作與 analog 依同一錄製時間基準表示 |
| trigger onset | C3D analog 中的 trigger onset | 先以 analog 的實際取樣率換算事件時間，再與動作時間對照 |
| EMG 時間零 | 在上述 trigger onset 開始蒐集 EMG | EMG 零點對應 trigger，不對應人工任務 start |
| 分期時間零 | 與 C3D 時間零相同 | 分期與 C3D 共用錄製基準，不另把 start 設為錄製零點 |
| 分期 start | 人工定義的任務開始；之前可能有非任務動作 | 正式任務分析從 start 起截取；不得把之前亂動納入任務 |
| start 欄位單位 | 影格編號，錄製內第一格記為 1 | 陣列相對索引為 start - 1；任務時間 S = (start - 1) / 動作取樣率 |
| 各 EMG 通道 | 不同通道的採樣時間不同 | 各通道獨立估計取樣率、保留時間向量與有效範圍，不能假設共用一個 fs |
| 正式分析窗 | 研究者稍後確認 | 不自行定義各任務主窗或中頻率窗；現有診斷窗不升格為正式窗 |

## 同步關係

先統一為秒。令 `T` 是 analog trigger onset 相對 C3D 錄製零點的時間，`fm` 是動作實際取樣率，`S` 是分期 start 換算後的時間：

```text
t_EMG = t_C3D - T
motion_start_index = start - 1
S = (start - 1) / fm
任務起點：動作時間 S；EMG 時間 S - T
診斷窗長 D：動作 [S, S+D)；EMG [S-T, S-T+D)
```

每個 EMG 通道以自己的時間欄查找上述區間；不得使用固定倍率，也不得把所有通道裁成相同樣本數來假定同步。
`start` 是錄製內從 1 開始的編號；不要把它直接傳入 0-based iloc，也不要再扣一次 C3D header 的 first_frame。
實際第一個有效 EMG 時間戳若不為零，必須保留其時間值與列號，不能將該列自動重新定義為時間零。
若區間落在 EMG 蒐集之前、超出資料支撐範圍，或含無法處理的時間缺失，明確回報；不截短、補零或外插。
半開區間是目前可執行索引契約；不表示已確認研究設計對任務開始瞬間或正式窗終點的所有方法要求。

## 尚需釐清與驗證

1. `start` 的事件意義、共同零點、影格單位及從 1 計數已確認，且已套入新入口；合成案例含非零 header first_frame、start=1 與 trigger／任務起點不同。
2. trigger 代表的事件已確認。歷史 detecta 規則及獨立連續門檻區段 oracle 已核對；真實候選與敏感度留在新報告。參數的研究適用性仍未核可。
3. 不同通道的頻率不同是已知設定，不能當作異常。原報告中各通道內部的缺失時間戳及等間隔檢查未通過，仍需分別追查匯出精度、缺失與時間軸成因；尚未證明為硬體或訊號異常。
4. 正式窗長及各指標是否使用不同時間窗，等待研究者確認；可先做不依賴正式窗長的時鐘及合成同步驗證。

## 對既有產物的影響

- 基線提交：`93a327e`，保存本次補充之前的環境、程式、測試與診斷介面。
- `verification/timing/SPEC.md`、`VERIFY.md` 保留原始驗證時的假設，閱讀時搭配本決策文件。
- 資料根目錄內 `6.Reproducibility/timing_20261130_02/` 的 Cortex 映射假設「分期事件 = EMG 首有效時間」；該假設已被本次定義取代，不可用作正式同步結果。
- `timing_probe.py` 已接上 `cortex_timing.py`；`verification/timing_cortex/SPEC.md` 先定規格，`VERIFY.md` 保存新驗證。`timing.py` 與舊驗證基線未改。
- 新真實診斷是資料根目錄 `6.Reproducibility/timing_20261130_04/`；沿用 `_02` selection。`_03` 的 Excel 鎖定檔來源雜湊失敗紀錄保留。
- MVC、峰值窗、濾波、校正、角微分座標／樣條與統計的待驗證狀態不變。

## 本次實作／診斷參數的界線

歷史規則維持：前 51 個 analog 樣本的標準差 ×3，n_above=10、n_below=0；以 analog 陣列相對索引除以 analog fs，不扣 header first_frame。
沒有候選、多個候選、非有限 trigger、退化門檻皆不產生同步錨點。基線均值絕對值大於歷史門檻、或候選在基線內起始時亦阻擋；這是保守診斷 gate，研究適用性暫定，未作基線校正。
門檻倍率 .5/1/2 與持續樣本 5/10/20 只作明列的敏感度假設；不據此改用另一組參數。
每通道局部 fs 使用原始連續支撐列的端點估計；沿用先前 0.05 sample 診斷容差，直接按觀測時間找半開窗，不以估計 fs 重建時間欄。
全段不等間距拒絕狀態指觀測時間欄未通過嚴格格點檢查；量化包絡相容時仍不能判定實際採樣非均勻。
完整時間欄診斷與本次局部窗驗收分開；通道間 fs 不同是設定，不列異常。沒有自動修復、排除、重新定義時間零點或跨通道裁短。

## 後續檔案證據（不新增研究方法核可）

同一試次 HPF／CSV 的來源與逐列儲存值已核對；各通道 fs 的 native 原字段與完整 payload 來源位置保存於資料根目錄 `6.Reproducibility/export_clock_20261130_01/`。
有效 CSV 時間字串可由保留的 float32 除法假設重現；其他浮點運算假設與差異也保留。這只驗證表示法相容，不是硬體 clock／當年 exporter 已證實。
內部及尾端空白時間欄與對應 native 原值已定位。不得因 native 儲存值可讀或為零，就補回時間、裁掉資料或認定沒有硬體掉點。
HPF StartTrigger／StopTrigger、C3D ANALOG 字段與 CAP 來源鏈已取得；ANB payload 未解碼，沒有據此改變偵測門檻或持續時間。
研究者不確定軟體版本及 trigger 設備／接線／設定。設定搜尋僅限新報告明列範圍；方法適用性、缺失處理、延遲／漂移與正式窗保持未決。
新工具與驗收見 `verification/clock_export`；既有同步入口、共用時間函式及原科學驅動程式未改。

## Native 來源追查補充（不改同步計算）

同一 selection 的原始 payload 與 reader 完整位元一致；原 descriptor 與 sample index 連續，異常區段的直接 byte offset／hex 與 CSV 原始實體列已保存。
因此可排除本次 reader 自行補零或壓縮索引造成已定位儲存零值；不能由此排除採集軟體佔位或實際硬體掉點。
內部空白段與 HPF data block 邊界關係分列；有效時間下也存在儲存零值，不能由 zero 分類缺失或判定錄製結束。
CAP 引用的 CAL 原文取得 analog 與採集相關字段、writer 字串；它們是可核對的現存檔案證據，尚非當年凍結設定或接線證據。
CAL 格式版本、CAL writer、目前安裝軟體版本及當年 HPF/CSV exporter 版本不混用；TriggerOn 原字段不能代替 analog 偵測參數。
目前官方工具啟動未取得可用匯出介面，沒有官方重新匯出可比較；失敗原因未知。HPF index/event 及 ANB payload 語意仍未驗證。
現行證據：研究資料根目錄 `6.Reproducibility/native_origin_20261130_02/` 的 REPORT、SUPPLEMENT、cortex_settings_evidence 與 FINAL_HASHES。
本次沒有改 start-1、analog 相對 index/fs 或 t_EMG=t_C3D-T；不重扣 first_frame，不改正式窗、重取樣或目標頻率。
trigger 實際接線、極性、門檻、持續時間、多事件規則、延遲與漂移保持未決；新檔案證據沒有新增方法核可。

## 官方入口與設定來源鏈續查（2026-12-01）

本次官方工具可進入 main／Review；歷史啟動失敗未重現，沒有根因修復結論。已核對的匯入格式不含 legacy HPF，仍未取得官方重新匯出，五項比較全部 NOT_RUN。
CAP 引用設定與 backup 原文／writer／檔案時間及相關提案方法頁已補查；未證明為同試次不可變設定、接線或硬體時鐘證據。
真實證據：研究根目錄 `6.Reproducibility/official_reexport_20261201_01/`；一般驗收：`verification/official_reexport`。
這次只做來源與程序觀測；仍用 start-1、analog 相對 index/fs、t_EMG=t_C3D-T，不重扣 first_frame。
正式窗、trigger 參數、延遲／漂移、missing 處理、重取樣與頻率的判定完全維持既有範圍；通道間 fs 不同不構成異常。

## 官方來源確認與獨立 MVC 表驗收（2026-12-01）

研究者確認既有轉換全部使用 Delsys 官方工具；接受來源事實，不推定當年版本／選項、blank／zero 成因或硬體時鐘完整性。
受控重新匯出保留為匯出成因補充比較，不再阻擋獨立 MVC 表驗收；前階段五項 NOT_RUN 不變。
MVC 只驗證現存表算術及精確唯一名稱，並回查公式／cache 原 cell；無效 reference 的 alignment 拒絕不作通道錯配結論。
完整檔案證據在研究根目錄 `6.Reproducibility/mvc_reference_20261201_04/`；實作驗收在 `verification/mvc_reference`。公式拒絕規則保持，診斷 cache 一致不新增方法核可。
沒有修改 start-1、analog 相對 index/fs、t_EMG=t_C3D-T 或 first_frame 處理；正式窗、EMG 重取樣、目標頻率、缺失策略與延遲／漂移仍沿用既有狀態。
MVC 方法、通道／肌群與真實 iMVC 尚未核可；沒有執行歷史科學主程式、完整十二人或統計。

## MVC 歷史讀取／對應來源鏈（2026-12-01）

新單元 `verification/mvc_reference_loading` 只新增來源讀取／對應驗收。原 mvc_reference 的程式、trace、CHECKS 與固定基線 guards 不覆寫。
候選的最後列取值及 .values 除法是可定位的靜態事實；EMG_processing 覆蓋路徑使選定資料的歷史欄序不能認證，不推論已證明錯配。
命名規則、檔案 cell 關係與實際電極／肌群外部依據分層；當年 engine／版本／sheet／cache 行為未決。研究者尚未給 MVC 方法 judge。
新介面嚴格讀公式原值並經 audit／align；缺證據／歧義返回 unresolved。既有 cache 算術只作 diagnostic_only，不能自動提升成正式 reference。
Delsys 官方轉換來源確認繼續接受；舊五項 NOT_RUN、start-1、analog 相對 index/fs、t_EMG=t_C3D-T、正式窗、EMG 重取樣與目標頻率均不變。
真實完整來源鏈及操作僅存研究根目錄新 `6.Reproducibility/mvc_reference_loading_20261201_03/`；本輪 `_01` 的 verifier assertion／INCOMPLETE、`_02` 前版成功封存保留。有效檔案候選仍可有 mapping_unresolved，不誤標為 invalid_reference；沒有真實 iMVC、完整十二人或統計。

## 科學單元及峰秒窗界線（2026-12-01）

新增 peak_windows 僅接收已同步的秒數與各通道原時間／fs，明確驗完整支撐及半開端點，不自行換算或尋找同步錨點。
motion 峰要轉成 EMG peak_times 時仍須 t_EMG=t_C3D-T；分期依 start-1，analog trigger 依相對 index/fs，不重扣 first_frame。此次沒有修改任何同步實作或舊 trace。
歷史 emg_table 固定 ×10／±50 點與 plot_arm_angular 的可傳比例不一致，新 API 不以任一數字當正式秒窗。正式主窗、頻譜窗、峰前／峰後窗、缺失策略、EMG 重取樣與目標頻率均未新增核可。
各單元僅用合成資料，沒有真實訊號截窗、重算 iMVC 或新的研究階段。官方 Delsys 來源事實繼續接受，舊五項 NOT_RUN 不變；硬體完整性、版本／選項、缺失成因與延遲／漂移仍未決。

## 整合階段界線（2026-12-01）

本階段授權依驗收門檻推進每套完整單試次、十二人、統計與比對；沒有沿用舊範圍限制阻擋工程。
新 reproduction 入口在正式窗、missing 策略與其他方法未具備時只做來源／設定 preflight 與明示未執行紀錄。研究目錄 integration_20261201_01 是診斷封存，不是同步或研究結果通過。
合成組裝沿用 start-1、analog 相對 index/fs、t_EMG=t_C3D-T；非零 first_frame 不重扣，不把 EMG 首列設成零，不共同裁短不同 fs。
沒有修改 timing／cortex_timing、舊 trace、正式窗、EMG 重取樣或目標頻率；合成假設不當作正式參數。局部時鐘通過仍不能代替完整範圍及 missing／延遲／漂移判定。
真實 task adapter 尚未驗收，研究者方法未決與 MVC formal_usable=False 保持；Delsys 官方來源事實接受，原五項 NOT_RUN 不變。

## LargeFlick／SmallFlick 相對位置分散的正式窗長

2026-12-01：研究者確認兩任務均採正式任務開始後 20 秒；本支線動作窗為 `[S, S+20)`，見 verification/task_dispersion/WINDOW_DECISION.md。
來源有已確認的分期 start 時，仍用 start-1 及 S=(start-1)/fm，不重扣 first_frame。此次沒有核可歷史 Vicon 主程式的固定 1 秒起點；逐試次正式起點來源仍要查核。
此決策只適用兩任務的整段相對位置分散；其他指標、EMG／頻譜／峰窗未隨之核可，不改既有同步計算或任何舊證據。
