# 任務分散入口 · 實作事前規格

2026-12-01；基線 89a4afa；固定候選 2ec841e；先定介面與判準再實作。
新增來源事實：研究者確認 Vicon data 開頭就是分析起點，十二個來源資料夾分別為不同受試者。原始 source identity／別名／標籤保留，不從檔名另猜身分。
已確認 LargeFlick／SmallFlick、I／B／HS／DA、每試次 20 秒。統計／處理範圍選擇尚待回覆，不因「開始實作」推定所有方法 judge 通過。

## 介面與科學依賴

`task_dispersion.py`：`marker_window(points, residuals, fs, start_1based, seconds)`、`analyse_window(window, fs, filter_config, ellipse_config)`、`ellipse_geometry(xy, radius_factor)`。
輸入兩個已明確對應的 marker，points=(N,2,3)、residuals=(N,2)，不以 zero 當缺失；negative residual／非有限輸入明確拒絕。
Vicon start_1based=1，Cortex 由唯一 staging link 的 start_frame 取得；半開窗依原 relative index/fs，秒數必明示 20，不扣 first_frame。
marker_window 只選一次並回 raw_indices、原時間；未滿 20 秒拒絕，不截短、補零、插值或跨人共用來源。
analyse_window：逐 marker、逐 XYZ 在已選任務窗濾波 → M2−中指 marker → XY → 已驗 ellipse_metrics；保存每一步、fs、單位、原索引及定義，無原地修改。
濾波與 ellipse 參數全部明示；歷史 preset 的順序來自候選 main 285–303／gen_function，係數只作來源重現設定，方法限制仍暫定。
geometry 從同一 xy covariance 的排序 eigenpairs 得 center／半軸／軸比／方向及 ellipse vertices；radius_factor 控制圖，reported area 由獨立 area_factor 決定。歷史 5.99 與 2.45² 不混同，兩個面積分列。
圖為相對位置 covariance ellipse，不稱平均信賴域；長度單位必取來源 POINT:UNITS。圖有等比例 XY，四條件圖共用尺度，不以圖範圍改算指標。

## C3D 與來源入口

`task_dispersion_run.py preflight|run`：只接研究根目錄內明示 cohort manifest／方法設定，新輸出必不存在，沿用 reproduction_io archive/hash 安全界線。
讀取 ezc3d POINT labels／units／rate／N 與 meta_points residuals；XYZ1 第四列不是 residual。[ezc3d 官方 README](https://github.com/pyomeca/ezc3d#understanding-the-output)
raw label 到 M2／finger 的精確 mapping 存每筆 manifest；名稱後綴只產生候選，不憑它認證貼點。碰撞／缺來源／超窗保留逐筆拒絕。
來源查核列所有目標任務候選；Cortex 沒有分期引用的錄製不靜默排除，也不擅認為新試次。capture label 與 staging label 分開。
支線只需動作來源，沒有 EMG／MVC gate。只有完整方法／來源規則具備的工作才進科學運算；其他工作保持 NOT_EXECUTED／METHOD_UNRESOLVED 或明確失敗。
保存程式 commit／工具 hash／環境、輸入前後 hash、原索引、marker label、單位、每步值、trial 指標、圖、納入集合與 output seal。真實 exceptions 只在研究階段。

## 已知答案及整合判準

| 判準 | 確定期待 |
|---|---|
| 起點／20秒 | fs=10、start=3、N=250 → raw [2,202)、200點、時間 [.2,20.2)；header first_frame 不參與 |
| 不足支撐 | N=201、同 start／fs → 拒絕，不變成199點成功 |
| 相對標記與單位 | 加入共同平移不改相對 xy；換 marker 順序反號但面積不變；未明單位不產生有單位研究表 |
| covariance／幾何 | 四點 (±2,0),(0,±1) → sample eigenvalues 8/3,2/3；axes ratio=2；圖幾何面積=radius²*pi*4/3；reported area=area_factor*pi*4/3 |
| 方法傳遞 | 逐步與既有 filtering／ellipse 函式直接呼叫相等；變更 cutoff 使結果改變 |
| QC | negative residual、NaN、重複 marker、label 不唯一、非 20 秒、缺起點／來源明確拒絕，不轉成成功 |
| 一致性／封存 | 同 trial 輸入的單次與批次 payload 相同；source／output bytes 改動可偵測；新舊封存不覆寫 |

## sci-code-verify 與方法

新計算只在合成資料作 line trace／impact／已知答案與 M0 後暫存 mutation；repo／checks assertion、errors 與退出碼分欄，errors 不算 kill。
舊十二單元不修改、不重跑產生器。此次變更是新的組裝／geometry 單元，VERIFY 依本 SPEC，KB judge 不代填。
依賴 ellipse-covariance-definition、residual-analysis-cutoff、aggregation-levels：judge null／未建立，學習需求仍留本 repo。
