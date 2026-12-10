# 動作時間結構：既有資料穩健性診斷實作計畫

2026-12-09（Europe/Amsterdam）｜程式基線 `36330992eefce84c0938b69ae6096a13bf23982c`。
狀態：**PLANNED_NOT_IMPLEMENTED**。本輪只撰寫計畫與參數提案；未新增分析程式、未執行新的合成驗收、突變或真實重算。

## 1. 目的與可回答範圍

在不能補錄的限制下，判斷原兩項候選指標對操作定義、片段處理及資料條件的依賴程度，提供本研究保留探索、限制使用或不採用為主要指標的證據。
重算只評估資料內的穩健性；無獨立真值時，不產生準確率、誤判率、物理速度真值或歷史配置已驗證的結論。
門檻改變本來就可能改變操作性分類；數值敏感本身不等於程式錯誤或方法已被證偽。應同時檢查比較結論、可估性及是否退化為常數。

固定保留：

- `low_speed_fraction`：規則處理後的低速區間數／全部速度區間數。
- `moving_speed_median`：同一錄製內全部保留移動區間的速度合併取中位數；不平均片段中位數，不跨錄製合併速度。
- 新增的重疊、邊界差、規則改變時間及重複錄製變異均為驗證診斷，不新增或替換研究動作指標。
- Score 閘門在本階段永久關閉；不讀取成績欄位作分析，不擬合關聯，不計成績相關係數或 p 值，不藉穩健性縮小門檻範圍。

## 2. 固定上游與已完成的計畫前核對

本輪已唯讀確認下列入口、引用與 seal；確認封存確有 `speed_mm_s`、`centroid_xy_mm`、原始索引、fs 及 filter SOS。這是來源／介面查核，並非新增方法驗收。

| 角色 | 研究根相對路徑 | FINAL_HASHES.json 的 SHA256 |
|---|---|---|
| 最終入口 | `6.Reproducibility/motion_time_reference_delivery_20261208_01` | `2a5d37e3dc7e6d4abdda71d98cd447c664d88c2f692d4a10071ff9e0ead56413` |
| 現行盤點及完整重播套件 | `6.Reproducibility/motion_time_reference_audit_20261208_03` | `e4e7ff7d6cc464eb1dff8bbcf631c346d470e4db704cfcc8210f9847de576bd7` |
| 其封存後驗證 | `6.Reproducibility/motion_time_reference_validation_20261208_02` | `e26d5e4d462e427acc554b510eba1cfe3bda507e1318a54e52f0dfc2a30e9ec7` |
| 速度與原分段來源 | `6.Reproducibility/motion_time_structure_feasibility_20261207_01` | `98890ca0029270e1e52393abd3c2c58bf9cf27775c8b44e0504ccab77d6fc850` |
| 速度來源的封存後驗證 | `6.Reproducibility/motion_time_structure_validation_20261207_01` | `cd02d67a42755a65e9273c0a080703dc694a1b9d4bcac5b9af94782856f99b7a` |

正式執行時重新核對：入口 PASS、references 角色唯一、子 seal、驗證指向的 report／seal 完全相同，並沿 `packaging_reuse.json` 追溯數值承接。拒絕 INCOMPLETE、額外檔案、版本衝突及任一 hash 不符。
不得搜尋「最新」階段或依日期／相似檔名選版本。來源與結果只從上述固定鏈追溯；母集合逐筆承接，不將既有可計算筆數硬編碼為成功條件。

## 3. 共用訊號、集合與參數契約

| 項目 | 固定政策 |
|---|---|
| 任務與窗 | LargeFlick／SmallFlick／SmallTrack 各20秒，GridShot 150秒；沿原 staging 起點、原生 fs、原始零起半開索引 |
| 主標記群 | M1/M2/M3 等權 XY 質心；Vicon MOS 對應沿舊唯一標籤政策；不要求手指、M4 或 heading |
| 有效性 | 主三標記整窗有效；主分析不補值；原不可估列與原因保留，不重做舊缺失及 SmallFlick M2 敏感度 |
| 速度軸 | N 個位置對應 N−1 個前向速度區間，D=(N−1)/fs；不補尾值，不扣 first_frame，不重採樣 |
| 基準濾波 | 二階 Butterworth，12.468827930174562 Hz，SOS 雙向，odd，padlen=9；原窗座標一次處理 |
| 分類 | 全部固定 T=1/2/5/10/20/50 mm/s；v>T 才為移動，等號為低速；無主要門檻 |
| 片段基準 | 先合併內部低速缺口 <0.05秒，再去除移動島 <0.10秒；各一次、等長保留、窗首尾低速不合併 |
| 缺值與空集合 | 無移動時中位數 null；一個可用錄製不能產生 SD；空交集、無重疊、無重複分列原因，均不填0 |
| 集合比較 | 每個指標獨立記有效集合；跨設定列出完整母集合及共同可估集合，分開呈現，不隱藏設定造成的不可估 |
| 分層 | 任務分開、儀器及原生 fs 分層；不同儀器的受試者與配置差異不能當作 fs 的因果效果 |

第一階段只讀封存速度，不再濾波。第二階段讀原始 C3D 儲存座標，每分支獨立處理一次；C3D 生成前的追蹤平滑歷史若未知，持續標未確認。
原三標記的主分析集合不因第二階段而擴大；兩標記診斷不能挽救主分析缺 M2 的錄製，也不能替代原三標記指標。

參數提案見 [PARAMETERS_PROPOSAL.json](PARAMETERS_PROPOSAL.json)。新網格只是事前固定的工程壓力情境，沒有獨立研究有效性依據；正式 SPEC 必須保留此標籤。

## 4. 第一階段：沿用封存速度，優先完成

### P1-A 實際分段一致性

- 對同一錄製、同一原生速度軸，建立六門檻的基準規則 masks；六者全部兩兩比較，共15種門檻配對。
- 輸出：狀態不一致區間數／時間／比例；移動與低速各自的交集、聯集與 Jaccard；兩項候選指標的配對差。
- 某狀態兩邊皆不存在時，其 Jaccard=null、狀態 `ABSENT_IN_BOTH`；另報全移動／全低速，不以空集合相同宣稱有辨識能力。
- 片段使用「同狀態、正長度重疊」的二分圖，保留全部重疊邊。連通分量分為 ONE_TO_ONE、SPLIT_IN_B、MERGED_IN_B、COMPLEX_REPARTITION、ONLY_A、ONLY_B。
- 只有 ONE_TO_ONE 分量計算 B−A 的開始、結束與持續時間差；分裂、合併不硬配成唯一事件。碰到窗首尾的相應邊界差=null，持續時間差註明為可見窗內長度差。
- 不使用「誤判」「邊界誤差」「真值」命名上述設定間差異。不同錄製沒有事件同步，不作逐事件／逐樣本時間配對。

### P1-B 片段規則影響拆解與網格

- 對每個 T 依序保留 `RAW_THRESHOLD`、`AFTER_GAP_MERGE`、`FINAL_AFTER_MINIMUM`，各自計算原兩項指標。
- 逐區間保存合併新增、去島移除、曾新增後又移除的 mask；核對最後低速數差等於「移除數−新增數」，不可把重疊處理重複計成獨立時間。
- 中位數是逐階段輸出，不能把各步差異解釋為互不影響的因果效果；任一階段無移動時差值保留不可估。
- 固定最短移動秒數 `[0,0.05,0.10,0.20]` × 合併秒數 `[0,0.025,0.05,0.10]` × 全部六 T；原規則是其中一格，0表示停用該步。
- 每錄製保存96個完整情境摘要；每個 T 的替代規則只與原規則比較，共90種配對，不展開所有情境的任意兩兩組合。
- 仍以秒數比較原生區間長度，保存各 fs 的有效樣本門檻；不先把0.025秒等數值四捨五入成相同樣本數。

### P1-C 門檻附近速度分布

- 對每個 T，固定相對帶寬 r=`[0.05,0.10,0.20]`，計算閉區間 `[T(1−r),T(1+r)]` 的區間數與時間比例。
- 分母固定全錄製速度區間數，另列等於 T 的區間數；不只在最後保留的移動集合內統計。
- 同時畫全速度分布及六 T 的位置；帶寬是診斷假設，不是量測不確定界。分布谷底、近門檻比例或分群結果均不能據以選 T。

### P1-D 同條件重複錄製與比較穩定性

- 以 subject×task×condition×system 分組，使用每錄製一個原指標值，分別輸出可估 n、等權平均、sample SD（ddof=1）、最小／最大及錄製配對的絕對差。
- 有兩個以上可用錄製才計 SD；單次／無有效值輸出原因。GridShot 無重複者為 `NOT_ESTIMABLE_NO_REPEATS`，不填0。
- 同組多個配對共用錄製，保留唯一群組與錄製數；配對數或影格數均不當成獨立樣本數。不計 ICC、不推論 test–retest 準確性或量測誤差。
- 在基準規則六 T 間，對同人、同任務、同條件錄製配對，描述兩項指標的排序是否翻轉、是否相等，以及共同可估覆蓋；不計成績相關係數或 p 值。
- 不跨任務混合原始尺度。不同 T 的移動中位數因無移動而缺值時，完整可用版與固定共同集合版並列，不能只呈現較一致的一版。
- 本輪不新增條件效果模型；若未來要比較條件對比方向，先另固定對比、彙整與集合規格。

## 5. 第二階段：額外診斷，與第一階段分開交付

### P2-A 錄製內時間穩定性

將 n=N−1 個原速度區間以 `floor(k*n/3), k=0..3` 分成前／中／後三段；全部區間恰好使用一次。
使用全窗已建立的基準規則 mask 切片，不在每個小窗重新套合併／去島，也不重新濾波。各段計算原兩項指標及曝光時間，保留原始索引與局部 censored 狀態。
核對各段低速時間及曝光相加等於全窗；局部中位數不能平均代回全錄製中位數。只描述錄製內變動，不推論練習、疲勞或心理階段。
合成極短輸入如產生空小窗，其指標=null、狀態EMPTY_TIME_BIN；不能把空小窗當成全低速或補成0。

### P2-B 標記依賴性

只對原三標記主集合，固定另外計算 M1/M2、M1/M3、M2/M3 三個等權 XY 質心速度分支，濾波與窗相同，逐 T 與三標記基準比較。
先核對原始 C3D hash、標籤、單位、fs、索引、有效性，再讀座標；保持原主集合，手指／M4 不參與納入判斷。
差異可能同時包含標記位置與真實旋轉作用；不能把它全稱為追蹤誤差，不能挑最穩定標記對替換主指標，不能以剛性距離估全部共同平移或手指皮膚誤差。

### P2-C 濾波與端點設定依賴性

固定單因素比較：原設定；cutoff=6／20 Hz（其餘原設定）；padtype=even／constant（其餘原設定）；padlen=21（其餘原設定），共六個分支。
這些替代值僅為工程壓力情境，沒有研究最適性的宣稱；不作 cutoff×padding×標記子集的全交叉，報告明示尚未檢驗跨軸交互作用。
各分支從同一原始窗座標各濾一次、維持二階及原生 fs；無法支援 Nyquist／長度的分支保留 `NOT_SUPPORTED`，不自行降 cutoff 或改窗。
保存實際 SOS、padlen樣本／秒、全部六 T 的兩指標與 mask 差異。既有各裁0.25秒敏感度沿固定 seal 引用，未必重算；需要核對時只切片，不再濾波。
原三標記、原濾波分支必須先與封存速度及分段核對。速度數值容差與分類相等分開；浮點值跨 T 的差異逐格保留，不用容差偷偷改分類。

## 6. 實作切分與資料介面（均為計畫中）

| 新檔案／驗證單元 | 計畫介面與責任 | 可沿用 |
|---|---|---|
| `tools/motion_time_robustness_masks.py` | `stage_masks`、`compare_masks`、`segment_overlap_graph`、`rule_grid`；純計算 | 舊 segment_speed、summarize 作基準對照，不能當唯一 oracle |
| `tools/motion_time_robustness_summaries.py` | `near_threshold`、`repeatability`、`time_bins`、`compare_recordings`；純計算 | 原錄製層級欄位及分組身分 |
| `tools/motion_time_robustness_signals.py` | `subset_speed`、`filter_branches`；只接 raw 座標 | point_data／locate_mouse、原濾波政策 |
| `tools/motion_time_robustness_run.py` | 唯讀預檢、allowlist資料擷取、階段執行、繁中報告及封存 | reproduction_io 的路徑、hash、seal 契約 |
| `tools/motion_time_robustness_validate.py` | 封存後獨立重算與表格／圖檔／版本核對 | archive reader 可共用，數值 oracle 分開實作並揭露依賴 |

本目錄下依上述計算單元各建 SPEC／inputs／checks／trace／impact；每個計算單元控制在1–4個核心函式。資料列必有 recording key、task、system、fs、原始樣本範圍、threshold、rule/filter/marker branch、status、reason及來源hash。
第一階段讀 `recordings.json`、`threshold_sensitivity.json`、`trials/<recording>/speed.npz`、`segments.json` 及必要 provenance；只擷取必要身分、速度與索引欄位，忽略其他舊指標欄位，不讀 Score cells 作分析。
NPZ以 `allow_pickle=False` 讀取；核對軸長、fs、單位、filter、原始區間與母集合。每個有效基準錄製須能重現封存六 T 摘要及分段，否則拒絕正式重算。
逐錄製處理並快取同一原速度；規則網格與配對以串流彙整，避免保留所有錄製的全部mask。逐區間狀態可按錄製／分支以NPZ或packbits保存，另記原始長度、bitorder、fs及offset，獨立核對解包後不多出尾端填充樣本。
JSON／CSV保存摘要、重疊圖與原因，不把每個配對的完整布林陣列反覆展開成大量JSON；時序仍須能由封存mask及原始索引完整重建。

## 7. 工程驗收與合成已知答案

下表是**計畫中的已知答案**，不是已執行結果。實作前先寫可執行 checks，對暫存參考及其突變證明鑑別性；正式實作再跑同類型錯誤與所有引用測試。

| 合成案例 | 必要已知答案／來源 |
|---|---|
| A=[1,1,0,0]，B=[1,0,1,0] | 不一致2/4；移動與低速 Jaccard各1/3；逐元素手算 |
| A=B且全低速 | 不一致0；移動 Jaccard=null／ABSENT_IN_BOTH；低速Jaccard=1；仍標退化 |
| fs100，v=10九格／0四格／10九格，T5 | 先合併得到22格移動，去島不移除；不能改成先去島 |
| 10格移動／5格低速／10格移動，fs100 | 移動等於最短時間保留；低速等於合併時間不合併 |
| v=50格10、20格0、20格30 | 移動區間合併中位數10，不是片段中位數平均20 |
| A=[10,30)，B=[12,32)，fs100 | ONE_TO_ONE；開始／結束差各+0.02秒，持續時間差0；手算 |
| 一個片段對兩個不相連片段 | SPLIT分量，保留全部重疊邊，不硬配唯一邊界；朴素全配對oracle |
| v=[4,5,6,8]，T5，r0.2 | 閉帶[4,6]比例3/4；不能只計最後移動集合 |
| 重複值10/20/30 mm/s | 等權平均20，sample SD10；單次SD=null；statistics獨立核對 |
| 10速度區間切三段 | 邊界[0,3,6,10]，曝光相加完整；不重套局部片段規則 |
| 共同等速／以群質心為中心旋轉的剛體 | 前者各子集等速；後者子集質心可移動，不能將差異全歸誤差 |
| 原生fs、非零起點、20/150秒、窗內外缺失、單位 | 索引／分母／拒絕原因正確；不得重採樣或補值 |

純量比例／時間及確定性彙整 atol=1e−10；BA vs SOS速度 atol=rtol=1e−8；已知等速內部 atol=1e−3。這些僅為工程數值容差，不能充當研究有效性門檻。
M0先在暫存副本執行。突變至少涵蓋：反轉 > 為 ≥、交換步驟、忽略等長、分母+1、漏offset、用交集當聯集、空集合填1、split硬配、邊界正負反轉、SD ddof=0、單次填0、分組漏condition、先平均片段中位數、局部重分段、質心用sum、漏單位/fs、重複濾波及Score閘門失效。
每列保存 checks 與相關repo測試的 assertion failures、errors、exit code；程式崩潰不算攔截。等價／存活突變照實列出，不以總百分比掩蓋。
數值oracle使用獨立逐元素掃描、朴素區間重疊／圖分量、純量排序中位數、statistics SD及BA濾波；共用reader、archive及重用驗收案例的依賴要明示。

## 8. 判定規則與方法狀態

| 層級 | 可自動判定 | 不得自動推論 |
|---|---|---|
| 工程 | 與規格／已知答案／不變量相符，或明確失敗 | 工程PASS不提升方法 |
| 資料內診斷 | 變動幅度、分裂合併、排序翻轉、退化、可估集合變動、分支不支援 | 不稱真值準確性、物理誤差或真正靜止 |
| 研究用途 | 產生判定所需表格及理由候選 | 不自動簽核「主要指標可用」，不代填status.judge |

研究可接受的比例差、速度差、邊界差、重複錄製變異及最小有意義差異全部維持 null。舊工程穩定標籤只作歷史結果引用，不沿用作新方法PASS標準。
程式可報「觀察到排序翻轉」「全低速」「無移動中位數」「設定相關不可估」等事實旗標；數值接近0另報工程精度資訊，不以數值容差界定研究重要性。
報告以兩個指標分開列「有條件保留探索／限制用途／不建議主要使用」的證據與限制，研究者決定欄留白。不得只因某些人、任務或窄T範圍比較穩定就挑選該子集。
即使所有既定情境相近，最多支持「在已測設定內穩健且非退化」；獨立參考不足、方法PROVISIONAL及八項Score未評估狀態不變。
依 sci-code-verify，KB `origin/main a5cb69ab9edaba5d951831fd12896ad221bfeb51` 的 numerical-differentiation-noise、residual-analysis-cutoff、rigid-body-cluster-tracking 之 judge 均 null；重複性／內部穩健性與外部有效性之學習需求另留本專案，不修改KB或替使用者撰寫理解。

## 9. 執行里程碑及交付

| 階段 | 工作 | 進入下一階段的條件 |
|---|---|---|
| M0 計畫（本輪） | 本文件與參數提案、唯讀上游及介面查核 | 文件內政策完整；所有未執行項明示 |
| M1 事前SPEC與工程 | 分單元SPEC、checks、暫存參考鑑別、實作、trace、oracle、M0／突變／回歸 | 數值與集合契約通過；無未解釋errors；不能以方法容忍度未核可冒充工程失敗 |
| M2 唯讀preflight | 來源鏈、NPZ、母集合、身分／重複結構、來源bytes及基準六T重播 | PASS且seal；衝突保留INCOMPLETE，不能換來源繼續 |
| M3 第一階段 | P1-A／B／C／D，全母集合與不可估列、獨立核對 | 完整繁中報告、圖表、來源前後hash、freeze與seal |
| M4 第二階段 | P2-A／B／C，原始C3D需先滿足預檢；與M3分開封存 | 不改M3；每分支保留理由與全部預定設定 |
| M5 封存後驗證及交付 | 外部獨立核對、凍結入口smoke、最終索引與固定seal | 全部引用可重播；研究判定仍獨立於工程 |

每階段用新目錄；P1結果不能用來挑選或修改P2預定參數。需修訂時先建立新的規格／設定版本，再執行；原分支繼續保留。
計畫中的輸出至少包括：recordings、mask_comparisons、segment_components、rule_stages、rule_grid、near_threshold、repeatability、recording_order_comparisons、time_bins、marker_sensitivity、filter_sensitivity及not_estimable_reasons的JSON／CSV；未執行模組標NOT_RUN，不能給空表假裝完成。
圖表：同錄製六T時序、規則三階段、規則網格、近門檻分布、重複錄製連線／SD、時間三段及第二階段配對圖；PNG／SVG附表格來源、實際n、原始時間軸與PROVISIONAL標示。
範例固定依task×system×來源清單順序選取，另依預先列明的退化／分裂／無移動原因選例；不使用Score，不只展示穩定案例。若按診斷極端值選圖，明示規則並同時提供完整表。

所有真實資料、例外、表格、圖、來源快照與結果只寫研究根新的 `6.Reproducibility/motion_time_robustness_<stage>_<unique>`；版本庫只放通用程式、規格與純合成證據。
每個研究階段保存config、run、references、輸入前後hash、code_version、frozen code、RUN.ps1及FINAL_HASHES.json。凍結套件須包含入口會hash／讀取的測試、fixtures、設定與必要來源，並從版本庫外的新工作目錄實測。
沿 `.venv-analysis`，不安裝／更新依賴、不執行歷史driver、不覆寫來源／舊規格／工程證據／封存、不自動commit或push；保留其他未提交工作，檢查Git換行轉換與提交前後bytes。
本單元將有自己的保存／encoding／purity／allowlist guards；不能把舊單元的固定新增檔名allowlist直接套用到新單元。若需要較大raw分支，先檢查資源並逐錄製處理，不把全部C3D載入記憶體。

## 10. 計畫中的重播命令

以下是**待實作CLI契約，現在不可執行**；實作後用純合成smoke核對，再將實際命令寫入各新階段RUN.ps1。`$studyRoot`由使用者環境提供，`NEW_*`必須未存在。

```powershell
$analysisPython = (Resolve-Path 'LabProject/non2run/.venv-analysis/Scripts/python.exe').Path
$entry = 'LabProject/non2run/tools/motion_time_robustness_run.py'
& $analysisPython -B $entry engineering --output 'LabProject/non2run/verification/motion_time_robustness/evidence_NEW'
& $analysisPython -B $entry preflight --data-root $studyRoot --config 'LabProject/non2run/verification/motion_time_robustness/analysis_config.json' --output (Join-Path $studyRoot '6.Reproducibility/motion_time_robustness_preflight_NEW')
& $analysisPython -B $entry analyze --data-root $studyRoot --preflight 'PREFLIGHT_RELATIVE_PATH' --preflight-seal 'PREFLIGHT_SHA256' --phase primary --output (Join-Path $studyRoot '6.Reproducibility/motion_time_robustness_primary_NEW')
& $analysisPython -B $entry analyze --data-root $studyRoot --preflight 'PREFLIGHT_RELATIVE_PATH' --preflight-seal 'PREFLIGHT_SHA256' --phase secondary --output (Join-Path $studyRoot '6.Reproducibility/motion_time_robustness_secondary_NEW')
& $analysisPython -B $entry validate --data-root $studyRoot --report 'REPORT_RELATIVE_PATH' --report-seal 'REPORT_SHA256' --output (Join-Path $studyRoot '6.Reproducibility/motion_time_robustness_validation_NEW')
```

## 11. 方法項、參考與下一位實作者

新增秒數網格、近門檻帶寬、三等分時間窗、兩標記對照及替代濾波值均是暫定診斷決策；其影響要由impact腳本實測，不能用本計畫文字當已驗證結果。
實作者先讀本計畫、參數提案、[原分段SPEC](../motion_time_structure/SPEC.md)、[獨立參考SPEC](../motion_time_validation/SPEC.md)與[增量02](../motion_time_validation/SPEC_02.md)，再完成M1；先不用讀成績或重跑舊主分析。
原單元不修訂。本計畫只是新增既有資料分支，不撤銷「獨立參考不足」結論；需要改研究範圍或Score政策時必須另立規格。
方法閱讀線索：[NIST量測特性](https://www.itl.nist.gov/div898/handbook/mpc/section1/mpc11.htm)將偏差、變異及不確定性分列；[SciPy sosfiltfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)列明padding／padlen。它們不提供本研究的速度門檻或誤差驗收值。

```mermaid
flowchart TD
  accTitle: 既有資料穩健性診斷的實作與判定流程
  accDescr: 固定上游與工程SPEC後，封存速度支援第一階段診斷；原始C3D支援第二階段。工程驗收與研究判定分開，Score不在此流程內。
  A[固定PASS與seal來源] --> B[單元SPEC 合成oracle 突變]
  B --> C[唯讀預檢與基準重播]
  C --> D[封存速度 P1四項診斷]
  C --> E[時間切片及原始C3D P2三項診斷]
  D --> F[完整表 圖 不可估理由]
  E --> F
  F --> G[封存後獨立核對與凍結入口]
  G --> H[研究者依用途判定]
  H --> I[探索保留 限制用途 或不採主要]
```
