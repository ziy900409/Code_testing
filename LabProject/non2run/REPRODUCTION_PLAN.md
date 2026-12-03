## 已落實的三方關聯整合與次要端點（2026-12-03）

M–R 夾角、十二人一致原始 EMG 與 Score 的整合已依 [事前規格](verification/angle_emg_score/SPEC.md) 實作、執行及封存；入口與續作見 [HANDOFF](verification/angle_emg_score/HANDOFF.md)。此範圍不再是「尚須另立規格」的提案，也不是正式因果中介或 MVC 方法核可。

已完成唯一鍵／時間窗驗證、端點獨立集合、四任務人內條件調整模型、CR1／t 區間、逐人移除與既定敏感度、繁中圖表／報告、獨立來源及模型重播。研究者確認 Score 越高越好；計分公式／實際時段、正式 MVC、Cortex 延遲漂移仍未解。

後續 accuracy 與 hittcount 的次要探索已依 [自身規格](verification/accuracy_hittcount/SPEC.md) 實作、執行、封存並通過獨立驗證，入口見 [HANDOFF](verification/accuracy_hittcount/HANDOFF.md)。研究者確認accuracy＝100×擊殺數／開槍數、hittcount＝擊殺數；未取得逐筆開槍總數與計分時長，不反推分母、不以分析窗當exposure。A／C固定比較家族、個人固定截距／群聚區間與計數log-mean敏感度均已落實；保留Score主要結果，不依顯著性選端點或肌群。

續接先核對交付run、seal、publication_provenance與獨立驗證的report引用，不依日期選版本，不重做已完成訊號處理。下一個增量限於有新證據的計分分母／時長、正式MVC或同步等問題；變更方法前另訂規格、另建階段。具體研究來源、結果及未決值只留研究區。

## 已落實的原始 EMG 範圍（2026-12-03）

十二人一致原始 EMG 處理、B 與 M–R 夾角探索已實作執行並提交 `3602347`，不再只是提案。完整程式／驗收／來源追溯見 [原始 EMG HANDOFF](verification/emg_cohort/HANDOFF.md) 與其 [SPEC](verification/emg_cohort/SPEC.md)；後續僅條件活動支線依 [自身規格](verification/emg_condition_activity/SPEC.md) 重用原始結果，不新增角度／成績計算。
原始處理不因成績缺失篩選、不混舊摘要，分開保存原始振幅、新 MVC 候選比值與正式正規化缺口。後續重點為正式 MVC 分母、濾波／雜訊適用性及 Cortex 同步／時鐘限制；不得自行重建時間或放寬規則湊人數。三方關聯所需的獨立規格與同集合驗收現已落實於上方整合單元；不把關聯稱為因果解釋。
以下早期階段條件與 I–M 提案保留為歷史，不能覆蓋現行 M–R／EMG 支線已完成的工程範圍，也不能據此提升未核可方法。

## 當前導航優先（2026-12-02）

先按研究區 `6.Reproducibility/navigation/CURRENT.md` 與主題頁選適用階段，再核對 CATALOG 固定來源及 SPEC／VERIFY。[導航操作](ARCHIVE_NAVIGATION.md) 可重跑建立、查詢與唯讀檢查；本次只整理導航，不重算研究結果或重跑舊證據產生器。現行角度為 M–R，以下 I–M 提案保持歷史；來源證據重用須按具體用途判斷。

# 重現計畫與驗收條件

## I–M 角度、SmallFlick 分數與 EMG（2026-12-02 提案）

依研究者明示的I1→I2／M1→M2向量建立四點夾角；先核對舊測試與本輪的名稱、3D／投影及貼點意義，不能直接沿用有第四點覆寫問題的候選函式。規格見 `verification/finger_angle_score/SPEC.md`。
分數與1.Motion配對工作簿已唯讀盤點，研究者補充儀器範圍後有完整唯一的錄製候選；保持原標籤、錄製／分期編號、公式／cache及來源hash。下一步驗四點訊號與正式pairs，不以候選數量當正式通過。
主要提案為SmallFlick同一人角度較大時Score是否較高，分開受試者內／受試者間關係；accuracy／hitcount、heading及EMG列次要，不先推定角度造成分數改善。新方法與統計SPEC須在看角度–分數結果前固定，原分析封存不改。

## 現行高面積診斷支線（2026-12-01）

依 `verification/dispersion_diagnosis/SPEC.md` 固定四項假設、指定個體四條件與既存同條件對照；只讀正式封存及原來源。先驗新診斷數學單元，再保存逐試次時間著色圖、原始／濾波訊號、分段 covariance 與額外三點座標探針，最後獨立重算核對。
研究根目錄 `dispersion_diagnosis_20261201_01` 保存第一層診斷，`_02` 引用其 seal 並保存獨立核對與報告。所有試次、正式20秒窗、方法、權重、納入及p值保留；原成功與INCOMPLETE不改。觀察到的座標貢獻不當作實際動作原因或方法核可；不因此刪除高值或改成mouse-frame正式統計。

## 已確認的需求

- 完整研究對象為 12 人。
- 是否曾手動合併／修改整合表，目前未知；由來源與內容比對追查。
- 所有真實受試者資料及其衍生報告只存於指定的 Asymmetry 資料根目錄。
- 專案進度、工具及不含受試者資料的文件集中在本目錄。

## 階段 A：建立證據清單

1. 固定候選 Git 提交，同時記錄主程式與共用函式的來源雜湊。
2. 盤點原始錄製檔、校正檔、MVC 與分期表；分離資料夾來源識別及檔名別名。
3. 分開檢查任務／條件的獨立檔案數量與試次標籤；保留檔名及分期表兩套編號，不直接將編號差異當成缺檔。完整名單存在資料根目錄，不寫入本文件。
4. 核對每份整合表可追溯的來源；辨識未涵蓋資料、同名歧義及全零識別列。
5. 比對摘要表的命名數值欄位指紋，建立候選合併關係。原始結果保持不動。

驗收：工具能重跑；真實報告存放位置符合規則；預期 12 人與觀察到的來源身分明確分離；來源解析失敗不能被當成已納入。

## 階段 B：恢復可執行環境與方法規格

1. 確認完整 12 人的資料來源與穩定識別。若歷史輸出缺少部分來源，記錄缺口並另行產生完整輸出，不覆蓋舊表。
2. 依候選程式清理可攜路徑、測試片段與分批選取設定；先保存確切歷史設定。
3. 分開固定盤點環境與科學分析環境。套件版本需實際安裝、執行驗證後才宣稱可重現。
4. 在改動科學計算前，另立小範圍規格與驗證：動作取樣率、時間軸／影格索引、濾波、校正、EMG 通道與 MVC 對應、同步與截取區間、峰值附近窗格、缺失值與邊界處理。
5. 檢查以未初始化陣列產生異常值、以索引真假判定是否存在資料等實作線索。確認原因前不改寫歷史結果。

驗收：已知答案與獨立檢查能驗證計算實作；方法選擇保持「暫定」直到具備研究者決策依據。固定頻率常數不能直接當成資料取樣率。

## 階段 C：小範圍重現，再執行全批

1. 每套儀器先選一個有完整來源鏈的試次，在資料根目錄的新輸出區執行。
2. 對照輸入、截取樣本數、時間／單位、校正、MVC 及主要指標。數值容差由方法與計算規格訂定，不以讓結果通過為目的調整。
3. 保存「忠實執行歷史方法」與「修正已驗證問題」兩種結果的差異及版本，避免混用。
4. 執行完整 12 人；每項任務列出納入、排除、失敗及原因。禁止靜默略過或填零。
5. 明確重建試次彙整、受試者內平均及統計步驟。只在來源完整、指標驗證後產生統計結論。

驗收：一條命令或清楚的順序可重跑；每筆結果可回溯到輸入與版本；所有必要來源均有明確處置；舊結果保持可供比較。

## 決策紀錄格式

階段 B 原始證據在 `verification/timing/` 與資料根目錄 `6.Reproducibility/timing_20261130_02/`，保留原假設紀錄。
後續研究者確認同步事件與分期基準，已在 dbb7ba8 實作；局部新定義驗證見 `verification/timing_cortex/` 與資料根目錄 `_04`。
HPF／CSV 匯出核對見 `verification/clock_export/` 與資料根目錄 `6.Reproducibility/export_clock_20261130_01/`；表示法相容不等於完整硬體時鐘通過。
正式時窗、CSV 缺失處理、trigger 生產參數及其他科學單元仍待決。這不改寫上述完整科學重跑的驗收條件。

一般方法決策記於此處或新增不含受試者資料的 ADR。涉及真實識別、試次、數值或個別排除原因的決策，記於資料根目錄的報告區；此處只記階段狀態與報告相對位置。

| 日期 | 決策 | 狀態 |
|---|---|---|
| 2026-11-30 | 完整研究對象為 12 人 | 使用者確認 |
| 2026-11-30 | 手動整理歷史不明，以可追溯證據查核 | 已採用 |
| 2026-11-30 | 階段 A 使用唯讀盤點，先不重跑科學計算 | 工具、正式報告及驗證已完成 |
| 2026-11-30 | 錄製編號與分期表標籤分別保留，檔案數量另外查核 | 已實作並以合成案例及真實資料盤點驗證 |
| 2026-11-30 | Cortex 分期與 C3D 同零點，start 為人工任務開始；EMG 零點對應 analog trigger onset | 研究者確認；已在 dbb7ba8 套入入口，詳見 CORTEX_TIMING_DECISIONS.md |
| 2026-11-30 | Cortex EMG 各通道分開計算取樣率；正式分析窗稍後確認 | 研究者確認／窗長待決 |
| 2026-11-30 | Cortex start 是影格編號，錄製內第一格記為 1；相對索引為 start - 1 | 研究者確認；已在 dbb7ba8 套入入口 |
| 2026-11-30 | HPF fs 原字段與浮點表示法只作新診斷證據，不自動補時間或裁資料 | 已實作／合成與真實來源核對；缺失策略仍待決 |
| 2026-12-01 | 既有轉換全部使用 Delsys 官方工具 | 研究者確認來源；當年版本／選項、缺失成因及硬體完整性未決 |
| 2026-12-01 | 受控重新匯出保留為匯出成因補充比較，不再阻擋獨立科學單元 | 依本次研究者指示；舊五項 NOT_RUN 原狀保留 |
| 2026-12-01 | MVC 現存表算術、精確名稱與方法適用性分層 | 實作驗收見 verification/mvc_reference；不重算真實 iMVC，方法暫定 |

## MVC 參考表的獨立驗收

`audit_reference` 核對唯一精確摘要、所有來源列最大值與有限正分母；`align_reference` 依唯一精確名稱保留要求順序。
公式／缺值維持嚴格拒絕；`invalid_denominator` 須回查原 cell 型態，不自動解讀為 cache 數值無效。無效 reference 下的 `invalid_reference` 不證明通道錯配。
候選命名字典只由固定 blob AST 保存；不核可實際貼點，不套進正式訊號。原 cell／公式/cache／數值及完整報告只存研究根目錄。
現行診斷為 `6.Reproducibility/mvc_reference_20261201_04/`；前面失敗與成功輪次保留。獨立 XML、Decimal 與 pandas 的一致只證明現存檔案算術，不核可原 MVC 訊號處理或 cache 使用策略。
正式模組 mutation 的 repo／checks assertion、errors 與 M0 分欄，配合合成 trace／impact 及資料隔離 guards；不將參考實作 mutation 代替正式實作驗收。
後續需取得 MVC 試次、通道／肌群對應、濾波／包絡／最大窗與公式/cache 更新／使用證據。尚無研究者 judge，方法保持暫定；未接正式 iMVC、完整十二人或統計。

## MVC 歷史讀取與通道來源鏈的獨立驗收

新單元 `verification/mvc_reference_loading` 保留舊單元的嚴格拒絕與證據；新 SPEC 固定 explicit sheet／bytes SHA-256、逐通道精確 naming pairs 及有來源的處理順序。
固定候選讀取端的最後列／位置除法已定位；入口覆蓋路徑使同一 selection 的當年 processing_data 欄序未決，不作已證明真實錯配的結論。
歷史字典 effective 規則、條件式 schema 投影、檔案欄與 cell、實際貼點外部證據分開記錄；缺證據返回 unresolved，不按位置或模糊名稱補足。
候選分母、diagnostic_only 算術通過與正式可用 reference 分開；新介面沒有 cache 接受或方法核可權限，formal_usable 永遠 False，仍經 audit／align。
合成含重排、缺對應、重複／碰撞、無效 reference、公式有無 cache、過期 cache、錯誤範圍與缺值；新正式邏輯先 M0 再 mutation，errors／crash 不算 kill。
獨立研究來源核對在新 `mvc_reference_loading_20261201_03`，完整報告只在研究根目錄；本輪 `_01` 的獨立 verifier 原因碼 assertion／INCOMPLETE、`_02` 前版成功封存保留。有效檔案候選但 mapping 未決不得誤標 invalid_reference。前後來源 hash／size／mtime、舊封存與新證據 bytes 分別驗證。
當年實際產出版本、依賴／engine／sheet／cache 使用、同試次通道到電極、MVC 處理與公式更新依據仍未決；方法暫定，不接真實 iMVC。

## 科學計算單元續接（2026-12-01）

本次授權建立純計算介面及合成驗收，不修改正式研究方法。[計算清單](COMPUTATION_INVENTORY.md) 固定候選來源、task 使用、依賴與缺口；十二單元的 SPEC 先於實作固定。
順序為 filtering → MVC elementary／calibration → segment_frames → joint_rotation／kinematic_angles → peak_detection／peak_windows；normalization 只作合成診斷；spectrum、summary、ellipse 可獨立驗證。
MVC 原路徑是帶通→各格式 notch→abs→原 fs 低通→歷史 Fourier resample→每試次單點 max→跨試次 max。新驗收不替歷史補時間、不承接路徑覆蓋或外層錯誤預配，不改重取樣。
上臂軸、四點角、offset 分支與頻譜 grid 的候選行為核對另存；提議修正與已確認方法分開。固定 height 選峰介面不冒稱重現 adaptive15 selector，正式峰窗仍未決。
實作驗收以獨立已知答案、line trace、合成 impact、M0 後正式 mutation 及 repo 回歸為準；errors 不算 mutation kill。舊 timing／MVC 証據逐 bytes 保留。
所有方法 status.judge 仍未取得或 null。需要取得：實際產出版本與同名模組解析、原 MVC／校正姿勢來源、通道貼點與正式 reference、濾波／窗／峰／頻譜定義及群組納入／權重。
完整單試次前還須決定完整時鐘／缺失政策、正式主窗／頻譜窗、延遲／漂移評估與 EMG 重取樣／目標頻率；依原同步定義逐通道接入新驅動並逐中間量核對。函式通過不能代替這些條件。
每套完整單試次來源、方法與輸出驗收後，再進入十二人與統計。2026-12-01 本階段已獲依門檻順序執行的範圍授權，不需再次申請；原官方匯出五項 NOT_RUN、受控再匯出的非阻擋地位及所有成功／INCOMPLETE 封存不變。

## 可追溯整合入口與現行門檻（2026-12-01）

[READINESS](READINESS.md) 是現行實作／檔案／方法分欄表；不以合成驗收替代研究者判定。
新入口為 tools/reproduction_driver.py，規格見 verification/integration/SPEC；彙整／統計與比對各有獨立 SPEC／VERIFY。沒有修改歷史主程式或既有科學基線。
完整研究方法缺件時，實作 preflight／dry-run、trial／cohort／summarize／statistics／compare 的明示 manifest 介面及結構化拒絕；正式 task adapter 尚未驗收，不輸出真實研究數值。
manifest 的研究對象與來源身分分層，預期 trial 表明示 provisional，不以資料夾、別名或錄製標籤猜人或改寫分期；實際來源工作全部留狀態，不靜默排除。
每次執行保存 HEAD／工具 hash／環境／原輸入 hash／方法（未決時 null）／納入規則／窗與索引；新目的地必須不存在，所有成功及 INCOMPLETE 保留。重試另建階段並記錄 prior seal。
新封存 FINAL_HASHES 驗 exact file membership 與 bytes，下一階段固定 seal hash；這是改動偵測，不宣稱防止惡意重簽。verify 另重查來源／manifest／工具。
合成 recipe 及圖只作單元銜接證據；正式來源讀取→全部 task branches／中間量→必要圖表仍須未來 adapter 增量驗收。這個工程界線不得包裝成每套完整單試次已通過。
統計只讀驗收封存的指標；設計／納入與方法未具備時記錄 METHOD_UNRESOLVED，不以樣本或試次當人，不產生 p 值／效果量／CI。
舊結果數值配對須認證研究對象／來源別名→task／condition／trial→definition／unit／window→workbook hash／sheet／cell；容差須先具依據，不對齊 Excel 調參。
現行真實階段 integration_20261201_01 的 REPORT、cohort_manifest、逐筆 preflight 與 source_revalidation 只存研究根目錄，沒有正式納入集合；完整研究仍待 READINESS 缺件。
逐來源身分／任務／條件的交付視圖另封存 integration_20261201_02，引用 _01 seal，不追加舊檔。現行來源快照核對一致與既有舊外部文件 drift 的歷史範圍分開。

## 整段任務相對位置分散（研究者範圍選擇）

2026-12-01：研究者選擇每試次整段任務的相對位置分散，比較 I、B、HS、DA。增量規格位於 verification/task_dispersion/SPEC.md；既有科學與整合 SPEC／VERIFY 不覆寫。
先確認實際任務與正式任務起訖，再建立只依賴動作標記的指標／繪圖入口；EMG／MVC 未決不作這條支線的先決條件。面積／軸比的主要次要地位、彙整與檢定仍是待判提案，不由本次範圍選擇自動核可。

後續任務與窗長已明確：LargeFlick、SmallFlick 各以正式任務起點後 20 秒比較 I／B／HS／DA，沿用半開窗。最新增量決策見 task_dispersion/WINDOW_DECISION.md；逐試次正式起點、其他方法與驗收仍需具備，不能沿用歷史固定 1 秒起點或任意裁短。

研究者後續已提供 Vicon data 首樣本為起點及十二資料夾各為不同人的來源事實，並明確選擇歷史定義的濾波／面積、試次等權平均與各任務 rm_anova／Bonferroni 比較。ANALYSIS_DECISION 記適用範圍與方法限制，不將其推成所有研究方法 judge 通過。
實作先 IMPLEMENTATION_SPEC 與 dispersion_statistics/SPEC，再以合成／oracle／M0／mutation 驗收。preflight_01 缺 Vicon 原生 mapping 的初版封存保留，_02 明示引用 prior seal；四個來源規則選出的代表試次獨立核對後，才跑全部歷史來源集合。
歷史 reported area 的5.99與圖半徑2.45保留分列；20秒與新確認的Vicon起點不同於部分候選舊窗，不能宣稱逐值完全等於舊Excel。不同任務的統計 family 範圍、球形性／殘差診斷與實際完整納入必須在研究報告中明示。

現行部分交付保存於研究根目錄 dispersion_results_20261201_01，LargeFlick完整十二人統計／來源及實作oracles通過，SmallFlick完整集合因必要試次標記缺失而拒絕。研究者沒有既定缺失處理規格，維持原試次／個體集合，不以排除或補值換取完整結果。原execution父階段INCOMPLETE及全部子封存保留，新results明示引用prior seal。


## I–M 四點與SmallFlick整合執行交接（2026-12-02）

本節更新本檔前面的提案/僅盤點狀態。新規格/實作與驗收在 `verification/finger_angle_score_execution`、`verification/finger_angle_statistics`；原finger_angle_score提案與舊SOURCE_EVIDENCE/REVIEW原樣保留。
入口 `tools/finger_angle_score_run.py preflight|run`；只寫研究目錄不存在的新階段。正式配對依subject/task alias/condition/capture key，儀器政策、score/capture/staging trial、Motion_File、原cell/公式/cache與四標記原index分欄保存。
20秒窗先截取，再四點座標低通，再I2−I1及R.M.Finger2−R.M.Finger1，用已驗angle_between；主要時間mean、次要時間SD。3D節段夾角不稱純外展角，保留先前口述指別不同；手指R.M.Finger2與滑鼠M2不混用。
研究預檢 `finger_angle_score_acceptance_20261202_01`（初版缺值狀態診斷）與 `_02`（現行正式配對及四標記預檢）均保留。缺分數及無效手指逐筆拒絕，不補值；有效配對規則於來源預檢後、角度–Score結果前固定，依使用者指示每人每條件至少一個有效配對、雙方相同試次等權平均，四條件完整才進模型。
研究分析 `finger_angle_score_analysis_20261202_01` 已完成兩儀器代表、全批與模型，但EMG通道decoder-surrogate序列化失敗，原狀保留INCOMPLETE；`_02` 以可逆JSON escapes重做EMG品質、逐bytes沿用角度/統計/圖並封存，沒有重算模型。獨立統計核對 `_03`；交付入口 `finger_angle_score_report_20261202_01/REPORT.html`。所有真實數值/識別/例外僅在研究根目錄，repo只留通用程式與合成證據。
主問題分開人內角度偏差及人間平均角度，受試者隨機截距、REML/BFGS、normal Wald95%CI；次要三關聯Bonferroni×3，條件六比較另×6。模型不可辨識/不收斂保留失敗，不自動改模型；小群組漸近CI、缺失非隨機、Score計分起訖/算法、貼點及非因果限制明列。
Heading按相同motion hash與窗連既封存primary。EMG已做逐試次儲存QC及介面；通道貼點、完整逐試次同步/延遲/漂移、正式RMS處理及可用MVC分母仍未決，不產正式平均RMS或%MVC，也不阻擋角度–Score。
新單元M0/mutation分開assertion/errors/exit，扣M0 reds，crash不算kill；前版harness失敗保留。原計算單元與舊產生器未改未重跑；UTF-8、資料隔離、來源、新舊seal與index/commit bytes另驗。以獨立index只commit本輪bytes，保留全部先前staged/unstaged，不push。
重新執行需新階段；先讀兩單元SPEC/VERIFY、現行研究REPORT與失敗清單，不改寫成功或INCOMPLETE封存。方法judge未提升，實作/檔案充分性/方法/因果分層，具體EMG與計分來源缺件見研究報告。


## 中指–無名指 M–R 定義更正與內部簡報（2026-12-02）

本節更新本專案當前研究量：研究者明確更正為R.M.Finger2−R.M.Finger1與R.R.Finger2−R.R.Finger1的3D夾角。舊I–M結果/程式/證據/成功與INCOMPLETE均保留歷史，不改名冒充M–R；看過舊結果後同資料再分析，不稱獨立驗證。
新單元 `verification/finger_mr_score` 的SPEC/分單元VERIFY/trace/impact/M0/mutation為本輪驗收；native mapping由固定2ec841e literal核對為RMD1/RMD2/RRG1/RRG2，逐錄製唯一解析，未猜RRD或回退I標記。
入口 `tools/finger_mr_score_run.py preflight|run|verify`；重新預檢全部MR四標記，不沿用IM有效性。原正式20秒start−1、截窗後濾波、向量角mean/timeSD、試次等權/同一有效Score集合及統計方法不變。
研究封存依序為 `finger_mr_score_preflight_20261202_01`、`finger_mr_score_analysis_20261202_01`、`finger_mr_score_verify_20261202_01`。固定來源代表獨立核對先於全批，全部成功試次原C3D/BA/scalar核對及代表/批次逐bytes一致；Decimal/REML profile/GLS/ANOVA/CI另驗。
內部簡報入口為研究root `6.Reproducibility/finger_mr_score_briefing_20261202_01/REPORT.html`：三張16:9繁中主圖、逐人及模型診斷附圖、300dpi PNG與向量PDF、speaker_notes與完整可追溯資料連結。一般95%、CM人內95%、Bonferroni家族同時95%CI清楚區分，不畫個別預測帶或依p值加挑選。
新cohort_sets從全部來源名冊列INCLUDED/EXCLUDED，整人缺Score也明列，修復舊排除JSON漏列；所有n由實際集合產生，沒有固定12群組文字。新報告取代舊定義的當前解讀，但不覆寫舊封存。
主/敏感度/次要保留REML/BFGS/Wald與三項/六項Bonferroni設定；失敗狀態照實，KB judge未提升。角度非純外展、Score起訖/算法、缺失、小群組CI、系統/貼點及非因果限制保留。
Heading按新有效配對集合連同source SHA/原窗之封存primary。EMG/MVC同來源儲存QC引用原封存，貼點、同步/延遲/漂移、正式RMS與分母仍未決，不產正式RMS/%MVC；不阻擋MR支線。
沿用既有分析環境與已安裝字型，不安裝更新、不執行歷史driver、不聯絡第三方。合成圖初版兩個工程失敗與最終成功版保留；真實數值/識別/例外/圖僅存研究root。
只commit本輪bytes、不push，原staged/unstaged保留；舊科學單元/證據未改未重跑產生器，來源、新舊seal、UTF-8、資料隔離、index與commit bytes另驗。重跑要新階段，先讀本節及本輪SPEC/VERIFY/研究REPORT。
