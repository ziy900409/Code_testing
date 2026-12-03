## 原始 EMG 重算與角度探索入口（2026-12-03）

提交 `3602347` 的原始流程已執行；程式與證據清單見 [原始 HANDOFF](verification/emg_cohort/HANDOFF.md)，可重跑命令見 [README](verification/emg_cohort/README.md)。沿用 `.venv-analysis` 與鎖定依賴；C3D 採 memory map、CSV 各通道保留自身時間，未匯入歷史 driver。
順序為 `emg_cohort_run.py` → `emg_cohort_validate.py` → `emg_cohort_report.py` → `emg_cohort_publish.py`，各使用研究 root 下新的 output。一般回歸只執行 unittest；CHECKS／trace／VERIFY 產生器須在完整暫存副本或新驗證單元重建，不能原地覆寫。下列條件流程則只讀既有原始結果，不取代原始重算或角度探索。

## 條件活動執行與接續（2026-12-03）

沿用 `.venv-analysis` 與既有鎖定依賴，沒有安裝／更新。本輪工程提交 `c4a4c01`，原始 EMG 核心前置提交 `3602347`。接續先讀 [HANDOFF](verification/emg_condition_activity/HANDOFF.md) 與 [單元操作說明](verification/emg_condition_activity/README.md)，其中列明分析、圖表出版、獨立核對及不覆寫舊證據的操作。

入口依序為 `tools/emg_condition_run.py` → `emg_condition_publish.py` → `emg_condition_validate.py`；每步只寫研究root內尚不存在的新階段。分析只讀封存原始 RMS、核對來源／驗證引用與 Sensor Name 對應，沒有重新濾波、估新 MVC 或執行夾角／成績／中介分析；出版只改版面並逐檔核對數值 CSV 不變，獨立核對另存新階段。

可唯讀重跑合成回歸：

```powershell
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
& $py -B -m unittest discover -s LabProject/non2run/tests -p 'test_emg_condition*.py' -v
```

已執行七項通過；原合成 M0／四個 assertion mutation 與研究區十項獨立核對見 HANDOFF 引用的證據。`verify_synthetic.py` 會寫 CHECKS，不能對既存驗證單元直接重跑；不要重建舊 trace。分析執行先於提交，研究區 metadata 的 HEAD 可能是較早版本，應按工具快照／工具 hash 核對實際 bytes，不把較早 HEAD 視為選錯輸入的充分理由。

正式正規化主指標保持 NOT_ESTIMABLE；未決事項與原始來源 hash 查核範圍見 SPEC／HANDOFF。真實參數、輸入路徑、雜湊、狀態與重跑指令保存在研究封存，工程文件不複製受試者或科學數值。

## 封存導航入口（2026-12-02）

[archive_navigation.py](tools/archive_navigation.py) 僅用標準函式庫，沿用現有 Python，不安裝或更新。操作與 agent 啟動指示見 [ARCHIVE_NAVIGATION.md](ARCHIVE_NAVIGATION.md)。研究區 README／CURRENT／CATALOG／topics 與唯一新快照由 reviewed policy 產生；check 完全唯讀，不執行任何科學模組或歷史證據產生器。研究區寫入依權限工具申請，真實詳細例外只留研究快照。

# 階段 B：環境與入口

## 指間角度與分數的來源預檢（2026-12-02）

沿用現有環境，沒有安裝／更新。`verification/finger_angle_score` 的工具僅唯讀盤點工作簿、保留公式／cache、來源hash與候選配對；真正的角度／模型尚未實作驗收。新真實預檢只存研究根目錄，既有計算與封存不變。
首次候選比對未解析字串型試次，保留baseline／PAIRING_INCREMENT；增量只處理表示型態。一次PowerShell JSON參數傳遞失敗保留INCOMPLETE，新階段記其檔案hash；不可重用既存輸出。中文預覽字型可能缺字，中文內容以原儲存格JSON查核，不依缺字圖推定欄位或身分。

## 高面積診斷入口（2026-12-01）

沿用 `.venv-analysis` 與鎖定依賴，沒有安裝／更新。`tools/dispersion_diagnosis_run.py` 需要明示研究根目錄、既存batch封存、新目的地與研究區限定的targets參數；通用原始診斷及獨立核對入口見 `verification/dispersion_diagnosis`。所有例外內容只寫研究階段，console只回一般狀態。
新增四個純診斷函式使用獨立已知答案、M0、assertion／error／exit分欄mutation、合成trace及impact。既有科學工具與舊證據產生器未改未重跑；新回歸及來源hash見該單元REGRESSION／CHECKS。診斷不建立統計上的新納入集合。

本階段恢復的是可重建的驗證執行環境；原作者當年的套件環境無鎖定檔，未證明與歷史產出一致。
工作目錄保留原分支，科學主程式與共用函式均未覆寫。候選固定為 `2ec841e6373529f807b6a1c1b56a57ead5189eef`。

## 已執行的環境恢復

Python **3.12.10**；`requirements-analysis.in` 指定直接依賴，`requirements-analysis.lock` 固定所有間接依賴及發行檔 SHA-256。
實際安裝清單、候選來源雜湊、匯入關係及函式位置保存於 `verification/timing/ENVIRONMENT.json`。
`uv pip check` 通過；NumPy、SciPy、pandas、Matplotlib、ezc3d、openpyxl、detecta、tqdm、pingouin、xlsxwriter 均實際匯入成功。
這些匯入成功不表示統計或濾波方法已驗證；R 流程不在本階段環境範圍。

在程式庫根目錄執行：

```powershell
uv --no-cache venv --python 3.12.10 LabProject/non2run/.venv-analysis
uv --no-cache pip sync --python LabProject/non2run/.venv-analysis/Scripts/python.exe --require-hashes LabProject/non2run/requirements-analysis.lock
uv --no-cache pip check --python LabProject/non2run/.venv-analysis/Scripts/python.exe
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
& $py -B LabProject/non2run/tools/candidate.py
& $py -B -m unittest discover -s LabProject/non2run/tests -v
& $py -B LabProject/non2run/verification/timing/checks.py
& $py -B LabProject/non2run/verification/timing/impact.py
```

上列 `timing/checks.py` 會重新產生舊階段 CHECKS；本次請執行下列新證據入口，保留舊驗證檔案：

```powershell
& $py -B LabProject/non2run/verification/timing_cortex/checks.py
& $py -B LabProject/non2run/verification/timing_cortex/impact.py
```

鎖定檔已建立，正常恢復不必再次解析版本。需要更新時才執行：

```powershell
uv --no-cache pip compile LabProject/non2run/requirements-analysis.in --python-version 3.12 --generate-hashes --output-file LabProject/non2run/requirements-analysis.lock --quiet
```

## 候選程式實際關係

| 候選位置 | 靜態查核結果 | 新入口處理 |
|---|---|---|
| `non3run_LargeFlick.py` | 同時含兩套儀器、多任務；直接匯入 EMG、繪圖、kinematics、`gen_function_001`；後段另匯入 multiprocessing、tqdm | 不整份匯入或執行 |
| `Kinematic_function.py` | 匯入 `gen_function_001`；角微分鏈為 `Rot2LocalAngularEP → Rot2EulerP → EulerP2Angular` | 從固定 Git blob 只編譯三個白名單函式到記憶體；實際來源即固定 blob，無同名模組解析 |
| `plotFig_function.py` | 另匯入 `gen_function`；主程式目錄也有同名檔，追加 sys.path 無法保證舊執行時選了哪個 | 本階段不載入繪圖／峰值單元 |
| `EMG_function.py` | `EMG_processing` 函式內覆蓋傳入路徑；含 Fourier 重取樣與錯誤 linspace 時間標籤 | 新入口直接唯讀原始 C3D／CSV，先驗證時鐘，不執行舊前處理 |
| Cortex 迴圈 | 讀入選定試次後又以測試來源覆蓋；trigger 偵測結果未作為實際截取錨點 | 新入口由盤點解析來源，每筆明列事件假設 |

原始執行程序的 sys.path、sys.modules 沒有保存，因此不能聲稱已還原當年實際載入的 `gen_function`。
新入口的載入策略可確定，並以版本及 hash 記錄；歷史驅動程式沒有因匯入而讀檔或產生結果。

## 真實試次入口

`tools/timing_probe.py` 是階段 B 的可重跑入口，驗證一條 Vicon 及一條 Cortex 來源鏈。
必須明確提供診斷窗長；預設依正式盤點選來源完整且字典序最前的任務，不依訊號品質挑選。
兩套儀器的選擇保存在資料根目錄內 `selection.json`；可用 `--selection` 指定該檔重跑同一來源。
來源會再次依盤點完整配對，不信任 selection 內其他欄位，不改寫錄製／分期兩套試次標籤。
指定 selection 時，其所在舊 timing 目錄的 output_hashes 也會核對；須保留該目錄的證據檔案。
新入口排除 Excel `~$` 鎖定檔，保留真正分期工作簿的前後 hash。Vicon 在診斷窗相同時核對舊時間軸、情境與逐樣本映射位元組。

```powershell
$dataRoot = '<使用者指定的研究資料根目錄>'
$newOutput = Join-Path $dataRoot '6.Reproducibility/<新的階段目錄>'
& $py -B LabProject/non2run/tools/timing_probe.py --data-root $dataRoot --output $newOutput --window-seconds 2
# 重跑相同兩筆來源：
$selection = Join-Path $dataRoot '6.Reproducibility/<先前階段目錄>/selection.json'
& $py -B LabProject/non2run/tools/timing_probe.py --data-root $dataRoot --output $newOutput --window-seconds 2 --selection $selection
```

兩條命令需各用不同且尚未存在的 `$newOutput`。診斷 2 秒只為本次小範圍核對，不是正式研究窗。
返回 0：診斷報告完整寫出；不表示所有 QC 通過或同步已證實。返回 1：輸出內保留 INCOMPLETE／failure.txt。返回 2：未開始（路徑或參數不合法）。
報告包含原始來源 SHA-256／大小／mtime 的前後比對、候選與目前工具雜湊、環境、事件候選、逐樣本映射及未決條件。
真實例外只寫於新建的研究資料報告目錄；不在主控台或程式庫留下來源值。

## 後續完整重跑如何接續

最新 Cortex 時間定義見 [CORTEX_TIMING_DECISIONS.md](CORTEX_TIMING_DECISIONS.md)：EMG 零點對應 analog trigger onset，分期 start 是同一 C3D 錄製基準上的任務起點。probe 已依此修改；`_02` 的舊映射仍只作歷史診斷。新證據在 `verification/timing_cortex` 與資料根目錄 `_04`。

`timing.SampleAxis`、`interval`、`synchronize`、`resample_stream` 與 `candidate.angular_adapter` 是後續科學入口可重用的介面。
動作不自動重取樣；EMG 新介面的 polyphase 重取樣僅完成合成驗證，尚未用於真實科學結果。
共同事件、時間零點與 start 從 1 開始的影格編號均已由研究者確認並套入入口。Cortex 的 `cortex_timing.timestamp_window` 直接用每通道原時間欄；`timing_evidence` 獨立重讀 CSV／C3D 核對輸出，沒有內插或重取樣。
全 trigger 樣本、局部 EMG 原始字串／值、原始列號及半開窗邊界均存資料根目錄。CSV 原始字串欄沿用 Excel 公式前綴保護，可逆，獨立核對以同一轉義比對原始 token。
trigger 生產參數、完整時間欄的量化／缺失成因與處理策略仍未決；正式分析窗稍後確認。
後續須在新科學驅動程式接上已驗證的校正、濾波、MVC、峰值與彙整單元，才可提供完整 12 人重跑。
不要直接在候選主程式修幾個路徑後執行；其中仍有資料補零、雙重截取、固定倍率與尚未驗證的彙整。

## HPF／CSV 匯出證據入口

`tools/clock_export_probe.py` 唯讀核對舊 timing selection 中同一 Cortex CSV 與同檔幹 HPF，保存來源 hash、原 XML、逐通道 payload／精度／缺失診斷及 trigger 來源鏈。
這是同一試次的完整儲存資料對照，不截取新的正式任務窗；不改既有 2 秒同步診斷，也不產生修復時間欄。
reader 僅支援明列的單 group／Float 格式；不支援格式明確失敗。Index/event payload 與 ANB 語意未驗證。
真實結果現存資料根目錄 `6.Reproducibility/export_clock_20261130_01/`。重跑必須用另一新目錄；不覆寫舊報告。

```powershell
& $py -B LabProject/non2run/tools/clock_export_probe.py --data-root $dataRoot --baseline '6.Reproducibility/timing_20261130_04' --output $newOutput
& $py -B LabProject/non2run/verification/clock_export/verify_report.py --data-root $dataRoot --report $newOutput
& $py -B LabProject/non2run/verification/clock_export/checks.py
& $py -B LabProject/non2run/verification/clock_export/impact.py
& $py -B LabProject/non2run/verification/clock_export/write_verification.py --trace-tool '<sci-code-verify 技能目錄>/scripts/trace.py'
```

`verify_report.py` 只讀，使用另一個 scalar／struct／Decimal 路徑核對原始 bytes 與 CSV；不輸出受試者值或原始例外。
研究者不確定當年版本與 trigger 設定；廠商文件只支持一般能力，不能代替試次設定。詳見 `verification/clock_export/SOURCES.md`。
需要重建合成 trace 時，以 `inputs.py`、`hpf_export:compare_export`、`--path LabProject/non2run/tools` 執行技能 trace.py；不要把真實輸入傳入 repo 內的 trace。

## Native bytes／設定來源入口

`tools/native_origin_probe.py` 沿用 clock_export selection，獨立計算原 descriptor／sample byte address，與既有 reader 的完整 payload 位元核對。
輸出包含全部缺失列及支撐列的原始 bytes／token、區塊交集、設定候選與本機工具盤點；不產生修復時鐘或官方匯出。
現行資料報告在 `6.Reproducibility/native_origin_20261130_02/`；`_01` 是保留的 INCOMPLETE，不能覆寫。

```powershell
& $py -B LabProject/non2run/tools/native_origin_probe.py --data-root $dataRoot --output $newOutput
& $py -B LabProject/non2run/verification/native_origin/verify_report.py --data-root $dataRoot --report $newOutput
& $py -B LabProject/non2run/verification/native_origin/checks.py
& $py -B LabProject/non2run/verification/native_origin/impact.py
& $py -B LabProject/non2run/verification/native_origin/write_verification.py --trace-tool '<sci-code-verify 技能目錄>/scripts/trace.py'
```

真實產物驗證是唯讀；新 probe 目的地必須尚未存在且位於研究資料根目錄。CHECKS／trace 僅寫新 native_origin 單元，不重跑舊 mutation 產物。
後續文件擷取 `tools/native_origin_records.py` 使用本機已有的另一個 Python／pypdf，該環境／parser 版本保存在真實 record_review/extracted.json；未改科學環境或安裝依賴。
文件原 XML／文字是來源查找，非科學計算；未作 OCR 或從圖片推定接線。Office 文件版本不當作儀器版本。
`vendor_gui_probe.ps1` 必須經工具權限機制執行；僅啟動並唯讀檢查本機官方 GUI，不連接設備、不採集、不啟用授權。
`vendor_api_inspect.cs` 只讀 public metadata，不建立廠商物件、不轉檔；編譯暫存及命令資訊保存在本階段工具紀錄。
`finalize_report.py` 適用本次已具備文件、GUI 嘗試紀錄的新報告，追加 SUPPLEMENT／來源核對及 FINAL_HASHES，不覆寫任何先前階段產物。
重新執行需全新階段目錄並重做當次介面證據；不能將舊 GUI 狀態或已封存的補充報告重新當作新執行。

## 官方啟動診斷與採集來源鏈（2026-12-01）

新驗收單元 `verification/official_reexport`；程式與合成證據獨立於既有科學流程。未安裝或更新任何依賴。
`prepare.py` 先核對舊封存及同一 HPF 副本，拒絕既有輸出。`official_startup_probe.ps1` 必須經 GUI／研究目錄權限機制執行，僅一次無參數啟動並記錄環境、程序觀測、stdout/stderr 及精確事件時間窗。
`official_ui_step.ps1` 僅控制由該新階段自行啟動、PID／開始時間／正規化完整路徑均相符的程序，每一步另存操作與控制項。既有使用者程序不接管。
本次 main／Review 可用，歷史失敗未重現；Import File 清單沒有 legacy HPF 入口。沒有執行匯入／轉換、內部 API、採集或啟用；正常關閉自有視窗的退出碼另存，不能代替歷史自發退出碼。
`acquisition_chain_review.py` 使用現有本機 Python／pypdf／Pillow，保存 CAP 引用、backup、文件 locator 與原 hash。liteparse 未安裝，依本次約束不安裝。
`render_selected_pdf.ps1` 使用 Windows.Data.Pdf；只建立 process 內的 WinRT async 轉接，不修改系統設定。檔案原 hash 與所選實體頁、已檢視／未讀頁分列；pypdf tiles 不作整頁排版證據。

```powershell
# 以下只寫新的 official_reexport 驗證單元；不重跑舊 CHECKS 產生器。
& $py -B LabProject/non2run/verification/official_reexport/mutate.py
& $py -B LabProject/non2run/verification/official_reexport/impact.py
& $py -B '<sci-code-verify 技能目錄>/scripts/trace.py' run --target official_reexport:launch_verdict --inputs LabProject/non2run/verification/official_reexport/inputs.py --out LabProject/non2run/verification/official_reexport/trace_synthetic.json --path LabProject/non2run/tools
& $py -B LabProject/non2run/verification/official_reexport/write_verification.py --trace-tool '<sci-code-verify 技能目錄>/scripts/trace.py'
# 新研究階段完成全部當次觀測後，僅能封存一次：
& $py -B LabProject/non2run/verification/official_reexport/finalize.py --data-root $dataRoot --report $newOutput
& $py -B LabProject/non2run/verification/official_reexport/guards.py --data-root $dataRoot --report $newOutput
```

本次現存報告為研究目錄 `6.Reproducibility/official_reexport_20261201_01/`。封存後不得追加或重跑覆寫；新的嘗試另建階段。
`finalize.py` 沿用既有兩個只讀 scalar／bytes oracle，核對 source 前後、工具與所有封存；新 CHECKS／GUARDS 只記一般或合成資訊。
若外部文件與舊擷取 hash 不同，本階段保留原完整 verifier 的失敗，建立明示範圍的 native_core_view；只複製原核心 manifest 逐 bytes 證據，不含補充文件 guard。核心 pass 不等於完整舊文件來源 pass；新文件擷取的 hash 鏈分開核對。

## MVC 參考表驗收與獨立 XML 診斷

使用同一 `.venv-analysis`，沒有安裝／更新依賴；只用既有 openpyxl、pandas 與標準庫。環境實測見 `verification/mvc_reference/ENVIRONMENT.json`。
`tools/mvc_reference.py` 與 `tools/mvc_reference_probe.py` 為本單元入口；不匯入歷史驅動、不濾波、不重取樣、不產生真實 iMVC。
現行真實診斷在研究根目錄 `6.Reproducibility/mvc_reference_20261201_04/`；`_01` 原 probe、`_02` INCOMPLETE、`_03` 前版成功封存均保留，禁止追加／覆寫。
`verify_report.py` 直接讀 XLSX ZIP/XML，按 relationships 取得第一工作表，保留原 shared formula 屬性並僅展開受限同列 MAX；Decimal、cache、pandas 比較為檔案診斷，公式仍被正式模組拒絕。

```powershell
# $py 沿用本文件的專案 Python；$dataRoot 為指定研究根目錄。
$baseline = Join-Path $dataRoot '6.Reproducibility/mvc_reference_20261201_01'
$report = Join-Path $dataRoot '6.Reproducibility/mvc_reference_20261201_04'
& $py -B LabProject/non2run/verification/mvc_reference/inspect_baseline.py --data-root $dataRoot --baseline $baseline
# 新計算只能指定不存在的新階段；以下不可填既有 $report。
& $py -B LabProject/non2run/verification/mvc_reference/verify_report.py --data-root $dataRoot --baseline $baseline --output $newOutput
& $py -B LabProject/non2run/verification/mvc_reference/regression.py
& $py -B LabProject/non2run/verification/mvc_reference/mutate.py
& $py -B LabProject/non2run/verification/mvc_reference/impact.py
& $py -B '<sci-code-verify 技能目錄>/scripts/trace.py' run --target mvc_reference:audit_reference --target mvc_reference:align_reference --inputs LabProject/non2run/verification/mvc_reference/inputs.py --out LabProject/non2run/verification/mvc_reference/trace_synthetic.json --path LabProject/non2run/tools
& $py -B LabProject/non2run/verification/mvc_reference/write_verification.py --trace-tool '<sci-code-verify 技能目錄>/scripts/trace.py'
& $py -B LabProject/non2run/verification/mvc_reference/guards.py --data-root $dataRoot --baseline $baseline --report $report
```

`guards.py` 為此次基線提交前的驗收，固定起始 HEAD；不是後續任意提交的通用 guard。只產生本單元新 GUARDS／EVIDENCE_HASHES，不重跑舊證據產生器。
新舊 artifact seal 通過不撤銷前階段外部補充文件來源 hash 失敗；兩者範圍分列。
本單元合成產物以產生時的 bytes（含 CRLF）封存；提交前以 `git -c core.autocrlf=false add --renormalize LabProject/non2run/verification/mvc_reference` 避免換行轉換，並核對 index bytes 與 EVIDENCE_HASHES／CHECKS source hashes。這是單次選項，未改全域設定。
含 CRLF 產物的 whitespace 驗收使用 `git -c core.whitespace=cr-at-eol diff --cached --check`；其他行尾空白仍照常拒絕。
本輪已 fetch 並讀 KB `origin/main a5cb69a`；MVC 概念未取得 judge。既有 KB 佇列限定另一專案，需求只留本專案 `verification/kb-drafts/KB-WRITES.md`。
實作、檔案、因果與方法分開；官方轉換來源已接受，版本／選項、缺失成因、硬體完整性及 MVC 方法仍未決。五項重新匯出比較維持 NOT_RUN。

## MVC 歷史讀取與通道來源鏈驗收

沿用 `.venv-analysis`，沒有安裝／更新工具。`tools/mvc_reference_loading.py` 提供 strict loader／resolver，舊模組與 XML／cache reader 不修改。
指定檔案 bytes SHA-256 與精確 sheet，使用 data_only=False；只有檔案候選資格，沒有方法核可或 cache 接受入口。
`verification/mvc_reference_loading/history.py` 僅以 git show／AST 讀固定候選；原 bytes／locators 只輸出研究目錄，沒有 import 或執行歷史程式。
`probe.py --data-root <研究根目錄> --output <不存在的新研究階段>` 以同一 selection 保存來源鏈；外部寫入必須經權限工具。`independent.py <研究根目錄> <新階段>` 可唯讀重驗。
合成重驗：依序執行新單元 `regression.py`、`mutate.py`、`impact.py`；CHECKS 保留兩欄 assertion／errors／exit 與 M0，沒有重寫舊六類 mutation。
trace 使用 sci-code-verify 的 trace.py，target 為 mvc_reference_loading:load_reference 與 resolve_chain，inputs 為新單元 inputs.py，path 指向 tools。
`write_verification.py --trace-tool <技能 trace.py>` 由執行結果生成 VERIFY；`guards.py --data-root <研究根目錄> --report <新階段>` 只生成新 GUARDS／EVIDENCE_HASHES。
新 guard 固定本輪基線，舊 guards 不重跑／不改寫；`--index-only`／`--commit-only` 唯讀核對 index／HEAD bytes 與記錄雜湊。
現行研究封存為 `mvc_reference_loading_20261201_03`；本輪 `_01` 的 verifier assertion／INCOMPLETE、`_02` 前版成功封存保留。trace 以 resolve_chain 為第一 target，因 args 案例送到第一 target；最初呼叫錯誤與 verifier 修正記在 PRECHECK。
既有程式依原 Git filter 核對 baseline object；保留工作樹 CRLF／blob LF 的原狀，不為新 guard 重寫舊檔。舊 MVC 證據與新增證據仍逐 bytes 核對；該 guard 初始失敗另留 PRECHECK。
本輪以單次 `git -c core.autocrlf=false add` 保存證據 bytes，未改全域設定；提交後仍核對 HEAD bytes，禁止 push。
當前安裝版 pandas／openpyxl 來源與歷史未明的依賴環境分列；讀取端沒指定 engine 不足以證明當年使用 cache。
正式 reference 尚缺實際產出版本、同試次來源／貼點、MVC 計算及公式更新／接受依據；方法保持暫定。
GUI 控制項／設定／版本／操作紀錄／圖片／差異與真實報告只在研究目錄；沒有研究數值輸出到 repo，也沒有新科學分析結果。

## 獨立科學計算單元（2026-12-01）

沿用已鎖定 `.venv-analysis`；PREFLIGHT 核對環境與 timing/ENVIRONMENT 完全一致，沒有安裝／更新依賴。
來源與依賴清單見 [COMPUTATION_INVENTORY.md](COMPUTATION_INVENTORY.md)；tools 下新增的十二個純計算模組不讀檔、不選正式研究參數、不執行歷史 driver。
時間、角微分、MVC reference／loading 的原實作與 trace 保留。新 API 需明示 fs／窗／邊界／方向／序列；不提供新 EMG 重取樣或正式預設。
一般重驗可在根目錄執行（不覆寫已封存產物）：

```powershell
& $py -B -m unittest discover -s LabProject/non2run/tests -v
& $py -B LabProject/non2run/verification/filtering/checks.py
# 其餘十一個單元同樣執行 verification/<unit>/checks.py；此入口只輸出合成判準。
& $py -B LabProject/non2run/verification/computation_inventory/guards.py --verify
```

`computation_inventory/validate.py` 是本輪未封存期間的產生器：暫存完整副本先 M0，再逐 mutation；兩欄 assertion/errors/exit 分開。
`SPEC_CHECKS` 只涵蓋暫存參考的數值判準，正式 `CHECKS` 涵蓋輸入契約及完整 repo；不能互代。SPEC 先固定，executable checks／參考鑑別在寫入實作後、首次正式執行前完成；同一 agent，不宣稱獨立 agent 盲實作。
合成 line trace 使用 sci-code-verify 的固定 hash trace.py，明確 target 名稱與 vars 記在各 TRACE_META；TRACE.md 原文納入 VERIFY。參考實作只在暫存目錄，沒有保存進 repo。
封存後不得直接重跑 specifications/scaffold/validate 或覆寫 CHECKS/trace/IMPACT；修改時用新單元／新證據目錄與 incremental trace diff。舊 guards 不重跑、不改寫。
本輪研究封存只有唯讀 aggregate hash 與既有 FINAL_HASHES 核對，沒有新真實輸出或真實 iMVC。細節／方法限制與具體缺件見新 VERIFY 及 PROGRESS 最新交接。

## 可追溯整合入口（2026-12-01）

沿用既有 .venv-analysis，PREFLIGHT 核對已鎖定環境／候選／舊證據；沒有安裝或更新依賴、啟用授權、接硬體或執行歷史 driver。
新工具 reproduction_io／driver／synthetic／records 只新增工程與合成介面；所有真實來源、個別狀態及報告寫研究根目錄的新階段。外部寫入必須經權限工具。
CLI action：preflight、trial（必須 --job）、cohort、summarize、statistics、compare、verify、synthetic；無 --overwrite。preflight／--dry-run 不呼叫科學計算。

```powershell
# manifest 與 newOutput 必須是研究根目錄內的明示路徑；newOutput 必須尚未存在。
& $py -B LabProject/non2run/tools/reproduction_driver.py preflight --data-root $dataRoot --manifest $manifest --output $newOutput
& $py -B LabProject/non2run/tools/reproduction_driver.py trial --data-root $dataRoot --manifest $manifest --job '<manifest 中明示 job_id>' --output $anotherNewOutput
& $py -B LabProject/non2run/tools/reproduction_driver.py verify --data-root $dataRoot --output $archivedOutput --seal-sha256 $recordedSeal
```

返回 0 為所要求範圍完成（合成成功或 verify）；3 為已封存門檻阻擋，沒有研究結果；1 為 INCOMPLETE；2 為啟動前拒絕。PREFLIGHT_ONLY 不代表研究 readiness 通過。
正式 task adapter 尚未實作／驗收；summarize／statistics／compare 只有封存輸入檢查與未決介面，不能宣稱完整研究流程已可正式執行。
實際輸入方法仍 null；沒有修改同步定義、正式窗、EMG 重取樣與目標頻率。不同 fs 不壓成同一長度，未接受的 MVC reference 不透過 manifest 自動提升。
驗收封存為 verification/integration、aggregation、comparison；重跑 tests/test_reproduction 或 integration/checks.py 為唯讀合成驗證。不要重跑 evidence／trace_evidence／synthetic_retry／prepare_study 到既存目的地。
synthetic_01 保留初次成功；synthetic_02 明示引用 _01 seal，保存新增的合成彙整／比對與空間圖，兩者均無研究資料。合成 recipe 不代表原始 C3D／CSV task adapter 或正式圖表已驗。
新 guards 分別檢查 UTF-8、資料隔離、舊封存、來源／SPEC／新 evidence、index／commit bytes；原科學單元與舊產生器不變。
研究 _01 為來源／門檻診斷，_02 為引用 _01 seal 的逐來源狀態視圖；兩者都不是正式單試次或批次數值輸出。獨立核對沒有產生新的來源方法判定。

## 整段任務分散支線的規格更新

2026-12-01 的 task_dispersion/SPEC 只記錄整段任務與 I／B／HS／DA 的研究範圍選擇；環境、計算工具與依賴不變，沒有執行真實計算或新增預設參數。
舊 evidence seals 保留；此次文件更新由 task_dispersion/DOCUMENT_CHECKS.json 記錄相對 6388cef 的文件 hash 及舊科學證據未變，不重跑舊產生器。正式動作支線需自己的驗收，不要求不相關的 EMG／MVC 輸入。

研究者其後確認 LargeFlick／SmallFlick 都採任務起點後 20 秒；WINDOW_DECISION.md 記錄適用範圍，DOCUMENT_CHECKS_WINDOW.json 記錄本次文件差異。環境與計算工具未改，不重跑舊證據產生器，也沒有執行真實分析。

## task_dispersion 歷史定義實作

沿用鎖定 .venv-analysis；Pingouin 0.5.5、ezc3d 1.7.0 的實際 signature 與環境保存於各研究階段 software.json；沒有安裝／更新依賴。
原資源 detector 缺 psutil，依禁止安裝規則改用 Windows GlobalMemoryStatusEx／stdlib 記 RESOURCES；採逐試次 C3D 讀取，只保留小型 geometry 作overview，不需GPU。
入口 tools/task_dispersion_run.py preflight|run 需要 --data-root、--manifest、--output；重試可 --prior-stage 與固定 --prior-seal-sha256。新目錄必須不存在；真實參數、操作、來源與結果只在研究目錄。
verification/task_dispersion/execute_study.py 只在新增 M0／mutation 通過後，先做兩任務×兩系統完整代表試次，獨立核對通過才全批；來源改動／方法不一致／缺件不靜默忽略。
舊科學單元不變；新 unit CHECKS／trace／impact 及 label_mapping_01 增量證據分開，初版runner／tests bytes 留baseline。不要重跑已封存產生器。
新增科學 trace／資料型態驗證只用虛構資料。真實圖片、NPZ、指標、每人條件表與統計報告均留研究根目錄，repo只記一般交接與非識別驗收狀態。

實際交付入口為 task_dispersion/partial_results.py：在原execution父階段因必要試次失敗而保留INCOMPLETE後，只讀其已封存batch子輸出，獨立核對成功試次，保留失敗集合並另封存results報告。它不重新選樣／補值或追加舊檔；LargeFlick完整統計與SmallFlick阻擋狀態分開。新implementation_guards驗證原CHECKS對baseline副本、增量sources與新舊封存，再驗index／commit bytes。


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
