# Asymmetry 分析重現

最新探索支線（2026-12-11，**工程實作與純合成驗收 `PASS_SYNTHETIC` 完成，尚未執行真實十二人分析**）：GridShot 150 秒 EMG 疲勞斜率（JASA，納入 Vicon 與 Cortex 十二人一致規格）。入口：[疲勞支線 HANDOFF](verification/gridshot_jasa_fatigue/HANDOFF.md)、[事前規格](verification/gridshot_jasa_fatigue/SPEC.md)、[工程驗收 VERIFY](verification/gridshot_jasa_fatigue/VERIFY.md)、[單元說明](verification/gridshot_jasa_fatigue/README.md)。詳細唯讀預檢與後續真實分析輸出只存研究資料根目錄 `6.Reproducibility/`。

最新四任務增量已完成來源預檢、實作驗收、真實分析、繁中報告、封存後獨立驗證與最終交付稽核。入口：[SmallFlick納入規格](verification/performance_four_tasks/SPEC.md)、[固定設定](verification/performance_four_tasks/analysis_config.json)、[執行與交付狀態／交接](verification/performance_four_tasks/HANDOFF.md)。此增量加入SmallFlick、擴大家族，主分析不補值，M2重建只作敏感度；原三任務計畫與封存保留。請以各階段PASS及固定seal判定交付，不能把計畫、工程驗收或INCOMPLETE當真實分析完成。

先前三任務成績與動作特徵已完成來源預檢、實作驗收、分析、繁中報告及封存後獨立驗證（2026-12-07）。入口見 [續作交接](verification/performance_motion/HANDOFF.md)、[操作說明](verification/performance_motion/README.md) 與 [原執行計畫](PERFORMANCE_MOTION_EXECUTION_PLAN.md)：LargeFlick、SmallTrack、GridShot；Vicon／Cortex；成績—動作關聯、B 對照與重複試次一致性。不劣性門檻未定，GridShot 無跨試次重複資料；方法層維持暫定。

這裡保存重現工具、操作說明與不含受試者資料的進度。十二人已完成同規格原始 EMG 探索性重算、四任務 B 對照條件活動，以及 M–R 夾角—EMG—Score 的來源整合、探索模型、圖表、繁中報告與獨立核對。正式 MVC 正規化仍未建立；工程驗收不代表方法核可。

## 目前接續入口（2026-12-03）

目前整合入口為 [角度—EMG—成績 HANDOFF](verification/angle_emg_score/HANDOFF.md)，再讀該單元 [操作說明](verification/angle_emg_score/README.md) 與 [規格](verification/angle_emg_score/SPEC.md)。三組關聯依各自有效資料建模；四任務分開、條件 B 為參考、人內與人間分開，沒有因果中介結論。

accuracy／原欄名 hittcount 的次要探索分析現已實作、執行、封存並通過獨立驗證；最新接續讀 [次要端點 HANDOFF](verification/accuracy_hittcount/HANDOFF.md)、[操作說明](verification/accuracy_hittcount/README.md) 與 [規格](verification/accuracy_hittcount/SPEC.md)。研究者確認 accuracy＝100×擊殺數／開槍數、hittcount＝擊殺數；原始逐筆開槍數及實際計分時長未取得，不反推分母或以分析窗作 exposure。Score 保留主要結果，本輪明列看過 Score 後的次要探索，不當成獨立佐證。

需要追溯原始訊號重算、MVC 候選、B 對照與先前 M–R 角度探索時，讀 [原始 EMG 操作說明](verification/emg_cohort/README.md)。以下條件活動是其後獨立支線；各支線的估計對象、驗收與方法限制分別保留。

先讀 [條件活動續作交接](verification/emg_condition_activity/HANDOFF.md)，再讀該單元 [操作說明](verification/emg_condition_activity/README.md)、[規格](verification/emg_condition_activity/SPEC.md) 與 [實作檢核](verification/emg_condition_activity/VERIFY.md)。專案狀態分見 [PROGRESS.md](PROGRESS.md) 與 [READINESS.md](READINESS.md)。

條件活動實作提交為 `c4a4c01`，必要的原始 EMG 核心已在 `3602347`。該支線只分析條件與活動量；後續三方關聯整合見上方新單元。研究者已提供 Sensor Name 對應文件並確認部分 Vicon 僅編號不同、肌群名稱正確；Cortex 延遲／漂移確認無紀錄，MVC 有效分母仍未補齊。

研究區舊導航快照不保證已收錄本輪階段。依交接內的 run 狀態、上下游引用及固定 seal 找到已交付報告，不依日期選最新版；真實階段路徑、來源、科學數值與判讀維持只在研究區。下方早期盤點內容保留其歷史範圍。

## 資料存放規則

- 本目錄：程式、合成測試、規格、進度、程式版本資訊。
- 指定的 `2025_02 Asymmetry` 資料根目錄：真實身分／代號對照、來源檔名、試次、數值、報告、執行紀錄與衍生結果。
- 不將真實資料報告、資料片段、對照表或執行例外訊息複製到 Git。即使只有代號，也按照受試者資料處理。
- 盤點工具拒絕將資料根目錄設為程式庫內部，也拒絕將報告輸出至資料根目錄之外。不覆寫既有報告目錄。

## 目前入口

階段 B 已建立獨立環境、時間／同步規格及參數化 `tools/timing_probe.py`。完整操作見 [ANALYSIS_ENVIRONMENT.md](ANALYSIS_ENVIRONMENT.md)，實作證據見 [verification/timing/VERIFY.md](verification/timing/VERIFY.md)。它只讀取每套儀器一條來源鏈並輸出時間診斷；返回成功不代表物理同步或整套科學分析已驗證。正式真實診斷在資料根目錄內 `6.Reproducibility/timing_20261130_02/`。

`tools/repro_audit.py` 是獨立盤點工具。它不匯入或執行歷史主程式，也不修改原始檔或既有 Excel。

| 工具產物 | 內容；全部寫在資料根目錄下 |
|---|---|
| `identity_map.csv` | 依「儀器系統＋原始資料夾」建立來源識別；別名只取任務檔，不使用一般校正檔前綴 |
| `raw_inventory.csv` | C3D 路徑、大小、修改時間、主輸出／其他匯出版本 |
| `emg_inventory.csv` | EMG CSV 與 MVC 原始檔清單；補充資料夾若無明確對照，保留為未指派來源 |
| `staging_links.csv` | 分期表的動作—EMG 配對、起始影格與檔案存在性 |
| `mvc_summary.csv` | MVC 表結構、最後一列標籤、正規化分母是否為有限正值 |
| `condition_completeness.csv` | 每個來源身分、任務、條件的獨立檔案數量；與試次標籤問題分開判定 |
| `trial_completeness.csv` | 預期錄製編號是否出現或重複；編號未出現不等於錄製檔缺失 |
| `workbook_coverage.csv` | 各結果表可追溯的來源身分、未涵蓋來源、解析失敗與異常列計數 |
| `row_fingerprints.csv`、`merge_candidates.csv` | 摘要表數值指紋與可能的合併來源；相同數值不等於證明曾手動合併 |
| `issues.csv`、`REPORT.md` | 問題範例及覆蓋範圍；完整異常計數以 coverage 表為準 |
| `code_provenance.json` | 候選 Git 提交、來源程式雜湊、目前 Python 與套件版本 |
| `input_hashes.json`、`output_hashes.json` | 分期／MVC／統計表及本次報告的 SHA-256 |
| `sample_headers.json` | 選用：每個來源資料夾抽一筆任務的 C3D header |

## 執行

從程式庫根目錄執行。將 `$dataRoot` 設為使用者指定的 Asymmetry 資料根目錄；不要設為程式庫路徑。需要 Python 3.10 以上及 `openpyxl`；`requirements-audit.txt` 提供盤點環境的固定版本。使用 `--sample-headers` 時，改用 `requirements-audit-headers.txt` 安裝包含 `ezc3d` 的固定版本。盤點環境不代表已恢復歷史科學分析環境。

```powershell
$dataRoot = '<指定的 Asymmetry 資料根目錄>'
$candidate = '2ec841e6373529f807b6a1c1b56a57ead5189eef'
python -B LabProject/non2run/tools/repro_audit.py --data-root $dataRoot --candidate-ref $candidate --expected-participants 12 --sample-headers --dry-run
python -B LabProject/non2run/tools/repro_audit.py --data-root $dataRoot --candidate-ref $candidate --expected-participants 12 --sample-headers
```

預設產生 `6.Reproducibility/audit_<UTC時間>/`。可以用 `--output` 指定另一個尚未存在且位於資料根目錄下的目錄。先在記憶體完成檢查，再匯出；匯出中斷時保留 `INCOMPLETE`，該次輸出不可作為完整報告。

主控台僅輸出總體進度與計數，不印受試者識別或衍生數值。`--dry-run` 執行同樣的讀取檢查但不寫報告。返回碼 0 表示盤點完成，不代表歷史分析結果合格。

```powershell
python -B -m unittest discover -s LabProject/non2run/tests -v
```

測試只建立合成檔案，涵蓋輸出隔離、跨儀器同名歧義、重複試次、CSV 公式文字處理、異常偵測及來源檔未被修改。符號連結檢查在無建立權限的 Windows 帳號上會明確跳過。

## 判讀限制

1. 來源資料夾的唯一識別不等於已由研究者確認的真實個人身分。不能只按輸出的代號合併人員。
2. 四種滑鼠條件及一般任務三次、GridShot 一次，是待核對的結構假設。工具不補值、不刪除重複、不決定排除規則。
3. Cortex 試次以指定分期表選取。同時保留分期表 `staging_trial` 及檔名 `capture_trial`，不擅自把任一方認定為正確編號。以獨立檔案數檢查數量，另列編號不一致；補錄編號不直接等於缺檔。`VCFiles` 等其他匯出檔保留盤點但不重複計入主試次。
4. 工作簿來源解析優先使用完整路徑，再使用唯一檔名；同名跨來源時保留歧義。平均表只有代表檔名，不能據此證明所有試次都有參與平均。
5. 數值絕對值大於 `1e12` 是毀損篩查線索，並非生理合理範圍或科學驗收標準。異常不得靜默改為零。
6. 原始錄製檔只記大小與修改時間；沒有完整內容雜湊。C3D header 為抽查，不代表逐檔品質或同步驗證。
7. 候選分支是本機現有參照，未執行網路更新。未證明該提交與當年每一份輸出完全對應。

後續步驟見 [REPRODUCTION_PLAN.md](REPRODUCTION_PLAN.md)；候選程式的靜態查核見 [HISTORICAL_CODE_REVIEW.md](HISTORICAL_CODE_REVIEW.md)；進度見 [PROGRESS.md](PROGRESS.md)。
