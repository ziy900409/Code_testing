# LargeFlick 20 秒 EMG × 表現 × 運動學生物力學深度分析 · 交接（HANDOFF）

2026-12-11 建立，2026-12-12 更新（Claude Code 接手後 Phase 2 達 `PASS_SYNTHETIC`，Phase 3 完成兩次實測與封存補充文件）；本文件供 AI agent 與研究者接續使用，嚴格區分「Phase 0 唯讀預檢／Phase 1 事前規格」、「Phase 2 純合成工程驗收（`PASS_SYNTHETIC`）」與「Phase 3 十二人實測封存與封存後獨立驗證」。
所有真實受試者身分、來源檔名、缺口清冊、施測順序對照、科學數值與實際 seal 一律只存研究資料根目錄 `6.Reproducibility/`，嚴禁寫入本程式庫。

## 目前狀態

1. **Phase 0（唯讀 Preflight 稽核）：已完成並封存於研究資料區**
   - 上游封存鏈（`emg_source_completeness`、`emg_raw_cohort`、`emg_condition_activity`、`accuracy_hittcount`、`performance_four_tasks` 等 13 個階段）之 `FINAL_HASHES.json` seal 已核驗通過；`All_Score.xlsx` 與 Cortex 分期表通過 `exact-cell-equivalence` 核驗。
   - 確認 LargeFlick 具備完整平衡的 `12 人（Vicon 8 + Cortex 4）× 4 條件（B, I, DA, HS）× 3 重複試次 = 144` 筆配對試次，三項端點（`Score`、`accuracy`、`hittcount`）與滑鼠 `M1–M3`（`MOS1–3`）運動學軌跡均無缺漏。
   - 確認 Cortex `.hpf` `RecordingDate` 實測格式含斜線日期與 7 位小數秒（`YYYY/MM/DD HH:MM:SS.fffffff`），並完成 `LOW_SNR_FLAG` 分布檢核（支撐遠端 6 主力肌 vs 近端 2 附錄肌之事後盲性分層）與 `0.Document` 施測順序工作簿鑑識（全程未計算條件效果差或表現關聯）。
2. **Phase 1（事前分析規格鎖定）：已完成**
   - 事前分析規格已定案於 [SPEC.md](SPEC.md)，鎖定精簡主檢定家族 `F1 (18)`、`F2 (18)`、`F3 (6)`、`K1 (9)`、`F4a (6)`、`F4b (6)`、動態速度協變量三層排查、Vicon 同源 C3D 相位附錄、7 項固定敏感度與純合成驗收契約。
3. **Phase 2（模組實作與純合成驗收）：`PASS_SYNTHETIC`（2026-12-12，D012／D013 修改後重跑）**
   - 69/69 合成測試（`-W error::UserWarning`），獨立 Oracle 5/5（`rtol = atol = 1e-9`），暫存副本 M0 通過且 8/8 突變以斷言擊殺；詳見 [VERIFY.md](VERIFY.md)、[CHECKS.json](CHECKS.json)、[MUTATION.json](MUTATION.json)。`VERIFY.md` §6 列有驗收時之程式 SHA-256，修改任何列出檔案後須重跑驗收。
   - 2026-12-12 原執行代理（Antigravity／Gemini）因配額中斷，由 Claude Code 接手（D002）。接手後修正：pipeline 合成 fixture（D004）、**50 ms 短窗不足誤將整條通道判為不可估之 SPEC 偏離（D005）**、突變副本環境（D006）、S6 速度校正截距統一為共同有效試次（D007）、FE 未校正速度敏感度同樣本（D008）。Oracle O5 比對範圍縮小（D003）與其餘解讀（D009）經使用者同意。全部決策見 [DECISIONS.md](DECISIONS.md)。
   - 第一版已以隔離 commit 提交於 `feat/largeflick-biomechanics`；D012／D013 之修改另以新 commit 提交。
4. **Phase 3（十二人實測封存與封存後獨立驗證）：已完成，現行版本＝第二次實測報告＋封存補充文件（D015）**
   - **第一次實測（D011）**：獨立驗證 `PASS`；因報告呈現缺漏（D013）與順序對應問題（D012），保留為「已被取代」紀錄。
   - **第二次實測（D014／D015）**：自 commit `6045c15` 之乾淨 worktree 執行，`--order-mapping` 為研究區封存之同編號對應；獨立驗證 `PASS` 14/14。首要檢核為 0／0；統計與資料 CSV 與第一次逐 byte 相同。
   - **報告治理審查**：前次缺漏大致已解決。剩餘缺漏（判定不一致之敏感度未以文字指出等）依使用者決定，不重跑報告，而以研究區另立之封存補充文件（`largeflick_report_addendum_*`）補足；**閱讀第二次實測報告時必須同時閱讀該補充文件**，其第 2 節取代原報告第 9 節之順序稽核結論。
   - **規劃列對應已更正（D015）**：依施測紀錄，Vicon S01–S08 依規劃列 S01–S08，Cortex S09–S12 依規劃列 S01–S04。更正後對應另封存於研究區（`largeflick_order_mapping_*` 之最新階段）。
   - **尚待（僅在需要再次實測時）**：
     (1) 把 `validate_order_mapping` 之規劃列唯一性改為「同系統內唯一」（現行程式會以 `ORDER_MAPPING_SLOT_NOT_UNIQUE` 拒絕更正後對應），補測試並重跑 VERIFY §2–§3 驗收；
     (2) 視需要把補充文件第 1、3 節之內容（判定不一致敏感度之文字摘要、VERIFY §5 第 15 項、SPEC §5.1 四分位與極值欄、F4 用語）納入報告產生器；
     (3) 自新 commit 之乾淨 worktree 重跑、另立驗證階段，並由未接觸實作之 sub-agent 重做報告治理審查。
   - 真實輸出只寫入 `6.Reproducibility/` 新唯一目錄；任何失敗階段保留 `INCOMPLETE`，不刪除、不覆寫、不續寫。

## 治理與工作樹隔離紅線

- **執行環境**：固定使用 `LabProject/non2run/.venv-analysis/Scripts/python.exe -B`，不安裝或升級套件，不執行歷史舊版 driver。
- **工作樹隔離**：本程式庫工作樹中既有未提交或未追蹤之他支線檔案（如 `motion_time_association`、`docs/`、`tools/gridshot_jasa_exec_figure.py` 等）不屬本支線範圍，開發、測試與 Git staging 必須完全隔離，嚴禁回滾、修改或混入提交。
- **零實測入庫與 `PROVISIONAL` 紅線**：Git 與終端機 stdout 禁止出現任何真實受試者代號、原始檔名、實測數值或真實例外訊息；方法狀態維持 `PROVISIONAL`，不得逕行宣稱為對外確認性行銷實證。
