# LargeFlick 20 秒 EMG × 表現 × 運動學生物力學深度分析 · 交接（HANDOFF）

2026-12-11 建立，2026-12-12 更新（Claude Code 接手後 Phase 2 達 `PASS_SYNTHETIC`）；本文件供 AI agent 與研究者接續使用，嚴格區分「Phase 0 唯讀預檢／Phase 1 事前規格」、「Phase 2 純合成工程驗收（`PASS_SYNTHETIC`）」與「Phase 3 十二人實測封存與封存後獨立驗證」。
所有真實受試者身分、來源檔名、缺口清冊、施測順序對照、科學數值與實際 seal 一律只存研究資料根目錄 `6.Reproducibility/`，嚴禁寫入本程式庫。

## 目前狀態

1. **Phase 0（唯讀 Preflight 稽核）：已完成並封存於研究資料區**
   - 上游封存鏈（`emg_source_completeness`、`emg_raw_cohort`、`emg_condition_activity`、`accuracy_hittcount`、`performance_four_tasks` 等 13 個階段）之 `FINAL_HASHES.json` seal 已核驗通過；`All_Score.xlsx` 與 Cortex 分期表通過 `exact-cell-equivalence` 核驗。
   - 確認 LargeFlick 具備完整平衡的 `12 人（Vicon 8 + Cortex 4）× 4 條件（B, I, DA, HS）× 3 重複試次 = 144` 筆配對試次，三項端點（`Score`、`accuracy`、`hittcount`）與滑鼠 `M1–M3`（`MOS1–3`）運動學軌跡均無缺漏。
   - 確認 Cortex `.hpf` `RecordingDate` 實測格式含斜線日期與 7 位小數秒（`YYYY/MM/DD HH:MM:SS.fffffff`），並完成 `LOW_SNR_FLAG` 分布檢核（支撐遠端 6 主力肌 vs 近端 2 附錄肌之事後盲性分層）與 `0.Document` 施測順序工作簿鑑識（全程未計算條件效果差或表現關聯）。
2. **Phase 1（事前分析規格鎖定）：已完成**
   - 事前分析規格已定案於 [SPEC.md](SPEC.md)，鎖定精簡主檢定家族 `F1 (18)`、`F2 (18)`、`F3 (6)`、`K1 (9)`、`F4a (6)`、`F4b (6)`、動態速度協變量三層排查、Vicon 同源 C3D 相位附錄、7 項固定敏感度與純合成驗收契約。
3. **Phase 2（模組實作與純合成驗收）：`PASS_SYNTHETIC` 已達成（2026-12-12），待隔離 Git commit**
   - 39/39 合成測試（`-W error::UserWarning`）、獨立 Oracle 5/5（`rtol = atol = 1e-9`）、暫存副本 M0 通過且 8/8 突變以斷言擊殺；詳見 [VERIFY.md](VERIFY.md)、[CHECKS.json](CHECKS.json)、[MUTATION.json](MUTATION.json)。
   - 2026-12-12 原執行代理（Antigravity／Gemini）因配額中斷，由 Claude Code 接手（D002）。接手後修正：pipeline 合成 fixture（D004）、**50 ms 短窗不足誤將整條通道判為不可估之 SPEC 偏離（D005）**、突變副本環境（D006）、S6 速度校正截距統一為共同有效試次（D007）、FE 未校正速度敏感度同樣本（D008）；Oracle O5 比對範圍縮小（D003）與其餘解讀（D009）經使用者同意。全部決策見 [DECISIONS.md](DECISIONS.md)。
   - **尚待**：只納入 largeflick 檔案之隔離 Git commit（需使用者授權；見下方「工作樹隔離」）。`VERIFY.md` §6 列有驗收時之程式 SHA-256，commit 前若再修改任何列出檔案須重跑驗收。
4. **Phase 3（十二人實測封存與封存後獨立驗證）：尚未執行，需研究者另行授權**
   - 執行後首要檢核：真實通道表中 `envelope_status = INSUFFICIENT_CLEAN_BURST_WINDOWS` 筆數（D005）與 HPF↔CSV 不相容被拒通道數（VERIFY §5 第 2 點）。
   - 真實輸出只寫入 `6.Reproducibility/` 新唯一目錄，封存後以 `tools/largeflick_validate.py` 獨立驗證並二次封存。

## 治理與工作樹隔離紅線

- **執行環境**：固定使用 `LabProject/non2run/.venv-analysis/Scripts/python.exe -B`，不安裝或升級套件，不執行歷史舊版 driver。
- **工作樹隔離**：本程式庫工作樹中既有未提交或未追蹤之他支線檔案（如 `motion_time_association`、`docs/`、`tools/gridshot_jasa_exec_figure.py` 等）不屬本支線範圍，開發、測試與 Git staging 必須完全隔離，嚴禁回滾、修改或混入提交。
- **零實測入庫與 `PROVISIONAL` 紅線**：Git 與終端機 stdout 禁止出現任何真實受試者代號、原始檔名、實測數值或真實例外訊息；方法狀態維持 `PROVISIONAL`，不得逕行宣稱為對外確認性行銷實證。
