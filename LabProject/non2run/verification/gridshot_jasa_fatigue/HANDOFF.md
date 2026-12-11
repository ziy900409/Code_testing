# GridShot 150 秒 EMG 疲勞斜率（JASA）· 交接

2026-12-10；本文件供後續 AI agent 與研究者接續使用，明確區分「事前規格／唯讀預檢」與「工程實作／真實交付」。
所有真實受試者身分、來源檔名、缺口清單、休息時間紀錄、數值與 seal 一律只存研究資料根目錄 `6.Reproducibility/`，不寫入本程式庫。

## 目前狀態

- **已完成（工程實作與純合成驗收 `PASS_SYNTHETIC`）**：
  1. 事前分析規格 [SPEC.md](SPEC.md) 已定案並保留於本目錄。
  2. 研究資料根目錄 Cortex GridShot 原始 EMG／HPF 唯讀預檢已封存（詳細逐試次／通道稽核與 seal 只存研究區 `6.Reproducibility/`）。
  3. 通用實作與純合成驗收已全部完成並通過（詳見 [VERIFY.md](VERIFY.md)、[CHECKS.json](CHECKS.json)、[MUTATION.json](MUTATION.json)）：
     - `tools/gridshot_jasa_signal.py`、`tools/gridshot_jasa_kinematics.py`、`tools/gridshot_jasa_stats.py`、`tools/gridshot_jasa_report.py`、`tools/gridshot_jasa_run.py`、`tools/gridshot_jasa_validate.py`；
     - 純合成單元測試 **26/26 通過**（`test_gridshot_jasa_signal.py` 11、`test_gridshot_jasa_kinematics_stats.py` 11、`test_gridshot_jasa_pipeline.py` 4；`-W error::UserWarning` 零警告）；
     - 獨立 Oracle 交叉比對 **5/5 通過**（`rtol=1e-9, atol=1e-9`，涵蓋手動週期圖 Welch MDF/MNF、手算 OLS/Theil–Sen、窮舉 `2^n` sign-flip、BA 濾波滑鼠速度與合成封存後驗證 E2E）；
     - M0 基線通過（26 測試、0 failures、0 errors），且 SPEC §7 全部 **6/6 暫存副本突變皆由 assertion 攔截（errors=0）**。
- **尚未執行（不可誤認為已完成真實交付）**：
  1. 尚未執行全十二人真實資料分析（`tools/gridshot_jasa_run.py`）與研究區封存。
  2. 尚未執行封存後真實資料獨立驗證（`tools/gridshot_jasa_validate.py`）。

## 後續 AI Agent 接續步驟

1. **執行真實十二人分析（待研究者指示後執行）**：
   - 僅使用既有 `LabProject/non2run/.venv-analysis`，不額外安裝依賴、不執行歷史 driver。
   - 透過 `tools/gridshot_jasa_run.py --data-root <studyRoot> --output "<studyRoot>/6.Reproducibility/<new-stage>" --confirm-vicon-numbering-variants` 執行（必要時先確認是否補入 Vicon 施測順序表）。
   - 上游來源由已封存 `emg_source_completeness`（核對固定 `FINAL_HASHES.json` seal）取得，不可按目錄日期猜版本；全部真實輸出、圖表、繁中報告、`inputs_before/after.json`、`run.json`（`GRIDSHOT_JASA_EXPLORATORY_COMPLETE`）與 `FINAL_HASHES.json` seal 均寫至研究區新唯一目錄。
2. **執行封存後真實資料獨立驗證**：
   - 以 `tools/gridshot_jasa_validate.py --data-root <studyRoot> --report "6.Reproducibility/<new-stage>" --report-seal <seal> --output "<studyRoot>/6.Reproducibility/<new-validation-stage>"` 另立封存階段驗證（須回報 `PASS` 且核對 `report_seal_sha256`）。
3. **重跑合成驗收（若日後修改程式）**：
   - 執行 `LabProject\non2run\.venv-analysis\Scripts\python.exe -B LabProject/non2run/verification/gridshot_jasa_fatigue/checks.py` 與 `mutation_check.py`。

## 治理與判讀紅線

- **方法狀態**：`PROVISIONAL`（事後探索性疲勞分析）。受限於 Vicon 施測順序未由數位檔證實、Cortex 硬體延遲／漂移無紀錄、GridShot 單試次設計及 HPF 內部零值成因未由官方重匯驗證，結果定位為 Phase 2 確認性實驗設計依據，不得直接宣稱為獨立驗證之對外行銷實證。
- **不破壞既有成果**：本支線完全獨立，不修改任何原始錄製檔、不覆寫既有封存，亦不更動既有四任務或條件活動之主結果。
- **工作樹隔離**：本目錄以外既有未提交或未追蹤之其他支線檔案（如 `motion_time_association` 等）不屬本支線範圍，接續開發與提交時須維持獨立 staging，不可混入無關檔案。
