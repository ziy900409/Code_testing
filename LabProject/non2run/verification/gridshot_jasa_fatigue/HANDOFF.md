# GridShot 150 秒 EMG 疲勞斜率（JASA）· 交接

2026-12-10；本文件供後續 AI agent 與研究者接續使用，明確區分「事前規格／唯讀預檢」與「工程實作／真實交付」。
所有真實受試者身分、來源檔名、缺口清單、休息時間紀錄、數值與 seal 一律只存研究資料根目錄 `6.Reproducibility/`，不寫入本程式庫。

## 目前狀態

- **已完成**：
  1. 已起草事前分析規格 [SPEC.md](SPEC.md)（涵蓋 Vicon 與 Cortex 十二人一致規格、原生多速率讀取、`float32_division` 時間相容性契約、空白時間欄∪延伸零值∪濾波緩衝遮罩、純淨 1 秒 Welch 子段 MDF／MNF、滑鼠質心速度斜率協變量、固定家族 F1/F2 與 7 項敏感度、合成已知答案與突變驗收條件）。
  2. 已於研究資料根目錄完成 Cortex GridShot 原始 EMG／HPF 唯讀預檢並封存（含 `FINAL_HASHES.json` seal），確認後續納入 Cortex 需採用「原生 HPF＋`float32_division` 驗證＋空白／延伸零值聯合遮罩＋純淨 Welch 子段」設計，且須保留重錄／短休息間隔之敏感度檢核。
- **尚未開始（不可誤認為已完成交付）**：
  1. 尚未取得研究者對 [SPEC.md](SPEC.md) 之最終定案確認（含是否補入 Vicon 施測順序紀錄）。
  2. 尚未實作 `tools/` 通用計算與執行管線、尚未撰寫合成已知答案測試／獨立 Oracle／M0 與突變驗收。
  3. 尚未執行全十二人真實 GridShot 150 秒 JASA 分析、尚未產出研究區封存報告或通過封存後獨立驗證。

## 後續 AI Agent 接續步驟

1. **先確認規格核可與待補資訊**：
   - 先讀 [SPEC.md](SPEC.md) 與本檔，確認研究者是否調整參數（主分析 6 肌 vs 近端 2 肌分層、10 秒大窗、濾波／陷波與低訊噪門檻），並確認是否已有 Vicon 施測順序表可併入敏感度模型。
2. **先做工程實作與合成驗收（嚴守 `.venv-analysis`）**：
   - 僅使用既有 `LabProject/non2run/.venv-analysis`，不額外安裝依賴、不執行歷史 driver。
   - 依 [SPEC.md](SPEC.md) 第 3–7 節於 `tools/` 與 `tests/` 建立通用實作、合成已知答案測試、獨立 Oracle（手動 FFT／`scipy.signal.welch`／`theilslopes`／`2^n` sign-flip）與 M0／暫存副本突變測試（`failures`／`errors`／`exit` 分欄）。
   - 將工程驗收證據與 `VERIFY.md` 存於本目錄下新版本（append-only，不覆寫舊證據），不得把任何真實資料寫入程式庫。
3. **再執行真實十二人分析與封存後獨立驗證**：
   - 上游來源由已封存 `emg_source_completeness`（核對固定 `FINAL_HASHES.json` seal）取得，不可按目錄日期猜版本。
   - 全部真實輸出、逐試次／逐通道表、150 秒子窗時序、圖表（PNG/SVG）、繁中報告、`inputs_before/after.json`、`code_provenance.json`、`run.json` 與 `FINAL_HASHES.json` seal 均寫至研究資料根目錄 `6.Reproducibility/` 下尚未存在之新目錄。
   - 分析完成封存後，另立獨立驗證階段重算來源、遮罩、濾波、MDF／RMS 斜率、速度斜率與統計推論並 seal。

## 治理與判讀紅線

- **方法狀態**：`PROVISIONAL`（事後探索性疲勞分析）。受限於 Vicon 施測順序未由數位檔證實、Cortex 硬體延遲／漂移無紀錄、GridShot 單試次設計及 HPF 內部零值成因未由官方重匯驗證，結果定位為 Phase 2 確認性實驗設計依據，不得直接宣稱為獨立驗證之對外行銷實證。
- **不破壞既有成果**：本支線完全獨立，不修改任何原始錄製檔、不覆寫既有封存，亦不更動既有四任務或條件活動之主結果。
- **工作樹隔離**：本目錄以外既有未提交或未追蹤之其他支線檔案（如 `motion_time_association` 等）不屬本支線範圍，接續開發與提交時須維持獨立 staging，不可混入無關檔案。
