# 成績與動作特徵 · 執行入口

範圍及方法依 [執行計畫](../../PERFORMANCE_MOTION_EXECUTION_PLAN.md)。交付狀態見 [HANDOFF](HANDOFF.md)；先讀 [SOURCE_SPEC](SOURCE_SPEC.md)、[ANALYSIS_SPEC](ANALYSIS_SPEC.md)、[固定設定](analysis_config.json) 與 [最新實作檢核](VERIFY-20261207.md)。
OLS 數值增量另見 [規格](numerics_01/SPEC.md)、[決策](numerics_01/DECISIONS.md) 與 [檢核](numerics_01/VERIFY.md)：同一公式統一 SVD 與矩陣排列，保留原容差，舊函式與證據不改。

本輪只使用 motion 與成績；來源預檢從已驗次要端點交付及其獨立驗證沿固定 seal 重讀角度／配對來源，不以 EMG 有效性裁減。
真實資料、來源與結果只寫研究根下新 `6.Reproducibility` 階段，舊資料、工作簿、封存與既有證據不覆寫。失敗目錄保留 INCOMPLETE，重試另取新名稱。

由 repository 根執行，沿 `.venv-analysis`，不安裝／更新依賴。`$dataRoot` 是既有研究根；`$reference`／`$validation` 依既有交接及 PASS／seal 交叉核對定位，不按日期挑版本。

```powershell
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
$tool = 'LabProject/non2run/tools/performance_motion_run.py'
& $py -B $tool preflight --data-root $dataRoot --reference $reference --validation $validation --output (Join-Path $dataRoot '6.Reproducibility/performance_motion_preflight_NEW')
& $py -B $tool analyse --data-root $dataRoot --preflight '6.Reproducibility/performance_motion_preflight_NEW' --output (Join-Path $dataRoot '6.Reproducibility/performance_motion_analysis_NEW')
& $py -B LabProject/non2run/tools/performance_motion_validate.py --data-root $dataRoot --report '6.Reproducibility/performance_motion_analysis_NEW' --output (Join-Path $dataRoot '6.Reproducibility/performance_motion_validation_NEW')
```

每一階段保存執行版本、完整工具／規格快照及 seal。分析階段包含可改用新目的地的 `RUN.ps1`、原儲存格／來源覆蓋／配對與缺失、逐錄製動作、逐試次成績、各模型集合與診斷、B對比、跨試次摘要、固定敏感度、獨立重算、繁中 `REPORT.html` 及 PNG／SVG。重試可加 `--prior-attempt <相對失敗階段>`，只保存並核對舊檔hash，不重用其數值或提升其狀態。
預檢不估新關聯。分析先重驗來源，完成數值獨立核對與圖表連結驗收，最後重驗來源／上游封存才 seal；獨立驗證另建封存，`run.json.report/report_seal_sha256` 固定指向被驗報告。

```powershell
& $py -B -m unittest discover -s LabProject/non2run/tests -v
```

一般回歸只讀既有工程證據。`evidence.py --output <新目錄>`、trace、impact 及 `write_verification.py` 是本輪純合成證據產生器，勿覆寫已有輸出；既有 `VERIFY.md` 不原地重建。M0／突變、trace、impact 與 REGRESSION 的範圍各自獨立，不能代替真實來源驗證或方法核可。

Score 是主要端點，accuracy／擊殺數為次要；SmallTrack／GridShot沒有擊殺數欄位。GridShot 無跨試次重複，margin 未定，不產生不劣性通過／未通過判定。方法層維持 PROVISIONAL；實作驗收不表示已證明研究假設。
