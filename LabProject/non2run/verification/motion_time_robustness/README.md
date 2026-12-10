# 既有錄製的動作時間結構穩健性診斷

本單元實作 `IMPLEMENTATION_PLAN.md`，固定使用 `analysis_config.json`。目的為描述兩項既定候選指標在完整六速度門檻、片段規則、標記子集及濾波設定下的依賴性。沒有獨立物理真值，不能由一致性或工程通過宣告速度、靜止或片段準確。方法仍為 PROVISIONAL；研究者 judge 留白；不計算新的 Score 關聯。

## 文件與責任

| 單元 | 規格／驗收 |
|---|---|
| 整合、來源及保存 | `SPEC_IO.md`、`io_engineering/SPEC.md` |
| mask／規則／重疊圖 | `masks/SPEC.md`、`masks/checks.py` |
| 近門檻／重複錄製／排序／三時間段 | `summaries/SPEC.md`、`summaries/checks.py` |
| 原始座標、子集、單次濾波 | `signals/SPEC.md`、`signals/checks.py` |
| 封存後獨立重算 | `validation/SPEC.md`、`tools/motion_time_robustness_validate.py` |
| 全流程純合成測試 | `check_pipeline.py`、`pipeline_*/` |

三個 sub-agent 分別負責 masks、summaries、signals；主控整合來源閘門、CLI、報告與實際執行。封存後驗證使用另寫的 scalar 規則、statistics 彙整、逐區間標籤重疊圖及 BA 質心濾波；共用 archive reader、C3D 解碼器的依賴明列，不能稱完全獨立的儀器量測。

## 命令

以下為 PowerShell 範本。僅使用既有 `.venv-analysis`，不安裝依賴、不執行歷史 driver。每個輸出名稱必須尚未存在。`<...>` 必須替換成明指的新階段與實際 seal，不能按日期猜上游版本。

```powershell
$analysisPython = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
$robustnessEntry = 'LabProject/non2run/tools/motion_time_robustness_run.py'
$studyRoot = 'C:/Users/Hsin.YH.Yang/BenQ/01_UR_Lab/2025_02 Asymmetry'
& $analysisPython -B $robustnessEntry engineering --output 'LabProject/non2run/verification/motion_time_robustness/<new-engineering>'
& $analysisPython -B $robustnessEntry preflight --data-root $studyRoot --engineering '<PASS-engineering-directory>' --output "$studyRoot/6.Reproducibility/<new-preflight>"
& $analysisPython -B $robustnessEntry analyze --phase primary --data-root $studyRoot --preflight '6.Reproducibility/<preflight>' --preflight-seal '<preflight-seal>' --output "$studyRoot/6.Reproducibility/<new-primary>"
& $analysisPython -B $robustnessEntry analyze --phase secondary --data-root $studyRoot --preflight '6.Reproducibility/<preflight>' --preflight-seal '<preflight-seal>' --output "$studyRoot/6.Reproducibility/<new-secondary>"
& $analysisPython -B $robustnessEntry validate --data-root $studyRoot --report '6.Reproducibility/<report>' --report-seal '<report-seal>' --output "$studyRoot/6.Reproducibility/<new-validation>"
```

兩階段分別 validate，再以 delivery 模式明指 `--primary/--primary-seal`、`--secondary/--secondary-seal`、`--primary-validation/--primary-validation-seal`、`--secondary-validation/--secondary-validation-seal`。每階段 `RUN.ps1` 已寫出使用凍結 code、原設定及新輸出目錄的完整重播命令。

若要重跑純合成流程，執行 `check_pipeline.py --output <new-pipeline-evidence>`；既有 `io_engineering/smoke.json` 是 append-only 的成功入口，重做時須在新的驗證單元保存新的入口，不可覆寫舊證據。程式沒有自動 commit/push。

## 輸出與判讀

primary 保留每筆六 T 摘要、15 mask 配對、18規則步驟、96規則設定、90規則比較、18近 T 帶寬、完整重疊圖，以及 available/common 重複錄製變異與排序比較。secondary 保留三時間段、三標記子集、六濾波分支及全部不可估原因。所有原錄製與原不可估列均保留；原生 fs、原始索引、20／150秒窗及單位不變。

逐錄製保存速度、132個 primary packed masks（18 baseline stage、18 change masks、96 grid final）、secondary 分支速度與 masks。packbits 另存 n/fs/offset/bitorder，padding 不進分母。分段邊界及圖分量均可由封存表重建。

真實資料、例外、表格與結果只寫研究根目錄下新的 `6.Reproducibility` 階段；版本庫只保存通用程式、事前規格與純合成工程證據。既有程式、舊封存及原三份計畫文件由 `BASELINE.json` 逐檔核對 bytes。新增 Git `-text` 規則保護本單元測試時的原始換行。
