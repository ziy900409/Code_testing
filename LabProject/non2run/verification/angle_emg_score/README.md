# 夾角、EMG 與成績整合

本單元只新增通用程式、事前規格與合成測試。所有真實來源、科學數值、圖表、報告與執行紀錄均輸出研究根下新的 `6.Reproducibility` 階段。

## 執行狀態（2026-12-03）

Score 的三方來源整合、模型／敏感度、報告出版及獨立重播已完成並封存。續作先讀 [HANDOFF](HANDOFF.md)；實際有效資料、結果、階段名稱及 seal 只讀研究區。出版版的科學表格與分析封存逐檔相同，僅重出圖表及呈現；負號與下標字型已驗收。

十項合成測試通過；M0通過、六種突變均由assertion揭露且無errors；獨立來源與模型重播十一項通過。實作證據在研究階段，沒有搬回程式庫，也未原地重建舊驗證產物。執行時的 HEAD 先於本次提交，追溯應核對工具快照／hash與code_version，而非只比HEAD。

accuracy／原欄名hittcount已查核來源欄位並備妥 [次要端點續作要求](SECONDARY_ENDPOINTS.md)，新增端點的整合／模型／報告尚未執行。不要將較早歷史支線曾探索過這些欄位，當成本輪新EMG來源與模型已驗收。

入口：`tools/angle_emg_score_run.py`；純計算：`tools/angle_emg_score.py`；圖表及繁中報告：`tools/angle_emg_score_report.py`。

沿用 `.venv-analysis`，不安裝或更新套件。從程式庫根目錄執行：

```powershell
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
& $py -B -m unittest discover -s LabProject/non2run/tests -p test_angle_emg_score.py -v
$dataRoot = '<使用者指定的研究根目錄>'
$newStage = Join-Path $dataRoot '6.Reproducibility/angle_emg_score_NEW_UNIQUE_NAME'
& $py -B LabProject/non2run/tools/angle_emg_score_run.py --data-root $dataRoot --output $newStage
```

執行前閱讀 [SPEC.md](SPEC.md)。來源階段是依內容、雜湊、交互引用與驗證狀態固定；若來源改變須建立新的來源選擇規格，不能只改日期。

本輪研究者確認 Score 越高越好；單位細節、計分公式與實際涵蓋時長仍未知。正式 MVC 未建立，EMG 是探索性 RMS 人內比值，Cortex 同步仍暫定。

主要模型採個人固定截距、B參考條件、人內預測變數與受試者群聚CR1/t區間；人間描述另列。逐試次成績不作獨立受試者；條件分數須先聚合特徵，不可複製。

合成測試包括已知斜率、純人間關聯反例、獨立statsmodels群聚區間、串接唯一性、條件粒度、置中、單位與方向；每次實際執行另做M0與突變驗收，證據隨研究階段保存。

輸出包含 `integrated_recordings`、`integrated_trial_channels`、`subsets/`、串接稽核、缺值／排除、模型／診斷／敏感度、`figures/*.png/*.svg`、`REPORT.html`、`RUN.ps1`、前後輸入雜湊、程式快照及封存。失敗保留INCOMPLETE，重試必須新目錄。

已封存分析可用 `verification/angle_emg_score/publish.py --data-root <root> --analysis <相對分析階段> --output <全新報告目錄>` 重出報告。它逐檔複製並驗證既有數值表，不重新選指標或擬合模型；另驗中文字與數學符號字型、PNG/SVG及報告連結。

獨立來源與模型重播：`verification/angle_emg_score/verify_report.py --data-root <root> --report <相對報告階段> --output <全新驗證目錄> --trace-tool <sci-code-verify/scripts/trace.py>`。
此入口直接重讀原成績儲存格、封存角度陣列、原始EMG數值與來源鍵，以獨立設計矩陣／statsmodels重算係數和群聚區間，另外產生純合成trace；不覆寫報告。

方法層維持 provisional；KB既有佇列只收另一專案，不擴寫該佇列。此單元待學習需求：小群組群聚推論、條件調整後估計對象、EMG分母與同步、同批資料指標選擇。實作通過不替研究者取得judge或方法簽核。
