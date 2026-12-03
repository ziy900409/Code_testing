# accuracy／hittcount 次要探索分析

先讀 [SPEC.md](SPEC.md)、前輪 [規格](../angle_emg_score/SPEC.md) 與 [續作要求](../angle_emg_score/SECONDARY_ENDPOINTS.md)。本單元不修改前輪工作，僅放通用程式與合成測試。所有受試者資料、科學數值、圖表、報告與實際執行紀錄只進研究根的新階段。

研究者在關聯分析前確認：四任務 accuracy = 100 × 擊殺數／開槍數；原始 hittcount = 擊殺數。計分時長未知，不反推分母、不用分析窗冒充 exposure。Score 保留主要結果，本輪明列看過 Score 後的次要探索。

使用既有 `.venv-analysis`，不安裝或更新套件。由repo根執行，將研究根放入 `$dataRoot`，輸出名稱必須尚不存在：

```powershell
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
& $py -B -m unittest discover -s LabProject/non2run/tests -p test_accuracy_hittcount.py -v
& $py -B -m unittest discover -s LabProject/non2run/tests -p test_angle_emg_score.py -v
& $py -B LabProject/non2run/tools/accuracy_hittcount_run.py preflight --data-root $dataRoot --output (Join-Path $dataRoot '6.Reproducibility/accuracy_hittcount_preflight_NEW')
& $py -B LabProject/non2run/tools/accuracy_hittcount_run.py analyse --data-root $dataRoot --preflight '6.Reproducibility/accuracy_hittcount_preflight_NEW' --output (Join-Path $dataRoot '6.Reproducibility/accuracy_hittcount_analysis_NEW')
```

預檢保存工作簿原cell/type/cache/location及原始顯示格式、來源覆蓋、文件定義查核與前後SHA256。其歷史未決字典不覆寫；分析入口在擬合前以研究者補充更新當前字典與設定。固定來源以run、seal、獨立PASS驗證交叉核對，不按日期選最近版本。指定成績bytes例外僅在全部原cell完全相同時成立，其他來源不放寬。

主模型為各端點原單位線性條件平均關聯、個人固定截距、條件B參考、群聚CR1／t(G−1)。hittcount另做固定Poisson log-mean QMLE敏感度；無offset、非命中率。accuracy效果為百分點，hittcount主效果為擊殺數差。A家族固定6項、C固定18項；保留不可估狀態。

各端點與肌群獨立建立資料集合，不以Score或另一端點缺失裁減。重用已驗正式窗M–R平均角度、十二人一致RMS與既定B參考，不重算訊號、不重選候選；Score及不依賴新端點的角度—EMG模型與圖直接重用。

輸出：繁中 `REPORT.html`、PNG／SVG、定義字典、來源與串接稽核、可追溯整合表、subsets、全係數／covariance、診斷、逐人移除、固定敏感度、Score比較、執行版本與程式快照。合成M0／突變、已知答案、scipy獨立score求解、statsmodels OLS／GLM核對及真實原cell／集合獨立驗證均寫研究階段。全部通過且來源前後不變才封存。

失敗階段保留 INCOMPLETE，重試另建目錄，可用 `--prior-attempt <相對失敗階段>` 記錄前次檔案雜湊；絕不續寫。實作PASS不授予方法judge；正式MVC、Cortex延遲／漂移、小群組與同批指標選擇限制保留。

獨立封存後驗證由 [verify.py](verify.py) 執行；另建驗證階段，直接讀原始工作簿、實際candidate_ranking與raw來源鍵，重建全部主模型矩陣，並產生純合成逐行trace：

```powershell
& $py -B LabProject/non2run/verification/accuracy_hittcount/verify.py --data-root $dataRoot --report '6.Reproducibility/accuracy_hittcount_analysis_NEW' --output (Join-Path $dataRoot '6.Reproducibility/accuracy_hittcount_validation_NEW') --trace-tool $traceTool
```

`$traceTool` 指 sci-code-verify 技能的 `scripts/trace.py`。封存報告為數值與圖表交付；獨立驗證階段的 `run.json.report/report_seal_sha256` 指向被驗交付，不能依日期猜版本。

若分析已完成數值／敏感度／全部圖，但只在報告呈現失敗，可另建交付目錄執行 `publish-candidate --prior-attempt <失敗階段>`。這不把INCOMPLETE當成已驗上游：重新驗全部正式來源、逐筆原cell／集合與獨立模型，保存候選全檔雜湊及原數值程式快照，數值與圖檔逐檔相同才接受。舊失敗階段不續寫。執行資源快照屬當次環境，不當成須與前次相同的科學表格。

```mermaid
flowchart LR
    accTitle: 次要端點可追溯分析流程
    accDescr: 經封存驗證的角度與EMG，和原始端點獨立串接；分析完成後再以不同程式核對來源與模型。
    A[已驗角度與原始EMG] --> P[來源與seal預檢]
    W[成績原cell與研究者定義] --> P
    P --> S[逐端點獨立集合]
    S --> M[人內模型與固定敏感度]
    M --> R[圖表與繁中報告]
    R --> V[原cell與獨立模型重播]
    V --> F[全部通過後封存]
```
