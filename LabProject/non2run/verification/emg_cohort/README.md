# 十二人 EMG 一致探索入口

本流程已提交為 `3602347`；完整實作、驗證、來源追溯與後續決策見 [HANDOFF.md](HANDOFF.md)。需要僅條件／肌群活動時另讀 [後續支線](../emg_condition_activity/HANDOFF.md)，不要混用兩者的檢定。

沿用 `.venv-analysis`，不安裝／更新依賴。先執行合成驗收，再執行原始重算與統計報告。
每個目的地必須是研究 root 下不存在的新階段；成功封存或 INCOMPLETE 均不得重用。

```powershell
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
$dataRoot = '<研究資料根目錄>'
& $py -B -m unittest discover -s LabProject/non2run/tests -p 'test_emg_cohort.py' -v
& $py -u -B LabProject/non2run/tools/emg_cohort_run.py --data-root $dataRoot --output "$dataRoot/6.Reproducibility/<new_raw_stage>"
& $py -u -B LabProject/non2run/tools/emg_cohort_validate.py --data-root $dataRoot --raw-stage '6.Reproducibility/<new_raw_stage>' --output "$dataRoot/6.Reproducibility/<new_validation_stage>"
& $py -u -B LabProject/non2run/tools/emg_cohort_report.py --data-root $dataRoot --raw-stage '6.Reproducibility/<new_raw_stage>' --validation-stage '6.Reproducibility/<new_validation_stage>' --output "$dataRoot/6.Reproducibility/<new_report_stage>"
& $py -u -B LabProject/non2run/tools/emg_cohort_publish.py --data-root $dataRoot --analysis-stage '6.Reproducibility/<new_report_stage>' --output "$dataRoot/6.Reproducibility/<new_final_stage>"
```

原始階段保存全部來源 hash、參數、程式快照、MVC 候選與原始試次×通道結果。
報告階段以 sealed 原始階段為輸入，不因成績缺值篩選。
Vicon 任務零點已由研究者在本輪補充確認；原始階段執行前的 provisional 標籤在報告決策檔明示提升，數值窗不變。
MVC 未指定有效收縮時段；一致新參考是全有效原始候選的最大0.5秒RMS，仍為 provisional，不能當成正式 %MVC。
電極紀錄待補；具名通道不等於電極核實。Cortex觸發參數／延遲／漂移仍暫定。
本輪方法層judge均未取得；合成通過只驗證實作。

上述待補為原始階段的當時判定；後續條件支線已有指定貼點文件與研究者確認，適用範圍見其 SPEC／HANDOFF，不覆寫原始封存。`verify_synthetic.py`／`write_verification.py` 會寫既有驗收檔，不列一般原地重跑；重建須用完整暫存副本／新驗證單元保留舊證據。
