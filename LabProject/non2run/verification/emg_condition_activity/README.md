# 條件與肌群活動入口

目前交付狀態、實作提交、來源鏈定位與下一輪順序見 [HANDOFF.md](HANDOFF.md)。實測數值與實際階段路徑仍只在研究區。

沿用 `.venv-analysis` 與鎖定依賴，不安裝或更新。所有資料與真實產物只寫研究root的新階段。
程式庫根目錄執行；每次必須提供尚不存在的output，INCOMPLETE也不得重用。

```powershell
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
& $py -B -m unittest discover -s LabProject/non2run/tests -p 'test_emg_condition*.py' -v
$dataRoot = '<研究資料根目錄>'
& $py -u -B LabProject/non2run/tools/emg_condition_run.py `
  --data-root $dataRoot `
  --audit-stage '6.Reproducibility/<來源完整性封存>' `
  --raw-stage '6.Reproducibility/<十二人一致原始重算封存>' `
  --evidence-stage '6.Reproducibility/<已驗證決策與條件摘要封存>' `
  --validation-stage '6.Reproducibility/<獨立驗證封存>' `
  --sensor-workbook '0.Document/<研究者指定貼點工作簿.xlsx>' `
  --analysis-date '<YYYY-MM-DD，使用者時區日期>' `
  --confirm-vicon-numbering-variants `
  --output "$dataRoot/6.Reproducibility/<全新條件活動階段>"
```

資料封存前後核對hash；重核上游原始輸入hash一次，結尾核對metadata，不能稱全量原始檔前後雙hash。
不執行角度、成績、中介、重新濾波或新的MVC估計。封存內RUN.ps1保存實際參數。
正式正規化主指標不可估計時，保留96格缺口表；探索性原始RMS人內比值不升格替代。
報告含每人B／C／C−B、各肌群平均log2比值與CI、方向人數、精確符號檢定、多重比較及敏感度。
研究者本輪提供的通道對應另存sensor_mapping.csv與來源hash；不能單憑程式具名通道宣稱貼點核實。
confirm-vicon-numbering-variants只限本輪研究者明確確認肌群不變而編號不同的來源；其他研究資料不可直接沿用此確認。

`verify_synthetic.py` 是會寫 CHECKS 的證據產生器；原 CHECKS／trace 已提交，不列入一般原地重跑。若要重建，先使用完整暫存副本／新驗證單元，保留既有證據 bytes；讀取既有 VERIFY／CHECKS 與上列 unittest 均不覆寫舊證據。

## 出版與獨立核對

圖表版面重建只讀取已封存表格，不重估數值；全部CSV的hash必須相同。每一步用不同新目錄。

```powershell
& $py -u -B LabProject/non2run/tools/emg_condition_publish.py `
  --data-root $dataRoot --report-stage '6.Reproducibility/<數值分析封存>' `
  --output "$dataRoot/6.Reproducibility/<新出版階段>"
& $py -u -B LabProject/non2run/tools/emg_condition_validate.py `
  --data-root $dataRoot --report-stage '6.Reproducibility/<新出版階段>' `
  --output "$dataRoot/6.Reproducibility/<新獨立核對階段>"
```

獨立核對使用Python scalar累加／配對、SciPy均值區間與手算二項分布，另驗證主要正規化缺口、來源hash、通道確認、HTML連結及48組圖檔。
核對不改報告或任何封存；真實數值與失敗紀錄仍只存新研究階段。
