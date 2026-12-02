# 研究封存導航操作與 agent 啟動

先讀研究資料根目錄內 `6.Reproducibility/README.md` → `navigation/CURRENT.md` → 對應 `navigation/topics/*.md`。再用 `CATALOG.json` 核對用途、四種狀態、固定 upstream seal、獨立驗證範圍與 SPEC／VERIFY。最後才讀該階段報告與必要資料表。PROGRESS 下方早期 I–M 提案是歷史，不能代表目前 M–R。

可直接交給下一個 agent：

> 從研究區 6.Reproducibility/README.md 與 navigation/CURRENT.md 開始，按研究問題讀 topic、查 CATALOG，再核對 upstream 固定 seal 與最近一次相符快照的 CHECKS。M–R 是中指–無名指四點三維角；舊 I–M 角度是歷史，但舊來源配對、分數 cells 與同來源 EMG 儲存 QC 可能仍適用。先查用途範圍，別按前綴或日期廢棄資料。獨立計算核對不是獨立研究重複，封存不是方法核可；未決項繼續未決。不要重跑舊證據產生器或改既有研究階段。

從 repository 根目錄執行；`$archive` 由使用者指定為研究區的 `6.Reproducibility`，不是其父目錄。使用已存在的環境，不安裝或更新依賴。

```powershell
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
$tool = 'LabProject/non2run/tools/archive_navigation.py'
$archive = '<研究資料根目錄>/6.Reproducibility'
& $py -B $tool query --root $archive --topic finger_mr_score
& $py -B $tool query --root $archive --topic heading_dispersion --scope all
& $py -B $tool query --root $archive --topic historical_im --scope historical
& $py -B $tool query --root $archive --topic emg_mvc --scope supporting
& $py -B $tool check --root $archive
& $py -B $tool build --root $archive --verify-sources
```

`query` 預設列 current，另支援 all／historical／supporting。`--details` 明示輸出研究 metadata，僅在確有需要且允許的研究介面使用；一般 console 不輸出數值或例外內容。`check` 完全唯讀，不寫紀錄，重新雜湊封存 bytes、manifest 列入檔案、已宣告的原始來源，並檢查目錄、連結與導航一致性。需要保存檢查紀錄就用 `build`，它只寫導航與新快照，不執行科學分析。

`build` 讀研究區 `navigation/POLICY.json`，先保存既有 README 與導航原 bytes，再建立新的唯一快照。可明示 `--snapshot-name <新名稱>`；名稱已存在會拒絕。初次建立可用 `--policy-stdin` 讀 reviewed JSON；實際研究階段與來源關係只放研究區 policy，不放工程測試或 Git。更新 policy 請經 `--policy-stdin` 交給 build，避免事先改動現有 policy 而失去舊版。新內容、舊內容與當次 policy 都留在快照。

快照包括 `previous/`、`previous_navigation.json`、`POLICY.json`、`generated/`、`archive_before.json`、`archive_after.json`、`archive_invariance.json`、`CHECKS.json`、`navigation_hashes.json`，完成後才有 `COMPLETE`。失敗快照保留 `INCOMPLETE` 與例外，不能重用。導航不是對整個研究根目錄重新簽署的科學封存。發布中斷時可能只更新部分導航；唯讀 check 能偵測不一致，應用另一個新快照修復，不刪除失敗快照。

回傳碼：0＝操作完成且未發現檢查問題，1＝操作完成但存在問題（可能是歷史 manifest／來源缺件），2＝未完成／輸入拒絕。1 不代表科學方法失敗；0 也不代表研究方法核可。詳細問題在研究快照 CHECKS 與 CATALOG，console 只列一般狀態。唯讀 check 的詳細資料可在受控研究程式呼叫 `readonly_check()` 取得，禁止寫進工程文件。

`CATALOG.schema.json` 描述目錄結構。所有真實判定來自研究區 policy 與封存 metadata；CURRENT 和 topic 頁由同一 catalog 產生。程式不依日期、mtime、最大序號選 current。每個上層目錄與含 run／manifest／INCOMPLETE 的子階段各有穩定 path-derived id；其他所有子目錄也完整列於 `directories`，不把 trial cache 目錄誤作新的研究結論。

兩種歷史 hash 格式為 path→SHA-256 map 與含 path／sha256 的 list。未知結構標 UNKNOWN；格式錯誤、重複 JSON keys、重複 target、越界、缺檔與 bytes 不符均記錄。PASS_LISTED_FILES 僅指 manifest 列出的檔案，未列入檔案不受該 manifest 保證。前後 inventory 另外比較所有科學封存檔案的集合、size 與 SHA-256，排除 root README 與 navigation。原始來源只核對已宣告的 source_snapshots／input_snapshots；未宣告來源保持 NOT_CHECKED，不解碼訊號，不核對科學數值。

路徑拒絕 traversal、absolute／drive／UNC／ADS、symlink 與 junction。不跟隨連結替代索引。archive inventory 包含成功與 INCOMPLETE 階段；父階段狀態不會傳給子階段。新增階段尚無 reviewed policy 時完整列出 UNKNOWN，不能自動成為 current。所有缺件、方法限制及適用範圍都必須在研究區如實補註。

合成回歸（不讀真實研究資料、不重跑舊證據產生器）：

```powershell
& $py -B -m unittest discover -s LabProject/non2run/tests -p test_archive_navigation.py -v
```

本輪交接見 [NAVIGATION_HANDOFF.md](NAVIGATION_HANDOFF.md)；一般驗收見 [verification/archive_navigation/VERIFY.md](verification/archive_navigation/VERIFY.md)。
