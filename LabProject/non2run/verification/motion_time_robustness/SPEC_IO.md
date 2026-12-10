# 既有資料穩健性診斷 · 整合事前規格

2026-12-09；來源為同目錄IMPLEMENTATION_PLAN.md及PARAMETERS_PROPOSAL.json；analysis_config.json僅將提案凍結為執行設定，研究方法仍PROVISIONAL。
本檔在整合入口實作前固定。三個純計算單元各自先SPEC、已知答案與scratch參考鑑別，再實作；本單元負責來源閘門、集合、報告與可重播性。

## 1. 輸入與集合

固定五個source_roles的path/seal與預期PASS；核對入口／驗證互指及packaging_reuse父seal，不按日期挑版本。任何INCOMPLETE／hash／角色衝突拒絕。
母集合與原不可估原因由速度報告recordings.json承接，只擷取job_id、subject、task、condition、system、fs、單位、來源path/hash、窗與狀態欄；不讀Score cells作分析，不重做舊主分析、M2及缺失分析。
原三標記有效集合固定；階段primary只讀封存speed.npz（allow_pickle=False），secondary才讀原始C3D並驗證hash。原生fs、20/150秒、索引、單位、D=(N−1)/fs不變。
所有來源消費前／後完整hash；相同實體檔案的別名可共用本次計算hash，仍逐一核對原expected hash。不得以mtime代替content驗證。

## 2. 計畫介面及輸出

CLI：engineering、preflight、analyze --phase primary/secondary、validate、delivery。每個研究階段只能建立研究根6.Reproducibility下未存在的新目錄。
每筆有效primary輸出六T基準、15種mask配對、18列三步規則、96列規則網格、90列規則配對、18列近T帶寬。完整母集合均有recordings／not_estimable_reasons，不可估不填0。
secondary使用固定global mask作三時間窗、三LOO標記及六filter分支。所有分支保持母集合；不可支援保留原因。不同錄製不作時間／事件對齊。
repeatability、order comparisons由全部基準摘要建立：同人task/condition/system，兩指標各自valid集合；available與跨六T共同集合並列，n>=2 ddof1，無重複SD=null。
時間軸、mask及圖例可重建：保存每錄製各設定mask的packbits與n/fs/offset/bitorder，解包須截掉填充尾樣本；摘要JSON/CSV不重複展開密集布林陣列。
分段重疊圖保留每個分量與其原始區間；大表用每錄製JSON及根層索引，根層CSV保留完整摘要與可估數，不強行硬配split/merge。

## 3. 已知答案及工程鑑別（待執行）

| 案例 | 預期 |
|---|---|
| 純合成固定來源鏈與C3D | preflight PASS、primary/secondary完整、Score未估；凍結入口在新工作目錄可重播 |
| 錯seal、改NPZ、INCOMPLETE、母集合／軸衝突 | 拒絕或保留INCOMPLETE；不能換來源 |
| 全低速／單次／缺一marker | med=null、SD=null；LOO不得擴大主集合 |
| 非8倍數mask packbits | 解包後原長度與每格完全相同，末端padding不算曝光 |
| 基準六T摘要、狀態與分段 | 封存speed逐格重播與舊輸出相符；BA浮點差另列，不改 > 分類 |

獨立整合核對以scalar分母／中位數、逐元素規則、朴素interval圖及statistics SD；不能只呼叫production再自比。shared archive/C3D readers與重用unit checks要明示。
M0及突變在scratch執行，至少漏來源gate、offset、packbits長度、錯分母、漏不可估列、錯SD集合、Score gate與凍結漏測試來源；assertion/errors/exit分欄，崩潰不算攔截。

## 4. 保存及判定

數值容差沿凍結設定，僅工程用途；方法容忍度全部null、researcher_status_judge=null，所有八項Score保持NOT_ASSESSED_THRESHOLD_UNVALIDATED。
原計畫／提案／舊程式／規格／證據／封存bytes不改。真實資料、例外與結果只寫研究根新階段，版本庫只通用程式與純合成證據，不自動commit/push。
交付繁中REPORT.md/html、完整表、PNG/SVG、不可估原因、設定／code／套件版本／RUN.ps1／FINAL_HASHES及外部驗證與最終索引。固定可視化選例規則，不按Score或只選穩定案例。
工程、資料內穩健性與研究用途三層分列；只產生觀察事實，不以敏感性或一致性自動判方法有效，不撤銷獨立參考不足結論。
