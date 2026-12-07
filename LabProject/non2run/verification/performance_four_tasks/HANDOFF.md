# 四任務成績—動作增量 · 交接

2026-12-07（Europe/Amsterdam）；本文件區分計畫、工程執行與真實交付。真實來源、身分、數值及唯一交付路徑只在研究根。

## 目前狀態

- 來源初步盤點與完整四任務預檢已PASS並封存；首個完整預檢因舊摘要trial型別不同而拒絕，保留INCOMPLETE。沿既有positive_trial正規化，來源／窗不放寬。
- [增量規格](SPEC.md)及[設定](analysis_config.json)已固定；原[三任務計畫](../../PERFORMANCE_MOTION_EXECUTION_PLAN.md)及所有既有SPEC／VERIFY／工程證據保留。
- 通用實作與合成回歸通過：270項、0 failures／errors、1項環境skip；M0為41項、0 failures／errors；13種突變全有repo assertion攔截（errors=0）。來源offset突變的零起點checks沒有鑑別力，非零起點repo測試有攔截，原始結果照實保存。
- 純合成完整報告53組PNG／SVG、四任務面板及16組SmallFlick圖通過字形／非空／連結檢查；[VERIFY](VERIFY.md)、[CHECKS](evidence_01/CHECKS.json)、[回歸](REGRESSION.json)與[smoke](report_smoke_02/REPORT_ACCEPTANCE.json)。
- 真實四任務主分析、SmallFlick M2敏感度、分析內獨立重算、繁中報告、53組PNG／SVG及輸入／舊封存前後hash已通過並seal；首份分析的封存後外部獨立驗證亦PASS。
- [呈現增量02](REPORT_INCREMENT_02.md)另補各端點缺失總表與mr_angle_mean描述，從首份分析及其外部PASS的固定seal承接數值，不重估或挑選結果；新報告已seal，並通過封存後原cells／C3D、集合／指標／模型／固定敏感度／B對比／SD的外部獨立重算。原分析／報告保持不變。
- 最終交付稽核已PASS_FOUR_TASK_DELIVERY並seal：新舊報告／驗證seal固定，呈現增量前後的主要模型、固定敏感度、B對比、重複試次及M2敏感度數值完全相同；原三任務、全部來源及舊工程證據不變。本輪計畫、工程實作與真實交付均完成，方法判定仍PROVISIONAL。
- 最終工程驗收：[呈現檢核](VERIFY_REPORT_02.md)、[最終回歸](REGRESSION_REPORT_02.json)為271項、0 failures／errors、1項環境skip；最終M0為42項、0 failures／errors；原13種加新增2種缺失呈現突變均有assertion攔截（errors=0）。新版完整smoke見 [report_smoke_03](report_smoke_03/REPORT_ACCEPTANCE.json)。

## 操作與追溯

沿 `.venv-analysis`，不安裝／更新依賴，不執行歷史driver。現行入口為 tools/performance_motion_run.py；預設讀本增量設定，舊設定不原地改寫。原三任務重播須用其封存code與設定，不能套新家族冒充同一交付。
預檢需明示 --reference、--validation、--previous-report、--inventory；來源路徑由既有交付manifest固定，不按日期挑版本。--prior-attempt只記錄失敗階段hash，不重用數值。
分析用 --preflight 指向PASS_PERFORMANCE_MOTION_PREFLIGHT階段，--output一律是研究根6.Reproducibility下未存在的新目錄。每階段RUN.ps1保存完整可重播命令。
呈現增量由本目錄rebuild_report.py的 --numeric-report／--numeric-validation明示固定seal上游，保存numeric_reuse.json逐檔hash；新報告數值與來源分析必須完全相同。presentation_oracle.py再以原cells及純量statistics核對HTML前三個表，不依賴產表函式。
分析輸出狀態必須為 PERFORMANCE_MOTION_EXPLORATORY_COMPLETE，後續 performance_motion_validate.py 的獨立階段必須PASS且report_seal_sha256對應FINAL_HASHES.json。
本輪最終交付從研究區delivery階段的references.json找回新版report／validation；run.json須為PASS_FOUR_TASK_DELIVERY。新版報告是呈現增量，原始數值分析由numeric_reuse.json固定seal追溯，原來源重播命令在該分析的RUN.ps1；新版亦有自己的RUN.ps1。不要依日期或相同字首猜版本。
來源與舊交付在 references 固定seal，執行前後查驗；source_manifest包含原cells、標記覆蓋、身分／配對、缺失、預期次數與重建可用性。

## 判讀與方法界線

四任務分開；兩Flick皆含Score／accuracy／hittcount。SmallTrack／GridShot缺擊殺數，不能反推。
主分析所需標記整窗有效、不補值。SmallFlick M2敏感度獨立存m2_reconstruction，記補值範圍／品質／原因；不補手指、不採舊支線個人排除、不改成績或M–R角度集合。
固定家族8／12／12／18／24；所有舊三任務結果在新報告中重算校正p與同時CI。mr_angle_mean只描述。
SmallFlick不預設穩定／靈活；原LargeFlick穩定及SmallTrack／GridShot靈活假設保留。動作數值方向沒有優劣判定。
重複試次SD為ddof=1描述、至少兩次，完整同次數為主要SD配對；GridShot為NOT_ESTIMABLE_NO_REPEATS。
noninferiority_margin=null，NOT_ASSESSED_NO_MARGIN；不顯著不能證明靈活性。動作窗不是確認計分時長，不計每秒率。
方法PROVISIONAL；實作驗收不等於方法核可。學習需求留本專案，不提升status.judge。

## 工程證據重播

所有合成產生器要使用新輸出目錄；不要重跑至已有evidence、trace或VERIFY。checks.py為可重跑唯讀檢查；evidence.py、smoke_report.py、impact.py、write_verification.py會建立新證據。
guards.py需讀本輪inventory來核對初始未提交檔案、舊證據bytes及M0凍結source hash；不再用舊guard要求新程式符合舊hash。
來源契約的checks共用純合成fixture，不能冒稱獨立來源擷取；數值oracle為Horn、statsmodels、scipy配對t與手算SD／範圍。errors不算突變成功攔截。
本輪不commit、不push；既有未提交內容與未追蹤實作保留。
