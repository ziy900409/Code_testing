# 分工與紀錄責任

| 擁有者 | 檔案範圍 | 工作 | 目前閘門 |
|---|---|---|---|
| root | 根層規格、config、入口、IO、報告、工程聚合與最終交付 | 整合、固定合約、實際執行與保存 | 規格設計中，尚未擬合新關聯 |
| association_sources | tools/motion_time_association_sources.py、對應tests、sources/ | 固定seal鏈、fresh cells、capture配對、scenario長表、來源前後hash | 先read-only盤點，SPEC固定後實作 |
| association_models | tools/motion_time_association_models.py、對應tests、models/ | 獨立候選集合、FE/CR1估計、固定家族及effect-only敏感度 | 先接口/SPEC，驗收鑑別後實作 |
| association_verify | tools/motion_time_association_validate.py、對應tests、validation/ | 已知答案、scratch reference鑑別、statsmodels oracle與封存後驗證 | 不分享scratch reference給implementer |

各agent只改自己範圍；其他檔案須先通知主控。跨單元契約由root記錄於SPEC/config/DECISIONS，不靠聊天中的默契。不能將提案或測試未通過標為已完成。

每筆WORKLOG至少列UTC、狀態(PLANNED/RUNNING/PASS/FAIL/BLOCKED)、目的、命令、輸入版本、輸出路徑、檢查結果、限制及下一步。真實資料詳情只放private worklog；repo用泛用角色指代。失敗紀錄保留，不覆寫已seal階段。

## 交接後分工（2026-12-10T09:58:11Z，新root：Claude Code）

前root（Codex）於EXECUTION_LOG seq4後因token耗盡中止；原三個sub-agent隨該session結束，不再執行。reporting/子單元實際存在但原表未登記，本次補列。新分工記於EXECUTION_LOG seq5。

| 擁有者 | 檔案範圍 | 工作 | 目前閘門 |
|---|---|---|---|
| root（新） | 本表、HANDOFF、DECISIONS、WORKLOG_ROOT、EXECUTION_LOG（唯一writer） | 派工、整合、全測試、最終工程封存 | 等三單元完成後才產生工程封存 |
| （更新 2026-12-10T16:54:52Z） | 上列三單元及後續association_sources（修正）、association_verify（round_03）、association_baseline_guard（D016）均已完成 | 見EXECUTION_LOG seq6–11 | engineering_03 PASS；真實資料階段待使用者提供研究root |
| association_entry | tools/motion_time_association_run.py、_engineering.py、對應tests、entry/ | CLI入口（engineering/preflight/analyze/validate）、工程聚合、合成端到端smoke | RUNNING，純合成 |
| association_reporting | tools/motion_time_association_report.py（介面凍結）、對應test、reporting/ | 報告合成驗收、突變鑑別 | RUNNING，純合成 |
| association_io_records | tests/test_motion_time_association_io.py、io/；sources/與validation/ WORKLOG僅追加 | IO已知答案測試與突變；依檔案證據追記落後WORKLOG | RUNNING，不改production |
| （更新 2026-12-11T11:52Z） | association_validation_d018（sub-agent B）、io/models證據重做（sub-agent A） | D018事後修訂之validator規則與全部綁定證據重做 | 完成；engineering_05 PASS → validation_20261211_02 PASS（seq18–22） |
