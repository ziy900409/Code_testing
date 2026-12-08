# 個人條件反應 · 交接

本輪依研究者明確契約新增描述分析；原四任務與其他工程／研究封存保持不變，未 commit 或 push。
先讀 [SPEC](SPEC.md)、[VERIFY](VERIFY.md)。工具入口為 `tools/personal_condition_audit.py`、`personal_condition_run.py`、`personal_condition_validate.py`、`personal_condition_delivery.py`。

四任務各自、Score、heading_area／mr_angle_sd、B−I／DA／HS。每個組合各自使用共同有效且來源相符的錄製，先條件內試次等權平均，再求每人 B−C；摘要受試者等權。
保留可用試次主描述與兩條件完整達預期次數敏感度；不建立跨條件逐試次時間配對。sample SD 至少兩次，不提供個人差值 CI。
沒有新增相關檢定或回歸線；不把三對比當額外獨立受試者，不分類穩定受益者，不作因果或中介解釋，動作方向不預設優劣。

來源入口為唯一 PASS_FOUR_TASK_DELIVERY 的 references／固定 seal；再驗外部 PASS、numeric_reuse、preflight、原 cells／來源 hash 與已確認預期次數。不按日期挑版本；不取 M2 重建支線。
新交付從研究區 `run.json.status=PASS_PERSONAL_CONDITION_DELIVERY` 的階段找起，依 references.json 固定 report／validation seal；驗證須 PASS 且 report_seal_sha256 相符。
真實身分、來源路徑、數值、圖、報告、版本清單與重播命令只存研究根新階段。分析有繁中 HTML、24組 PNG／SVG、原值／來源、條件均值／SD／次數、各圖名單、納入／排除與方法限制。
來源稽核、分析、封存後獨立驗證、最終交付各自 seal；失敗階段保留 INCOMPLETE。沿 `.venv-analysis`，不安裝／更新依賴、不執行歷史 driver。

合成證據見 evidence_04/CHECKS.json、REGRESSION_FINAL.json、smoke_02/SMOKE.json、SPEC_REFERENCE.json、IMPACT.json、trace_synthetic.json。首輪錯誤證據保留，VERIFY 如實說明；errors 不算突變成功。
新增獨立 oracle 不呼叫正式聚合，重算來源／共同集合、statistics 均值／sample SD、差值、等權摘要、四象限及每圖名單。原始動作訊號的獨立驗證沿既有固定 seal 的外部 PASS，不冒稱本輪重新驗完整訊號演算法。
方法維持 PROVISIONAL，不代研究者提升 status.judge；學習需求留本專案。

一般可唯讀重跑 `checks.py` 或 `python -B -m unittest discover -s LabProject/non2run/tests -p test_personal_condition_response.py -v`。
`evidence.py`、`impact.py`、`smoke.py`、`write_verification.py` 及 trace 產生器須用新輸出；不要覆寫既有證據。重播前核對 frozen source_hashes 與版本，所有研究輸出目的地必須未存在。
