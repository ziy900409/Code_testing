# 成績—動作特徵 · 續作交接

更新：2026-12-07（Europe/Amsterdam）。實際來源、身分、數值、圖、階段路徑及 seal 只存研究根，不複製至 repo。

## 已完成

- 依 [執行計畫](../../PERFORMANCE_MOTION_EXECUTION_PLAN.md) 完成 P0–P5：來源預檢、固定設定與單元規格、合成驗收、三條分析、獨立重算、報告與封存。
- LargeFlick／SmallTrack／GridShot 分開，沿全域身分與既驗 capture／GridShot 分期政策；重讀全部原成績 cells，重新驗來源 hash、唯一鍵、標記與完整任務窗。EMG 不作必要條件。
- 新 heading 介面支援 20／150 秒，不要求 plane／M4，整窗有效、不補值；20 秒與舊介面相容。M–R 平均／時間 SD 重用合格摘要，再以原始來源、BA filter／atan2 獨立核對。
- 每端點×指標各自建立人內集合、個人 FE／CR1／t(G−1)、固定家族與敏感度；B 對比使用各自全集、pair-specific 名單及受試者等權。逐試次成績與 sample SD 分列。
- 繁中 HTML、PNG／SVG、原值表、集合、診斷、敏感度、前後來源 hash、執行版本、工具／規格快照及重播命令均已交付。原資料、工作簿及舊封存不變。

## 驗收與數值增量

- 完整回歸共 265 項，1 項因環境跳過，其餘通過；見 [REGRESSION](numerics_01/REGRESSION.json)。
- 最終 M0 涵蓋 40 項相關測試；11 種突變都有 repo assertion 及受控 checks FAIL 證據。errors 與 assertion 分欄，crash 不計為 kill；見 [CHECKS](evidence_03/CHECKS.json) 與 [最新 VERIFY](VERIFY-20261207.md)。
- 首個真實分析因完整 covariance 的固定容差未通過，保留 INCOMPLETE。以純合成 Score 尺度壓力重現後，新增一致 SVD／row-major 求解；不放寬容差、不修改原估計式或舊函式。增量規格、trace、impact、M0／三種針對性突變見 [數值檢核](numerics_01/VERIFY.md)。
- 新分析在新階段從來源重算，未重用失敗階段數值；`prior_attempt.json` 保存前次全部檔案 hash，封存前重新核對。分析內及封存後兩次獨立核對均通過；具體執行證據留研究區。
- [GUARDS](GUARDS-DELIVERY.json) 保存 UTF-8、輸出純度、數值程式 hash、既有 tracked 科學程式未改與回歸檢查；本輪不 commit／push。

## 找回交付與重播

從本輪交付報告開始，讀 `run.json`、`FINAL_HASHES.json`、`preflight_reference.json`、`source_manifest.json` 及 `RUN.ps1`。來源預檢必須為 PASS_PERFORMANCE_MOTION_PREFLIGHT，分析為 PERFORMANCE_MOTION_EXPLORATORY_COMPLETE，不能把 INCOMPLETE 當成功上游。
封存後獨立驗證的 `run.json.status=PASS`，其 report／report_seal_sha256 必須固定指向交付報告。再查 checks、原來源、預檢引用及工具快照，不按日期或序號選版本；舊導航尚未列入不代表階段不存在。
沿 `.venv-analysis`，不安裝／更新依賴。一般回歸與新目錄重播見 [README](README.md)；勿重跑舊證據產生器、覆寫 SPEC／VERIFY 或封存。新增方法或來源另立增量及全新階段。

## 仍未決

方法層維持 PROVISIONAL，不代研究者提升 status.judge。Score 計分公式及實際起迄未確認，動作窗不當計分時長；accuracy 沒有開槍分母，不反推分母或計算每秒率。
SmallTrack／GridShot 缺擊殺數欄位；GridShot 為 NOT_ESTIMABLE_NO_REPEATS。noninferiority_margin=null，維持 NOT_ASSESSED_NO_MARGIN，不能用不顯著推論通過。
動作數值方向未預設優劣；跨試次 SD 只描述，小群組 CR1 是近似，儀器／個人／批次不能完全分離。工程驗收不表示已證明研究假設，也不是獨立研究重複。
