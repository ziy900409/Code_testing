# 動作時間—成績來源 · 設計中提案

本檔是通用來源契約提案，尚非執行核准；待上層 SPEC 固定後才實作。舊來源、設定、封存與驗收不變。

## 擬定介面

`source_preflight(root, config, progress=...) -> manifest`；`verify_unchanged(root, manifest)`；`scenario_rows(manifest)` 或 manifest 內的 scenario 表，由上層決定。

manifest 建議欄位：`references`、`inputs_before`、`source_revisions`、`recordings`、`scores`、`score_cells`、`staging_cells`、`identity_mapping`、`pairs`、`endpoint_audit`、`score_key_audit`、`motion_key_audit`、`pair_failures`、`unmatched_motion`、`scenario_rows`、`scenario_coverage`。

錄製主鍵為 `job_id`；配對鍵為 subject×task×condition×capture_trial；系統沿全域身分，不可跨儀器併人。capture 僅供配對，不是時序。

## 來源路徑契約

顯式 final 入口與 seal → final 的 delivery/workflow → primary/secondary 與各自 PASS validator → primary 的 references 與 audit → 四任務 performance 報告／原 cells／既驗 matching。只沿 references 或 reuse 明示的 path+seal；拒絕消費範圍內的歧義角色、錯誤 status、seal、validator report pointer 或失敗 checks。不同上游可合法共用 validation 角色名稱，不能全域轉 dict 覆蓋；須由特定 report path/seal 配 validator pointer。

動作母集合只取既驗 motion-time recordings；不以 heading、角度、手指、M4 或成績有效性裁母集合。重驗動作來源 bytes，但不解析、重濾 C3D，不執行 M2。舊 source_preflight 混有這些運算，因此不可直接呼叫。

## fresh cells 與配對

沿既驗 sheet_rows/fields、canonical_task/numeric_cell/positive_trial 與 pair_staging_scores 的 capture 政策。重讀 workbook cells/value/type/cache/location，與既驗 cells 全量相同；staging 同樣重讀。原 hash 不符時，只有既有明定「成績 workbook bytes 改變但全部 cells 完全一致」例外可記錄保留，其餘拒絕。

每一端點獨立保留 VALID／MISSING_OR_NONNUMERIC／NOT_AVAILABLE_COLUMN／INVALID_PERCENT_RANGE／INVALID_NONNEGATIVE_INTEGER；兩個沒有 hittcount 欄的任務保留 not_available。不得倒推擊殺數、計分時長或每秒速率。

重複鍵全部隔離；配對 fingerprint 核對既驗 job_id、subject、canonical score_trial、sheet、excel_row。原 Score 數字只在私有研究階段。

呈現增量會向 source_manifest.references 附加數值來源／驗證引用，因此與原 preflight 比較應限定不變的 cells、mapping、scores、jobs、pair/key/endpoint audit 欄，不能要求整份 manifest 一樣。Cortex GridShot 的 capture 配對實際沿唯一正式 staging trial；由既驗 helper 管理。

## scenario 長表提案

每列一個 recording×scenario；欄位 `job_id, subject, task, condition, system, scenario_id, module, threshold_mm_s, minimum_move_s, merge_low_gap_s, marker_subset, filter_id, low_speed_fraction, moving_speed_median, low_speed_fraction_status, moving_speed_median_status, reason, source_role, source_file, source_row`。保留來源原 row，數值只讀 sealed JSON，不重算。

baseline、rule_grid、marker_sensitivity、filter_sensitivity 分開列；沒有跨 module 全因子展開。grid 的 baseline 重疊保留為 grid 場景，不合併假造獨立資料。原不可估錄製與 module 原缺列須展開成明確 placeholder（不是數值 0），原 reason 不丟失。

## 待上層固定

- 介面名稱、manifest 實際欄位、flat/embedded score 與 scenario id 格式。
- scenario 宇宙與缺列何時屬合法原不可估、何時是來源損毀；原不可估與無 moving interval 的原因分開。
- fresh score hash 例外是否沿用，以及哪些既驗 report/cells/pairs 必須交叉核對。
- 原母集合與各來源錄製 metadata 必須相等的欄位清單、status/domain 限制。
- 合成 checks／獨立 scratch oracle／突變的提供者與實作前 gate。

## 驗收提案

已知答案使用合成 sealed reference graph、兩個試次與 missing/duplicate score keys；手算配對與 placeholder。突變至少涵蓋 seal、validator pointer、False checks、重複角色、identity/capture/row pointer、cell cache/type、原母集合刪列、原不可估填零、module baseline 偷換。未執行之前不宣稱 PASS。
