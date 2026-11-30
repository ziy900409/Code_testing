# Cortex 同步與逐通道時鐘 · 本次檢核

2026-11-30。實作依據：[SPEC.md](SPEC.md) 與研究者已確認的 [時間定義](../../CORTEX_TIMING_DECISIONS.md)。
原 `verification/timing` 的 trace、CHECKS 與方法暫定紀錄均保留，不能把舊通過結果改稱新定義通過。
KB 只讀本機 origin/main 的 AGENTS、STATUS、learner，未寫入／更新外部 KB；未取得本單元概念的 judge 紀錄，不授予方法簽核。

## 符號與驗收

| 變數 | 單位／索引 | 意義 |
|---|---|---|
| start / index | 錄製內 1-based / 0-based | index=start-1，與 header first 無關 |
| j / T | analog 相對索引／秒 | T=j/analog.rate，與 analog header first 無關 |
| S / D | 秒 | S=index/motion.rate；D 明確傳入，非正式窗 |
| ts / raw_row | 秒／CSV 資料列 0-based | 原始時間原值與原始列；實體行號 raw_row+2 |
| local.rate_hz | Hz | 原始連續支撐列端點估計；不替換觀測時間 |

實作判準是手算、布林區間、暴力最近樣本 oracle、原始 CSV token／C3D 重讀；頻率不同不列異常。[執行驗證 tests/test_cortex_timing.py]
原 interval 同一組輸入的 incremental trace 比對無差異；新 trace 不覆蓋舊 trace。[執行驗證 trace.py diff；trace_legacy_regression.json]
錯誤注入只改合成程式副本；M0 先過，每個 mutant 必須有 assertion 失敗；errors 另列，不能用純執行崩潰充作通過。
新增 Excel 鎖定檔枚舉回歸；這是來源鏈修正，未改分期／試次選擇。

## 方法層與影響

| 項目 | 依據／替代 | 實測影響 | 概念 judge／判定 |
|---|---|---|---|
| start 與零點 | 研究者本次直接確認；取代舊分期=EMG首有效時間 | IMPACT.json confirmed_definition 對照舊窗 | 實驗事實已確認；實作另經 checks 驗證 |
| trigger threshold / run length | 保留候選歷史規則；未改參數；敏感度只為假設掃描 | IMPACT.json trigger_parameter_sensitivity | 未取得；參數研究適用性暫定 |
| 基線 gate | abs(mean)>歷史門檻或候選在前51點起始即阻擋；不作偏移校正 | 合成異常基線與退化門檻 checks | 未取得；保守診斷暫定，不是正式偵測方法 |
| 多事件 | 無唯一候選就阻擋；不擇首筆 | 合成多脈衝 check／mutant | 未取得；生產選擇規則待決 |
| 局部格點容差 | 沿用 .05 sample；不為真實結果調整 | IMPACT.json clock_tolerance_sensitivity | 未取得；診斷容差暫定 |
| 量化／缺失 | 原時間字串的末位包絡；不插值、不重建、不排除 | 合成量化、原始缺失列 checks | 未取得；相容性不能證明硬體均勻 |
| 窗格／重取樣 | 明示診斷窗；目標頻率及科學方法保持原待決狀態 | 不執行真實重取樣／科學指標 | 正式主窗、中頻率窗等待研究者決策 |

本次真實試次僅本次局部範圍通過；全段時鐘仍有拒絕狀態，未據此判定硬體異常。
具名通道、來源、原始列界、fs、trigger 證據及數值僅存資料根目錄 `6.Reproducibility/timing_20261130_04/`。
`_03` 在來源雜湊階段遇 Excel 鎖定檔；INCOMPLETE 保留。`_04` 完整寫出並獨立重讀核對；Vicon 與 `_02` 回歸一致。
所有來源及舊 timing／audit 證據的 SHA-256、大小、mtime 前後一致；真實同步仍受暫定 detector 與未量測延遲／漂移限制。
未涵蓋 MVC、校正、濾波、角微分座標／樣條、峰值窗及統計；不聲稱完整單試次科學分析或完整研究完成。

## 學習需求與待決問題

| 概念（待建立） | 卡住的決策 | 閱讀／證據入口 |
|---|---|---|
| cortex-trigger-detection | 電位、極性、最短持續時間、多事件規則 | 固定候選 non3run_LargeFlick.py:732；資料根目錄 trigger 原始證據 |
| emg-export-clock-precision | 匯出量化與實際非均勻／時間缺失的區分 | 原匯出軟體時間欄規格、未降精度匯出；新 report 原始列 |
| task-analysis-windows | 各任務主窗與中頻率窗 | 研究者實驗／分析規格，待確認 |

## 自動產生的合成與錯誤注入結果

M0：執行 36 項；assertion 失敗 0；errors 0；跳過 1。

| 錯誤副本 | assertion 失敗 | errors | 結果 |
|---|---:|---:|---|
| last_frame_linspace | 2 | 0 | detected_assertion |
| fixed_180_hz | 2 | 0 | detected_assertion |
| fixed_ten_ratio | 1 | 0 | detected_assertion |
| ignore_event_offset | 1 | 0 | detected_assertion |
| include_right_endpoint | 5 | 0 | detected_assertion |
| allow_negative_slice | 1 | 0 | detected_assertion |
| resampling_wrong_clock | 1 | 0 | detected_assertion |
| resampling_lost_origin | 1 | 0 | detected_assertion |
| cortex_missing_start_minus_one | 5 | 0 | detected_assertion |
| cortex_double_subtract_header | 2 | 3 | detected_assertion |
| cortex_stage_as_emg_zero | 2 | 2 | detected_assertion |
| cortex_ignore_trigger | 3 | 0 | detected_assertion |
| cortex_shared_rate | 1 | 0 | detected_assertion |
| cortex_fixed_ratio | 1 | 0 | detected_assertion |
| cortex_compressed_dropna_rows | 2 | 0 | detected_assertion |
| cortex_compressed_rate | 1 | 0 | detected_assertion |
| cortex_include_stop | 4 | 0 | detected_assertion |
| cortex_first_of_multiple_triggers | 1 | 0 | detected_assertion |
| floating_stop_time | 1 | 0 | detected_assertion |

錯誤類型：19；全部被 assertion 揭露：True。
驗證期間來源穩定：True；原 timing 驗證與共用 timing.py 保持 ee0981f。
詳細 test ID 與來源 SHA-256：CHECKS.json；方法敏感度：IMPACT.json。
本次僅修復呈現編碼；不重寫原始 CHECKS、trace 或驗收結果。

## 自動產生的新定義追蹤

#### case `first_task_frame_nonzero_header`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [task_window:11](../../tools/cortex_timing.py#L11)<br>`index = integer(start) - 1` | `index` | <details><summary>先預測，再展開</summary>0</details> |
| 2 | [task_window:14](../../tools/cortex_timing.py#L14)<br>`j = integer(trigger_index)` | `j` | 1500 |
| 3 | [task_window:17](../../tools/cortex_timing.py#L17)<br>`s = index / motion.rate` | `s` | <details><summary>先預測，再展開</summary>0</details> |
| 4 | [task_window:18](../../tools/cortex_timing.py#L18)<br>`t = j / analog.rate` | `t` | <details><summary>先預測，再展開</summary>0.75</details> |
| 5 | [task_window:19](../../tools/cortex_timing.py#L19)<br>`bounds = interval(motion, s, s + seconds)` | `bounds` | [0, 20] |
| 6 | task_window:20<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`motion_start_index`: 0<br>`stage_start_recording_1based`: 1<br>`motion_interval_s`: [0, 0.2]<br>`motion_slice`: [0, 20]<br>`trigger_analog_relative_index`: 1500<br>`trigger_time_s`: 0.75<br>`emg_interval_s`: [-0.75, -0.55]<br>`offset_s`: -0.75<br>`stage_basis`: `recording_1based; independent of header first_frame`</details> |

#### case `distinct_task_and_trigger`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [task_window:11](../../tools/cortex_timing.py#L11)<br>`index = integer(start) - 1` | `index` | <details><summary>先預測，再展開</summary>200</details> |
| 2 | [task_window:14](../../tools/cortex_timing.py#L14)<br>`j = integer(trigger_index)` | `j` | 1500 |
| 3 | [task_window:17](../../tools/cortex_timing.py#L17)<br>`s = index / motion.rate` | `s` | <details><summary>先預測，再展開</summary>2</details> |
| 4 | [task_window:18](../../tools/cortex_timing.py#L18)<br>`t = j / analog.rate` | `t` | <details><summary>先預測，再展開</summary>0.75</details> |
| 5 | [task_window:19](../../tools/cortex_timing.py#L19)<br>`bounds = interval(motion, s, s + seconds)` | `bounds` | [200, 220] |
| 6 | task_window:20<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`motion_start_index`: 200<br>`stage_start_recording_1based`: 201<br>`motion_interval_s`: [2, 2.2]<br>`motion_slice`: [200, 220]<br>`trigger_analog_relative_index`: 1500<br>`trigger_time_s`: 0.75<br>`emg_interval_s`: [1.25, 1.45]<br>`offset_s`: -0.75<br>`stage_basis`: `recording_1based; independent of header first_frame`</details> |
