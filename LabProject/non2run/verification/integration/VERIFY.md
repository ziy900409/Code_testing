# 可追溯驅動與合成整合 · 檢核

2026-12-01；起始 HEAD ce558a8；候選 2ec841e；先寫 [SPEC](SPEC.md)，再實作／執行；同一 agent，不宣稱獨立 agent 盲實作。
KB origin/main a5cb69a；judge=null／未建立，方法核可 NONE。既有科學單元未修改，未重跑舊證據產生器。

## 1. 結論

實作層：下列新合成／整合判準通過；檔案層：新證據 hash 另由 integration/guards.py 核對；方法層：未核可。[執行驗證 ../integration/CHECKS.json、REGRESSION.json]
真實 task adapter 尚未實作／驗收；本輪不能宣稱完整單試次、十二人、正式統計或舊結果數值重現。

## 2. 符號與來源

`window`：秒與原始半開 indices；`dindex`：精確名稱的分母原序索引；`mean`：明示層級 mean；`difference/limit`：同單位差與事前容差。
實際 API、shape、單位、定義及未決方法以本 SPEC 為準；固定候選來源見 ../computation_inventory/SOURCES.json。

## 3. 執行 trace（工具原文）

#### case `invented_two_rates_and_reversed_denominators`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [compose_trial:68](../../tools/reproduction_synthetic.py#L68)<br>`window = task_window(motion, config['start'], config['seconds'], config['trigger_index'], analog)` | `window` | <details><summary>先預測，再展開</summary>`{'motion_start_index': 2, 'stage_start_recording_1based': 3, 'motion_interval_s': [0.2, 0.6000000000000001], 'motion_slice': [2, 6], 'trigger_analog_relative_index': 1, 'trigger_time_s': 0.1, 'emg_...`</details> |
| 2 | [compose_trial:83](../../tools/reproduction_synthetic.py#L83)<br>`dindex = denominator['channels'].index(channel['name'])` | `dindex` | <details><summary>先預測，再展開</summary>1</details> |
| 3 | [compose_trial:90](../../tools/reproduction_synthetic.py#L90)<br>`slope = linear_slope(block_times, blocks['values'][:, 0])` | `slope` | 82.31 |
| 4 | [compose_trial:83](../../tools/reproduction_synthetic.py#L83)<br>`dindex = denominator['channels'].index(channel['name'])` | `dindex` | <details><summary>先預測，再展開</summary>0</details> |
| 5 | [compose_trial:90](../../tools/reproduction_synthetic.py#L90)<br>`slope = linear_slope(block_times, blocks['values'][:, 0])` | `slope` | 81.33 |

trace 只顯示新組裝／hierarchy／comparison 的選定行，舊函式原 trace 保留；合成 recipe 不是完整 task adapter。

## 4. 執行判準

| 欄位 | run | assertion | errors | skipped | exit |
|---|---:|---:|---:|---:|---:|
| 完整 repo | 109 | 0 | 0 | 1 | 0 |
| M0 repo 新模組 importers | 15 | 0 | 0 | 0 | 0 |
| M0 獨立 checks | 6 | 0 | 0 | 0 | 0 |

| mutation | repo 新 assertion | checks 新 assertion | repo/checks 新 errors | repo/checks exit |
|---|---:|---:|---|---|
| source_hash_ignored | 1 | 0 | 0 / 0 | 1 / 0 |
| duplicate_job_ignored | 1 | 0 | 0 / 0 | 1 / 0 |
| failure_promoted | 1 | 0 | 0 / 0 | 1 / 0 |
| archive_members_ignored | 1 | 0 | 0 / 0 | 1 / 0 |
| cross_owner_allowed | 1 | 1 | 0 / 0 | 1 / 1 |
| filter_parameter_not_forwarded | 0 | 1 | 0 / 0 | 0 / 1 |
| trigger_offset_omitted | 1 | 1 | 0 / 0 | 1 / 1 |
| positional_denominator | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds 按 test ID 扣除；errors／crash 不算 kill。repo 欄為所有匯入新模組的 test_reproduction.py；完整 repo 另列，沒有重跑舊 mutation 產生器。
cutoff 傳遞 mutation 只有獨立 BA oracle 揭露，repo 欄缺口如實保留；其餘兩欄覆蓋詳 CHECKS。

```json
{
  "checks.KnownAnswers.test_composed_filter_and_exact_denominator_oracle": {
    "max_ba_oracle_percent_error": 2.842170943040401e-14,
    "denominator_indices": [
      1,
      0
    ]
  },
  "checks.KnownAnswers.test_cross_person_and_cutoff_contract": {
    "synthetic_cutoff_max_difference": 0.29576837991976346,
    "cross_owner_rejected": true
  },
  "checks.KnownAnswers.test_raw_peak_indices_and_half_open_seconds": {
    "motion_start_index": 2,
    "emg_window_s": [
      0.1,
      0.5
    ],
    "raw_slices": [
      [
        5,
        45
      ],
      [
        4,
        36
      ]
    ]
  },
  "checks.KnownAnswers.test_spatial_known_answers": {
    "ellipse_area": 25.090853326670484,
    "finger_degrees": 90,
    "virtual_marker": [
      [
        2.0,
        4.0,
        6.0
      ]
    ]
  }
}
```

## 5. 方法與 impact

| 項 | 決策／替代方案 | 量測 | 概念／judge | 方法判定 |
|---|---|---|---|---|
| M1 ⏰ | 合成 recipe、等權層級、exact-key／容差只作診斷；正式來源／窗／MVC／統計與配對仍缺 | 下方 IMPACT | READINESS／KB-WRITES：未取得 | 暫定，未代填研究者核可 |
| M2 | 嚴格來源／缺失／重複拒絕，替代靜默排除／補值不獲授權 | 拒絕分支及 mutation | 輸入完整性／未取得 | 工程保守拒絕非科學方法核可 |

```json
{
  "assumptions": "All data and method values are invented, not study observations.",
  "cutoff_changed_max_absolute_difference": 0.29576837991976346,
  "baseline_mean": 34.40494825942104,
  "reversed_name_assignment_mean": 13.761979303768417,
  "method_approval": "NONE",
  "real_results": false
}
```

## 6. 具體未決與限制

[READINESS](../../READINESS.md) 列來源名冊、正式窗／missing／延遲／重取樣、MVC／通道／校正、峰／頻譜／ellipse 與方法判定缺件。
aggregation：沒有正式統計方法與納入集合，未實作檢定，因此沒有統計量／效果量／CI 可驗；後續先補獨立 SPEC 與 oracle，不能將此介面通過稱正式統計已驗。
comparison：沒有認證真實 pairs／容差，舊公式與 cache 只引用既有檔案診斷；不推論任一版本正確或差異因果。
integration：合成空間圖與逐步值已存；實際 raw C3D／CSV task adapters、角微分與全部正式輸出／圖的端到端驗收仍未完成。

## 7. 導航與研究者判定

[新 tests](../../tests/test_reproduction.py) · [獨立 checks](../integration/checks.py) · [執行數字](../integration/CHECKS.json) · [學習需求](../kb-drafts/KB-WRITES.md)

| 判定 | 研究者填寫 |
|---|---|
| M1／M2 | 待研究者，不代填 |
