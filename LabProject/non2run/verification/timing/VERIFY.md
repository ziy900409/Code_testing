# 時間、取樣與同步 · 檢核

候選與環境：見 [ENVIRONMENT.json](ENVIRONMENT.json)。方法不授予研究者簽核。
規格在實作前建立，見 [SPEC.md](SPEC.md)。實作證據來自本目錄可重跑腳本與合成測試。

## 實作層（自動產生）

M0：23 項；失敗 0；錯誤 0；跳過 1。
Windows 符號連結權限限制的跳過沿用盤點測試；不掩蓋其他失敗。
獨立判準：C3D writer + 二進位 header、逐樣本布林窗、解析定軸旋轉、Fourier 重取樣 oracle。
角旋轉範圍限平滑小角定軸、無 quaternion 符號轉換；不推廣為任意真實動作已驗證。

| 錯誤副本 | assertion 失敗 | 執行錯誤 | 結果 |
|---|---:|---:|---|
| last_frame_linspace | 2 | 0 | detected_assertion |
| fixed_180_hz | 2 | 0 | detected_assertion |
| fixed_ten_ratio | 1 | 0 | detected_assertion |
| ignore_event_offset | 1 | 0 | detected_assertion |
| include_right_endpoint | 2 | 0 | detected_assertion |
| allow_negative_slice | 1 | 0 | detected_assertion |
| resampling_wrong_clock | 1 | 0 | detected_assertion |
| resampling_lost_origin | 1 | 0 | detected_assertion |
| floating_stop_time | 1 | 0 | detected_assertion |

錯誤注入只改暫存程式副本，執行全部現有測試；M0 先通過，未將載入失敗當作驗收成功。
詳細失敗 test ID 與來源 hash 見 [CHECKS.json](CHECKS.json)。

## 符號表

| 變數 | 單位 | 意義 |
|---|---|---|
| first / last | ezc3d frame | header 的原始影格編號；與檔案 1-based 標籤分開 |
| i / count | sample | 陣列內 0-based 位置／樣本數 |
| rate / t0 | Hz / s | 時鐘頻率與第一個樣本的時間 |
| motion_event_s / emg_event_s | s | 同一事件在各時鐘的座標，須外部事實支持 |
| start / stop | s | 包左不包右區間 |

## 執行追蹤（工具原文）

#### case `exact_boundary`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [interval:63](../../tools/timing.py#L63)<br>`left = (start-axis.t0)*axis.rate` | `left` | 20 |
| 2 | [interval:64](../../tools/timing.py#L64)<br>`right = (stop-axis.t0)*axis.rate` | `right` | 50 |
| 3 | [interval:67](../../tools/timing.py#L67)<br>`lo, hi = _ceil_sample(left), _ceil_sample(right)` | `lo` | <details><summary>先預測，再展開</summary>20</details> |
| 4 | [interval:67](../../tools/timing.py#L67)<br>`lo, hi = _ceil_sample(left), _ceil_sample(right)` | `hi` | <details><summary>先預測，再展開</summary>50</details> |
| 5 | interval:70<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[20, 50]</details> |

#### case `between_samples`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [interval:63](../../tools/timing.py#L63)<br>`left = (start-axis.t0)*axis.rate` | `left` | 24.12 |
| 2 | [interval:64](../../tools/timing.py#L64)<br>`right = (stop-axis.t0)*axis.rate` | `right` | 61.08 |
| 3 | [interval:67](../../tools/timing.py#L67)<br>`lo, hi = _ceil_sample(left), _ceil_sample(right)` | `lo` | <details><summary>先預測，再展開</summary>25</details> |
| 4 | [interval:67](../../tools/timing.py#L67)<br>`lo, hi = _ceil_sample(left), _ceil_sample(right)` | `hi` | <details><summary>先預測，再展開</summary>62</details> |
| 5 | interval:70<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[25, 62]</details> |

#### case `recording_right_edge`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [interval:63](../../tools/timing.py#L63)<br>`left = (start-axis.t0)*axis.rate` | `left` | 160 |
| 2 | [interval:64](../../tools/timing.py#L64)<br>`right = (stop-axis.t0)*axis.rate` | `right` | 200 |
| 3 | [interval:67](../../tools/timing.py#L67)<br>`lo, hi = _ceil_sample(left), _ceil_sample(right)` | `lo` | <details><summary>先預測，再展開</summary>160</details> |
| 4 | [interval:67](../../tools/timing.py#L67)<br>`lo, hi = _ceil_sample(left), _ceil_sample(right)` | `hi` | <details><summary>先預測，再展開</summary>200</details> |
| 5 | interval:70<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>[160, 200]</details> |

## 方法項目與學習需求

| 決策 | 替代 | 實測影響／證據 | 依賴概念與 judge | 判定 |
|---|---|---|---|---|
| 分期編號基準 | relative / ezc3d / C3D label | IMPACT.json 的合成影格差；真實候選留資料根目錄 | 影格慣例；未記錄 | 暫定 |
| 事件與延遲 | 錄製原點／trigger／分期事件 | IMPACT.json 的已知偏移；真實事件未證明對應 | 同步錨點；未記錄 | 暫定 |
| 正式窗長 | 主指標與中頻率分開 | 本階段只執行明確診斷窗；未推定正式分析窗 | 方法時窗；未記錄 | 暫定 |
| 角微分 | header rate／已明確重取樣頻率 | 下列解析訊號影響；樣條 s 與座標慣例未驗證 | 角運動學；未記錄 | 暫定 |
| EMG 重取樣 | polyphase／歷史 Fourier | 合成正弦 oracle、脈衝與原點檢查；真實資料未重取樣 | 重取樣邊緣；未記錄 | 暫定 |
| CSV 缺失處理 | 排除／分段／重建 | 工具只報告及拒絕不合格時鐘，不替研究者選策略 | 時鐘缺失；未記錄 | 暫定 |

學習需求與閱讀定位見 [kb-drafts/KB-WRITES.md](kb-drafts/KB-WRITES.md)；KB 無對應 judge 紀錄，不修改外部 KB。

## 合成方法影響（腳本輸出）

```json
{
  "synthetic_angular_comparison": [
    {
      "motion_rate_hz": 100,
      "fixed_180_velocity_ratio": 1.8000000000000045,
      "fixed_180_acceleration_ratio": 3.2399999999999904,
      "analytic_velocity_max_error": 6.749297658974196e-05,
      "analytic_acceleration_max_error": 0.0003949630799024925
    },
    {
      "motion_rate_hz": 120,
      "fixed_180_velocity_ratio": 1.499999999999998,
      "fixed_180_acceleration_ratio": 2.250000000000001,
      "analytic_velocity_max_error": 7.436055659462704e-05,
      "analytic_acceleration_max_error": 0.000415461611046955
    },
    {
      "motion_rate_hz": 200,
      "fixed_180_velocity_ratio": 0.9000000000000005,
      "fixed_180_acceleration_ratio": 0.8100000000000134,
      "analytic_velocity_max_error": 8.903819444072703e-05,
      "analytic_acceleration_max_error": 0.000457864490648989
    }
  ],
  "synthetic_stage_interpretations": {
    "relative_index": 300,
    "ezc3d_frame": 50,
    "c3d_label": 49
  },
  "stage_one_sample_difference_s": 0.005,
  "bounds_example": {
    "motion_slice": [
      180,
      240
    ],
    "emg_slice": [
      1300,
      2300
    ],
    "offset_s": -0.85,
    "max_nearest_error_s": 0.00016666666666696983,
    "interval_convention": "[start, stop)",
    "physical_sync_verified": false
  },
  "assumptions": "Synthetic quadratic fixed-axis rotation; no quaternion sign transition. Not a validated range for real motion."
}
```

## 尚未覆蓋

MVC 肌群配對、峰值窗格、濾波、校正、quaternion 大角度與奇異點、統計、設備延遲／時鐘漂移。
歷史 read_c3d 與 EMG 路徑覆蓋有可執行缺陷證據；沒有直接改寫原函式或產出科學指標。

## 研究者判定

| 方法項目 | 研究者的判定與依據 |
|---|---|
| 待補 | |
