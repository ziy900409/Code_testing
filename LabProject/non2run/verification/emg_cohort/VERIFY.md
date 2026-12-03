# 原始EMG組裝 · 合成驗收

基線 6b2c217177c5cbc031201e0b5765e8102bf5279c；本輪程式尚未提交，精確原始碼hash另存研究stage。
範圍為新組裝的區段／同步、C3D、振幅／新參考算術與人內模型；不宣稱正式MVC或硬體同步已驗證。
KB origin/main 的 EMG/MVC judge未建立；不代填方法核可。

## 實作層

下表由 CHECKS.json 產生；M0為未突變scratch副本，錯誤副本與同一組repo測試在scratch執行。
assertion failures與errors／退出碼分欄；crash不算成功殺死突變。
首次合成寫入器將offset重設零的驗收缺口已修補：測試直接在合成檔注入非零offset，再用ezc3d作oracle。

|case|tests|exit|assertion failures|errors|accepted|
|---|---:|---:|---:|---:|---|
|M0|6|0|0|0|True|
|stage_one_based|6|1|1|0|True|
|trigger_sign|6|1|1|0|True|
|c3d_offset_sign|6|1|1|0|True|
|rectified_mean_as_rms|6|1|1|0|True|
|mvc_missing_percent|6|1|1|0|True|

已知答案與獨立判準見 tests/test_emg_cohort.py；區段為手算秒數與原時間mask、正弦尺度以freqz響應、新參考以平台手算、模型以已知指數生成斜率。
額外既有時鐘與Cortex單元測試結果以當次執行為準；未重跑舊證據產生器。
真實資料另在研究stage執行ezc3d／BA濾波與來源hash獨立核對，不能將其科學數值搬入repo。

## 合成影響範圍

假設與數值由本腳本生成，非實測資料；notch與邊界／整流端點影響見 IMPACT.json。
```json
{
  "assumption": "Synthetic stationary mixture: amplitude 1 at 50 Hz plus .25 at 100 Hz, 10 seconds, 2000 Hz",
  "main_rms": 0.702429396076995,
  "historic_notch_rms": 0.03254373574559419,
  "edge_trim_rms": 0.7024270077240129,
  "notch_div_main": 0.046330258852132364,
  "rectified_mean_div_rms": 0.8695680428186214,
  "fixed_denominator_B_ratio_invariance": 2.0
}
```

## 方法層

|決策|替代／影響證據|依賴概念與judge|判定|
|---|---|---|---|
|原fs一致頻帶、全窗odd pad15、主分析不加notch|歷史notch／去頭尾／整流均值，合成IMPACT與研究stage敏感度|filter-edge-amplitude；未建立judge|暫定|
|任務start−1與trigger偏移|手算案例、原時間mask；延遲／漂移仍無來源|trigger-time-alignment；未建立judge|公式實作通過，硬體方法暫定|
|全有效MVC候選最大0.5秒RMS|單點峰值／不同有效時段；平台已知答案；人內固定分母抵消|mvc-denominator-provenance；未建立judge|暫定，不是正式%MVC|
|log振幅、人固定截距、條件調整與CR1/t|未調條件／儀器分層／逐人留一；生成斜率已知答案|small-cluster-inference；未建立judge|探索，非確認性|

學習需求沿用本專案verification/kb-drafts/KB-WRITES.md；需要MVC有效收縮、頻帶與邊界、觸發延遲漂移、小群組推論的judge，KB主線不由本輪改寫。
來源查核與研究者補充屬實驗事實，不能等同方法核可；貼點紀錄待補。

## 同步換算line trace

以下只含合成秒數；原技能render輸出原樣附入，不敘述未執行的中間值。

#### case `different_events`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `start_1based` | 101 |
| 2 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `motion_rate` | 100 |
| 3 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `trigger_index` | 400 |
| 4 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `analog_rate` | 2000 |
| 5 | task_emg_start:90<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>0.8</details> |

#### case `recording_zero`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `start_1based` | 1 |
| 2 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `motion_rate` | 100 |
| 3 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `trigger_index` | 0 |
| 4 | [task_emg_start:88](../../tools/emg_cohort.py#L88)<br>`def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):` | `analog_rate` | 2000 |
| 5 | task_emg_start:90<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>0</details> |
