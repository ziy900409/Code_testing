# 四任務增量 · 實作檢核

## 結論

實作層：合成驗收 PASS；方法層維持 PROVISIONAL，沒有提升研究者 status.judge。
M0：41項、assertion=0、errors=0；完整回歸：270項、failures=0、errors=0、skip=1。
完整純合成報告：53組PNG/SVG；四任務面板與SmallFlick圖均檢查，字形／非空／連結通過。
首個smoke fixture漏寫CSV而被拒絕，保留失敗紀錄；report_smoke_02為通過證據。沒有以errors當kill。

## 符號與單元

|符號|變數|形狀／單位|意義|
|---|---|---|---|
|M2(t)|raw[:,1]|n×3、來源長度單位|滑鼠標記，與中指標記分開|
|invalid(t)|mask|n布林|只對M2缺失幀重建|
|[lo,hi)|raw_indices|原樣本半開範圍|start−1起完整任務窗|
|RMS|rigidity_rms_mm|mm|有效幀重建與原觀測差|
|m|family|固定整數|8／12／12／18／24，不因不可估縮小|

## 追蹤

舊相同合成輸入：

```text
無差異（rtol=1e-09, atol=1e-12；共比對 54 筆）
```

新M2組裝執行追蹤見 [TRACE](TRACE.md) 與 trace_synthetic.json；不是人工敘述的數字。

## 已執行checks及突變

```text
PASS families_models_smallflick_hits families=8/12/12/18/24; hit_sample_sd=10; statsmodels_CR1
PASS M2_Horn_and_truth Horn_max_error=2.1316282072803006e-14
PASS validity_gates anchors/finger/99-valid rejected
PASS four_panel_layout visible_task_panels=4
PASS source_contract all four source universes; canonical numeric-string trial identity
```

|突變|repo assertions|repo errors|checks FAIL|checks errors|assertion攔截|
|---|---:|---:|---:|---:|---|
|M0|0|0|0|0|False|
|omit_SmallFlick_source|1|0|1|0|True|
|old_A1_family|2|0|1|0|True|
|old_B3_family|1|0|1|0|True|
|SmallFlick_hits_missing|1|0|1|0|True|
|three_task_panels|1|0|1|0|True|
|ignore_M4_residual|1|0|1|0|True|
|fill_finger|1|0|1|0|True|
|allow_99_valid|1|0|1|0|True|
|M2_zero_fill|1|0|1|0|True|
|gap_offset_lost|1|0|0|0|True|
|strict_prior_trial_type|1|0|1|0|True|
|wrong_repeat_ddof|3|0|1|0|True|
|omit_CR1|3|0|1|0|True|

原始exit／assertion／errors分欄見 [CHECKS](evidence_01/CHECKS.json)。來源契約的checks與repo共用純合成fixture，不能冒稱兩份獨立來源oracle；剛體Horn、statsmodels、paired t與手算SD／範圍為獨立數值判準。
範圍offset突變由非零來源起點的repo測試攔截；checks的零起點不具該鑑別力，照實列出。

## 方法項與影響

|決策|替代|實測影響|依賴概念|status.judge|判定|
|---|---|---|---|---|---|
|四任務固定家族|原三任務家族|IMPACT.json families|多重比較|未提升|暫定|
|主分析不補值|SmallFlick M2重建|IMPACT.json primary_occluded_window_accepted／reconstructed_area|缺失／剛體|未提升|暫定|
|沿既驗100有效幀與錨點門檻|99幀／放過無效錨點|CHECKS對應突變|有效性與可識別性|未提升|暫定|
|sample SD ddof=1|ddof=0|IMPACT.json sample_sd／mistaken_ddof0|重複試次變異|未提升|暫定|

IMPACT為假設的合成軌跡，不是同批研究資料極值或生理門檻。既有FE／CR1／SVD、濾波與角度kernel沒有改方法。
學習需求：yaw不等於完整3D、剛性品質與遮擋偏差、小群聚CR1、不劣性margin須有外部依據；只留本專案。
真實資料核對及seal另存研究根；本文件不保存真實身分、來源路徑或研究數值。

## 研究者判定

|項目|研究者判定|
|---|---|
|方法適用性| |
|原穩定／靈活研究假設| |
