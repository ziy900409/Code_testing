# 待建立的概念查核需求

本階段只讀取既有 KB 的本機 origin/main 說明，未取得以下概念的 judge 紀錄；未更新外部 KB，也不代填使用者理解。
使用者指定本次程式與文件集中於 non2run，故需求先留此處。

| 建議概念 | 為何需要 | 受影響決策 | 閱讀／事實定位 |
|---|---|---|---|
| sample-clock-frame-origin | 陣列位置、ezc3d header 與儀器影格標籤不同 | Cortex 分期基準 | 合成 writer／binary header 測試；分期表原始製作紀錄待提供 |
| event-synchronization-latency | 一個 offset 的代數映射不能證實硬體事件對應 | Vicon／Cortex 起始與延遲 | 儀器接線、錄製啟動與 trigger 操作紀錄待提供 |
| resampling-time-support | 改取樣率會改變網格與邊界 | EMG 目標頻率及邊緣策略 | 本環境 scipy.signal.resample_poly／resample 實際函式說明 |
| quaternion-angular-derivatives | 平滑與座標慣例會影響角微分 | 角速度／加速度方法 | 候選 EulerP2Angular 的樣條 s、Rot2LocalAngularEP 與 Rot2EulerP 的轉置行為 |
| emg-clock-missingness | 時間欄缺失不能等同訊號為零 | 分段／重建／排除策略 | 資料根目錄本階段 CSV 時鐘報告；原始 EMG 匯出設定待提供 |
