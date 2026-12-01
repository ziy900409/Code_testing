# 歷史定義重現與來源事實

2026-12-01；研究者在實作前明確選擇：
「沿用歷史定義重現：原濾波與橢圓面積、每人每條件試次等權平均、各任務重複量數 ANOVA 與 Bonferroni 比較；方法限制明列」。
研究者另確認 Vicon data 起始點即分析起點，十二個來源資料夾分別為不同受試者；原 canonical_id／directory_id／別名保持，不合併跨儀器身分。

因此允許以 `historical_definition_20s` 方法標籤實際重現數值及統計；不宣稱找到了當年執行版本、所有科學方法已通過 judge 或修復了硬體／EMG 時鐘。
LargeFlick／SmallFlick 各自在開始後20秒計算；Vicon relative start=0，Cortex start-1。不需要 EMG／MVC 輸入。
濾波重現採固定候選的二階 lowpass 10/.802 Hz、在截取任務窗後逐座標 sosfiltfilt；實際 fs 與來源 POINT:UNITS 記錄，不補零、dropna 或插值。
歷史 reported area_factor=5.99、圖形 radius_factor=2.45；兩者差異保持並分列圖幾何面積，不為吻合而調參。歷史 r 非真半軸比，不當正式次要檢定。
主統計變項為歷史橢圓面積；軸比只提供診斷，不新增一組推論家族。每人每條件先等權 mean，兩任務分開完整配對，沒有自動剔除失敗試次或缺條件的人。
rm_anova／Bonferroni 的實際鎖定環境版本、signature、預設 correction／effect size 與呼叫設定留在 run metadata；歷史套件版本未證實。
每任務六個條件兩兩比較各自為 Bonferroni family；兩任務的兩個 omnibus p 不宣稱已跨任務校正。CI 額外報告時標明 marginal 或 simultaneous，不把未校正CI冒稱同時CI。
若完整納入條件或來源集合仍有歧義，保存逐筆狀態／實際可算指標，正式統計拒絕而不猜配。以上為使用者授權的重現範圍，不代填 KB status.judge。
