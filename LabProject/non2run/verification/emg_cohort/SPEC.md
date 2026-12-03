# 十二人原始 EMG 一致探索 · 事前規格

本輪授權來自研究者完整任務；方法判定維持 provisional，實作通過不替研究者簽核。
驗證根沿用 verification；KB 的 EMG/MVC judge 尚未建立，學習需求留本單元。

## 輸入、時間與來源

從已封存來源查核的完整路徑與 hash 取十二人全部任務，不讀成績決定納入。
C3D 僅支援 Intel 浮點格式，逐幀 memory map；analog=(stored−OFFSET)×SCALE×GEN_SCALE，單位取 UNITS。
具名 Vicon 通道以精確名稱中的既有肌群 prefix 唯一解析，拒絕多個符合；一般 Sensor 不猜配。
CSV 按完整具名 EMG header 解析，使用其緊鄰且明示 X[s] 的各自時間欄。
CSV 電壓單位僅在同 stem HPF 的具名通道 Unit 證實時轉 µV，否則保留 stored_unit_unknown。
Vicon 共錄製時間軸確認；任務起點第一樣本沿用舊角度窗，標 task_origin_provisional。
Cortex S=(start−1)/fm、T=唯一歷史 trigger candidate/fa，EMG=[S−T,S−T+D)。
trigger 規則沿用 cortex_timing；參數／延遲／漂移未核可，不能稱硬體同步通過。
D=GridShot 150 s、其餘20 s。不得重扣 header first_frame、補時鐘、補零或縮短正式窗。
CSV 完整窗使用 timestamp_window 的原列支撐與 .05 sample 契約；不因失敗另選規則。

## 振幅、MVC 與 QC

每通道原 fs：二階 Butterworth [20/.802,450/.802] Hz SOS 雙向、odd pad15，不重取樣。
此頻帶來自現存 EMG_function；統一主分析不加儀器特有 notch，另保存歷史 notch 敏感度。
整流 a=abs(filtered)。主指標 RMS=sqrt(mean(filtered²))；次指標 mean(a)。單位同輸入。
完整分析窗濾波；保存去頭尾0.5秒 RMS 敏感度，主值仍用完整正式窗；無窗外訊號混入。
MVC 候選原始檔同法處理；以各通道全部有效連續記錄的最大完整0.5秒 RMS 為新參考。
CSV MVC 僅取從時間0起完整連續支撐，遇內部缺失整通道拒絕；不從零值推尾端。
新比值=100×task_RMS/raw_MVC_reference，名稱 raw_MVC_reference_ratio_percent；不是正式 %MVC。
正式 normalized 表只接已確認分母；本輪若無來源可核可則留空並明列原因。
非有限、全零、常數、無唯一通道、無完整時間支撐、fs不支援頻帶均拒絕，按通道保留理由。
零比例、最大最小值重複、最長常數run、峰值/RMS、異常振幅及比值>100僅flag；截幅無ADC rail證據僅疑似。
不以振幅或MVC高比值刪資料。訊號品質、同步可信度、正規化可信度分欄。

## 重複量測探索

每任務／肌群／條件先等權平均同一人的有效試次；每個B對比獨立配對、不強求完整四條件。
絕對振幅按儀器／單位分層；跨人主對比為 log2(condition_RMS/B_RMS)，避免跨儀器增益相加。
報 mean log2 ratio、t(n−1)95%CI、幾何比值及 paired dz，精確雙側 sign-flip p（人≤12）。
Bonferroni 固定4×8×3=96；另列儀器分層與leave-one-person範圍，不當確認性證據。
夾角重用已封存相同motion hash／start／duration的四標記三維角結果，無效角度只排除關聯。
每任務／肌群 log(RMS) ~ subject固定截距 + condition + theta_W；theta_W=theta−subject平均。
以受試者cluster sandwich CR1與t(G−1)區間；至少6人、滿秩且正residual df才估計。
subject截距吸收不隨試次改變的儀器／批次與個體間差異；無法分離儀器與受試者／批次。
另估未調條件、儀器分層及逐人留一；主斜率family固定32，Bonferroni；不把試次當受試者。
同期任務窗的探索關聯仍受同步限制；不做逐時間點耦合／時序因果、不分析成績。

## 驗收與輸出

已知答案：非零起始frame的半開窗、人工任務與trigger不同偏移、正弦RMS和線性倍率、MVC換單位不變。
獨立oracle：C3D生成檔與ezc3d的尺度／交錯、濾波頻率響應、配對手算、統計獨立套件。
M0與暫存副本突變：offset正負、整流均值誤當RMS、MVC比例漏×100、以staging值當0-based。
所有來源／科學數值／圖／真實錯誤只寫新研究stage；repo只有通用程式、規格與合成證據。
輸入前後hash不變、舊封存seal前後不變；新stage拒絕覆寫，run記版本／參數／環境與狀態。
學習需求：MVC有效收縮時段／分母、濾波與邊界、觸發延遲漂移、小群組統計；judge未取得，均暫定。

## 執行中補充決策與次要敏感度

研究者確認 Vicon 第一樣本就是任務起點；MVC沒有指定有效收縮時段，電極紀錄待補。
原始階段的Vicon起點provisional標籤由報告決策檔明示取代，數值窗不變。
另列每條件全部預期試次有效的集合敏感度、整流均值與新參考比值；不依結果選主分析。
事後振幅回查旗標為同人／任務／肌群log RMS偏離中位數>3.5×1.4826×MAD；不排除、不重估。
