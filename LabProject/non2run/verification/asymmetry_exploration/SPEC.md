# 四任務 M–R／表現／EMG 探索規格

本輪為延續既有資料的探索，不稱預先註冊或獨立重複研究。
研究者指定 M2−M1 與 R2−R1 四點三維角、十二人、四任務及 All_Score。
只重用已驗證 finger_mr_angle 與 finger_angle_statistics，不執行歷史 driver。
驗證根沿用 verification；方法 judge 沿用既有未決狀態，不自行提升。

## 配對與計算

身分只沿用既有正式 SmallFlick 配對中的 score_subject→canonical 對照，不從數字推測。
其餘任務用同一對照＋task＋condition＋capture_trial 精確配對；重複與歧義拒絕。
Vicon 用第一樣本；Cortex 用唯一分期 start−1，保留 capture／staging 差異，不靜默重標。
研究者本輪確認 GridShot 為150秒、SmallTrack 為20秒；LargeFlick／SmallFlick沿用20秒。
MR 四標記逐來源重新驗有效性；任何缺失或零向量拒絕，不補值。
新增可變窗組裝：只擴充窗長，二階 Butterworth 10/.802Hz、odd pad9、時間均值／SD不變。
以20／150秒合成已知角、邊界、第四點變動及旋轉不變性驗收；20秒須逐array等同既有MR函式。
每筆原始角度另以 BA filtfilt＋scalar atan2 核對；來源 hash／cell／原索引保留。
公式只保留原公式與 cache 證據；不默認 cache 可代替原始數值。
每格等權平均完全相同有效角度–Score試次；每人四產品完整才納入。
其他端點採自身完整四產品集合，同時列出 n 與試次集合，不能冒充同一分析樣本。

## 統計與解讀

各任務獨立估計 mean angle→Score：既有 REML/BFGS 隨機截距、人內／人間分解。
產品調整為預先指定敏感度；小群組 normal Wald CI 限制保留，不因p值換方法。
四任務 Score 人內斜率為固定 Bonferroni×4 family；未執行任務不縮小family。
accuracy四項＋hitcount兩項為次要 family×6；調整模型僅敏感度。
時間SD只作描述，避免把條件差異與試次內動態變異混為一談。
逐人留一敏感度只報斜率穩定程度，不據此排除個人。
報告原始值、CI、p與校正p、失敗／未執行及納入缺失；不推論因果。

## EMG 範圍

先唯讀盤點 iMVC_cal／MedFreq／iMVCslope 的欄位與來源可追溯性。
研究者本輪同意先探索可追溯舊表指標，明列處理與同步限制。
原始EMG正式RMS／%MVC仍需通道貼點、同步、處理與有效MVC來源，不用存檔可讀性替代。
逐試次須以唯一motion來源檔與key連接；只能稱舊表指標，不聲稱已重算或生理機制。
四個無版本尾碼All_<task>.xlsx為固定主來源；不混平均_ed表、不按結果選版本。
固定抽取iMVC_cal的mean/max/min、MedFreq與iMVCslope，共8肌群×5指標×4任務。
所有來源身份以完整檔名在選定motion全集唯一解析；交叉核對任務／mouse／trial，矛盾拒絕。
原始值／公式／cache留存；非有限或公式值拒絕；負振幅與絕對值>1e12只flag、不按結果刪值。
每一肌群指標另取完整四條件、至少三人。角度／EMG／表現皆平均同一有效試次集合。
模型A：EMG ~ theta_W+theta_B+產品+(1|subject)，EMG以該集合cell SD標準化。
模型B：Score ~ theta_W+theta_B+產品+(1|subject)；模型C另加EMG_W、EMG_B。
均用既有REML/BFGS與normal Wald，記收斂／資訊矩陣；新增joint模型以獨立block GLS/profile REML核對。
角度→EMG與joint EMG_W各為固定160個比較family，不因缺件／失敗縮小。
只報B、C角度係數與差，不用REML似然跨fixed effects比較，不報未驗中介比例或因果路徑。
EMG加入前後模型須使用同一完整子樣本；係數減少不能單獨證明中介。

## 驗收與資料隔離

合成測試涵蓋四任務別名、重複／未配對、分期衝突、非數值／公式與缺端點、等權集合。
已驗角度與統計單元不重跑舊證據產生器。新增組裝有原來源獨立逐試次檢查及舊SmallFlick結果比對。
所有真實數字／識別／來源／圖／例外只存研究區唯一新目錄；repo只含通用程式與合成測試。
舊封存不改；輸入前後hash不變、選用舊封存前後seal不變；新階段另存manifest。
