# 數值增量決策

獨立的合成尺度壓力測試揭露兩個計算順序差異：lstsq／pinv 的殘差捨入，以及 C／Fortran 記憶體排列的 BLAS 加總順序。
本輪新單元統一 row-major 設計矩陣與 SVD pinv；完整 CR1 covariance 仍按原容差核對。沒有更改估計對象、集合、校正家族或依研究結果放寬容差。
研究區首個 INCOMPLETE 分析階段與原工程 VERIFY 留存；新分析必須另建目錄，方法維持 PROVISIONAL。
舊 fit_within、cluster_covariance 及舊封存不改；本輪結果改由新單元一致產生係數、covariance、區間、殘差與槓桿值。
驗收失敗或中斷的 numerical evidence_01 不列為接受證據；固定副本的新 M0／突變記錄另存 evidence_02。
