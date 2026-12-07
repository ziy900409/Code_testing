# OLS 求解數值增量 · 事前規格

首個研究階段的獨立完整 covariance 核對拒絕部分模型；原階段保留 INCOMPLETE，來源與結果不續寫。
已在不含研究資料的固定合成 fixture 重現：僅將 Score 乘1000或100000，lstsq 與 statsmodels pinv 的殘差捨入差異會使完整 CR1 covariance 超出原先固定容差；不能依結果放寬容差。

新增單元 svd_cluster_estimate(X,y,groups,family)：設計與 OLS／CR1／t(G−1) 定義不變，以 SVD Moore–Penrose inverse 求 beta；bread=P Pᵀ，score仍依受試者加總，再作原 CR1 校正。
沿舊 fit_within 作集合及可估性檢查；本輪 wrapper 的估計、covariance、區間與殘差改由新單元一致產生，不修改舊函式或封存。

| 驗收 | 固定判準 |
|---|---|
| 已知斜率、純人間反例 | 沿既有合成案例 |
| Score乘1／1000／100000 | 係數及covariance逐項與獨立statsmodels相符 |
| 容差 | 係數rtol=atol=1e−9；covariance rtol=1e−9、atol=1e−8；不變更 |
| 突變 | 回退lstsq殘差、移除CR1校正、移除受試者加總，各以受控assertion揭露 |
| 追蹤 | P、beta、residual、scores、covariance；只用合成輸入 |

此為同一估計式的數值實作修復；方法層仍 PROVISIONAL。舊工程證據保留，增量另存。
