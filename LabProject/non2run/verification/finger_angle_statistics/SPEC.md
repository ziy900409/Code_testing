# I–M 與 SmallFlick · 獨立統計事前規格

2026-12-02；在本輪真實角度、角度–分數圖與模型計算之前固定。基線 eb0f80e。
研究者明示主問題與模型結構；以下估計／CI／診斷為本輪事前實作選擇，非研究者已具 judge 簽核。

## 輸入、集合及 estimand

逐試次 mean angle（主要）、時間SD（描述性次要）、Score、accuracy、hitcount，均須來自同一完整已配對試次。
`aggregate_pairs(rows, expected)`：驗唯一試次key與expected全集；缺失／失敗逐筆報告。每個有效subject×condition需有同一有效配對集合，雙方試次等權平均；不複製條件分數。
依研究者「相同有效配對試次」指示：每人每條件至少1個有效配對，角度與Score等權平均完全相同集合；缺Score或四標記無效者整試次明列拒絕，不補值；accuracy/hitcount缺值僅阻擋自身endpoint。
本缺失規則於來源預檢發現缺值後、任何真實角度/關聯/模型之前明列（非事前未知缺值的宣稱）；保留原選定全集與各拒絕理由/數量，不按結果選擇。
主要模型限四條件都有有效配對之受試者；缺一條件則該人主推論排除並明列，不以條件或試次當新人；至少3人，否則BLOCKED。實際集合與原選定集合分開。
四條件 I,B,HS,DA；訊號樣本與試次皆不當獨立受試者。theta_bar_i=四條件平均，theta_W_ic=theta_ic−theta_bar_i，theta_B_i=theta_bar_i−全體個人平均。

## 主模型與敏感度（事前固定）

`fit_association(table, outcome, adjusted=False)`：Score ~ 1 + theta_W + theta_B + (1|subject)。連續Gaussian模型；斜率單位 Score/degree。
statsmodels MixedLM，REML，隨機截距、無隨機斜率；單一 optimizer bfgs，maxiter=2000、gtol=1e−8；不依結果換optimizer／模型。
95% CI 固定雙側 normal Wald：beta ± norm.ppf(.975)×SE，雙側normal p；小群組樣本的漸近CI可能偏窄，無Kenward–Roger/Satterthwaite，限制明列。
識別檢查：每人四條件、至少三人、全rank設計矩陣；人內變異>數值精度；人間無變異時明示不可辨識，不刪 theta_B 重新擬合。
非收斂、非有限或非正定固定係數協方差／Hessian、奇異資訊矩陣為 FAILED；保留warnings、optimizer狀態、variance比率、gradient與條件數。不靜默換OLS。
隨機截距variance/殘差variance≤1e−8標 BOUNDARY（實際估計保留），警示不能穩健解讀；報告模型是否有效，不能因顯著性改規則。
主要報 beta_W、每增加1度分數差、95% CI、beta_B（不同estimand）、實際人/條件/試次key。
固定敏感度：另加產品條件三個dummy；theta_W經條件調整後是額外關聯，與未調整條件總關聯分列。
診斷：conditional residual vs fitted、QQ、每人/條件殘差摘要、Shapiro僅描述、固定設計condition number、subject intercept variance、每人內角度範圍；不據診斷刪高值或更換檢定。

## 次要與多重比較（固定 family）

角度條件差異：rm-ANOVA（沿用已驗 correction auto），六對paired t，兩側Bonferroni×6；六個simultaneous95%CI，mean difference與dz。
主要Score的 beta_W 單一假設，未與敏感度或次要混合；敏感度僅檢穩健性，不當第二次主要成功機會。
次要關聯family固定3項：angle→accuracy、angle→hitcount、angle→封存heading面積，均同一人內/間模型、REML/BFGS/Wald；三個beta_W p Bonferroni×3，另報98.3333%同時CI。
無法執行的endpoint仍保留family大小3，不縮減；beta_B只作分層描述。SD不新增推論，無最大角/投影角/最佳切點。
accuracy/hitcount若為Score構成成分或公式未明，只稱表現拆解、不能當獨立佐證；工作簿Score公式及演算法可取得性分開列。
heading 相同有效試次先各自等權平均，保留其滑鼠M2補值政策和原資料hash，不重算／重選heading。
EMG通道、貼點、同步、前處理及MVC未證實不產正式%MVC；品質gate及可用介面獨立完成，EMG不阻擋角度–分數。

## 實作驗收與方法項

`decompose(table)`、`aggregate_pairs`、`fit_association`、`secondary_conditions` 各以合成已知答案驗收。
手算3人×4條件、相同集合等權平均、打亂列不變；純人間關聯但人內零與正人內斜率例。
獨立 oracle：平衡隨機截距設計中，人內斜率=去個人平均後OLS；固定rho的block GLS、獨立SciPy一維REML profile likelihood、Schur complement information/Wald CI與statsmodels比較。
主要/調整條件設計皆驗證；來源漏配、重複key、rank deficient與不收斂明確失敗。
暫存參考驗數值判準並mutation；正式M0後兩欄repo/checks assertion、errors、退出碼，扣M0 reds，crash不算kill。
合成trace及impact含 pooled vs 人內、等權 vs trial混用、調整條件前後；真實統計及圖只在研究根目錄。

| 項 | 決策 | 替代 | impact | 概念／judge | 判定 |
|---|---|---|---|---|---|
| S1 ⏰ | 分解人內/間＋隨機截距 | pooled regression | 合成 impact | repeated-measures-association／未建立 | 暫定；依研究者主問題 |
| S2 ⏰ | REML/normal Wald | bootstrap/小樣本校正 | CI寬度及profile oracle | mixed-model-small-sample-inference／未建立 | 暫定；小樣本限制 |
| S3 ⏰ | 不調整/調整產品分列 | 只呈最顯著者 | 合成 impact | confounding-vs-conditioning／未建立 | 暫定；非因果 |

來源：本機已鎖定statsmodels源碼與官方 MixedLM.fit/conf_int 文件（已讀）；無依賴更新。研究者方法判定留白。
