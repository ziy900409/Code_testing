# 成績—動作分析規格

設定固定於 [analysis_config.json](analysis_config.json)，在新關聯前建立；依 [執行計畫](../../PERFORMANCE_MOTION_EXECUTION_PLAN.md) §6。

| 單元 | 介面／定義 | 已知答案／oracle |
|---|---|---|
| 有效集合 | 每端點×指標各自取有限值；每人至少兩筆、B 與至少一非 B；重新置中 | 單端點缺失不裁減其他集合；手列集合 |
| 人內模型 | 重用 fit_within；個人 FE、條件調整、CR1、t(G−1) | 獨立 statsmodels OLS cluster covariance，係數 1e−9、covariance 1e−8 |
| 可估門檻 | 六人、滿秩、正 df、VIF<20、scaled condition number<1e8、調整後 x/y 變異 | 已知斜率、純人間關聯、條件解釋全部 y |
| 固定家族 | A1=6、A2=8、B1=9、B2=12、B3=18 | 不可估亦不縮家族 |
| 敏感度 | 未調條件、同集合條件均值、逐人移除、兩儀器分層 | 不依 p 挑版本；分層門檻相同 |

Score 原單位、accuracy 百分點、hittcount 計數差；heading 每 1/10 mm²、角度 SD 每 1 度。mr_angle_mean 只描述。
重用角度摘要以獨立 BA filtfilt／cross-dot atan2 核對；沿既驗角度 oracle 的 atol=1e−6度、rtol=1e−9，非依本輪結果放寬。heading SVD／BA oracle 採 rtol=atol=1e−9。
成績全集、動作全集及共同集合分列。條件粒度成績先聚合相同有效動作，不能複製至試次；混合粒度拒絕。
診斷保存原值／缺失／條件筆數／rank／df／VIF、partial x/y、殘差／QQ／leverage、端點邊界及擬合越界。
未確認時間順序，不新增順序調整模型。noninferiority_margin=null 時只輸出 NOT_ASSESSED_NO_MARGIN。

## 方法決策紀錄

研究者執行計畫授權沿既定公式及門檻實作。濾波適用性、heading 的生理意義、小群聚推論及缺失偏差均保持 PROVISIONAL；實作驗收不提升 status.judge。
學習需求留本單元：yaw 與完整 3D 姿態差別、時間 SD 與試次 SD 差別、群聚 CR1 近似、不劣性 margin 的獨立依據。未讀取或寫入其他專案 KB。
