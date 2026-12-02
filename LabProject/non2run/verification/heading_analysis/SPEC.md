# 手指在滑鼠上的位移（heading 面積）· 正式化分析規格

2026-12-01；基線 `538eb3a`。研究者決定（同日）：

1. 研究量＝「手指在滑鼠上的位移」：`(M2 − Finger)` 水平分量轉入滑鼠 heading 座標後的 20 秒 covariance 橢圓面積（定義見 `verification/mouse_frame_dispersion/SPEC.md`）。
2. SmallFlick 遮擋：主分析以剛體重建補 M2；敏感度分析＝可用試次平均、排除 Cortex:S10。
3. 統計與呈現以原始面積（mm²）為主；log 面積為敏感度分析。
4. 條件順序固定 I, B, HS, DA；順序不表示大小或優劣。

此規格在研究者已看過 heading 初步結果後訂定；尺度與補值規則的選擇照實記錄為事後決定。
正式全域 XY 結果保留為歷史重現，不改寫。repo 不存真實身分或數值。

## 納入與補值

- 試次集合＝正式批次中 selected 的試次（與歷史重現相同；NOT_SELECTED 候選不納入）。
- 20 秒窗與正式相同。窗內 M2 無效（非有限或 residual<0）的幀，若 M1、M3、M4 在整個窗內皆有效，則以剛體重建補 M2；手指標記不補。
- 剛體重建 `rigid_fill(target, anchors, invalid)`：以第一個有效幀的錨點為模板，逐幀 Kabsch（SVD、det 校正）求錨點位姿 (R_t, c_t)；
  M2 局部座標＝有效幀 R_tᵀ(M2_t − c_t) 的平均；無效幀以 R_t·local + c_t 重建。保存補值幀數、最長連續長度與有效幀上的剛性殘差（RMS／最大）。
- 錨點不足（<3、共線或窗內無效）、手指無效、或有效幀過少時，該試次失敗並保留原因；不另找替代試次。

## 雜訊底限（對照）

有 M4 的試次，以 `(M2 − M4)` 走同一 heading 流程得到剛性點面積，作為「滑鼠座標估計＋滑鼠標記」雜訊底限；不含手指皮膚標記的軟組織誤差。
補值試次的 M2 由 M4 等錨點重建，其底限值會偏低，報告中標示。

## 統計（每個任務分開）

| 分析 | 試次 | 尺度 | 角色 |
|---|---|---|---|
| primary | 全部 selected（含剛體補值） | mm² | 主分析 |
| available_trials | 剔除補值試次，個體條件以可用試次平均 | mm² | 敏感度（只影響有補值的任務） |
| exclude_S10 | primary 去掉 Cortex:S10 | mm² | 敏感度 |
| log_area | primary；每試次取自然對數後平均（幾何平均） | log mm² | 敏感度 |

每個分析：試次等權平均成個體×條件表 → rm-ANOVA（Pingouin，correction auto，ηG²）→ 六對 paired t，Bonferroni ×6，同時 95% CI。

## 呈現

1. 配對點線圖（每任務一面板）：每人一條灰線；條件平均 ± 受試者內 95% CI（Cousineau–Morey：資料減個人平均加總平均，SD×√(J/(J−1))，t_{n−1}）；雜訊底限以灰帶（第 95 百分位）標示。
2. 兩兩差異圖：平均差（mm²）與 Bonferroni 同時 95% CI，0 參考線。
3. 表：各條件平均、SD、中位數、IQR、CM 95% CI；ANOVA（F、df、ε、p_GG／p、ηG²）；六對比較（差、CI、t、p_bonf、dz）；四種分析的敏感度總表。

## 已知答案

| 合成情境 | 期待 |
|---|---|
| 剛體（4 點）任意旋轉＋平移，挖空 M2 連續 50 幀與單幀 | 重建值與真值一致（1e−9），剛性殘差≈0 |
| 錨點共線或少於 3 點 | 拒絕 |
| 只有固定個人位移差的 4 條件資料 | CM 區間寬度 0 |
| 手算 3 人 × 4 條件 | CM 平均與半寬與手算一致 |

## 驗收

已知答案測試＋暫存 mutation；真實重算時未補值試次的 heading 面積須與 `mouse_frame_dispersion_20261201_01` 一致；
另寫獨立核對（Horn 四元數剛體重建、statsmodels AnovaRM、手算 CM 與 paired t）。結果標 `RESEARCHER_SELECTED_METRIC_PROVISIONAL_METHOD`。
