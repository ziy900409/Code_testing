# 四條件分散指標統計 · 事前規格

2026-12-01；基線 89a4afa；兩任務分開。方法選擇回覆前只做合成算術驗收，不運行真實推論。
`subject_condition_table(records, expected)`：explicit subjects／conditions／trials／metric／unit／method keys；每個預期 trial exactly once，額外／缺件／失敗不能忽略；先每試次指標，再每人每條件等權 mean，保留 lineage。
`condition_anova(matrix, conditions, correction)`：matrix=(subjects,4)，完整 finite，至少3人；correction 必填 auto／none／GG；呼叫鎖定環境 pingouin rm_anova，不自動改模型或變換資料。
`paired_comparisons(matrix, conditions, confidence, adjustment, family_size)`：明示兩兩組合，配對為同一列的人；adjustment=bonferroni，family_size 必明示且不得小於實際對比數；保存差值 mean、CI、t、df、原 p／調整 p、標準化配對 dz。
主假設為四條件平均相同；個別比較方向按明示 condition order，不預設 I 最佳或線性次序。每任務 family 與跨任務 correction 範圍分列，方法未定前無正式 p。
paired CI 是差值的信賴區間，若用未調整 confidence 必明示，不冒稱 simultaneous CI；dz 不硬補其 CI 或偽稱歷史相同效果量。
拒絕缺失／零變異不可定義案例，不產生 inf／NaN 統計結果，不以刪人解決缺件。方法／資料納入不足時回 METHOD_UNRESOLVED 並保存實際空納入集合。
歷史 rm_anova 預設 correction／effect size 與 pairwise Bonferroni 是可定位候選，不是當年實際運行認證。若採新方案須明列方法差異；不據結果選檢定。

| 已知答案 | 期待／oracle |
|---|---|
| 個體／試次層級 | a 的兩試次0／6得到3，b的單試次9得到9；不以兩試次當兩人；同 trial label 在不同人不混用 |
| ANOVA | 四人×四條件合成完整矩陣，逐項 SS 的 Fraction 手算及 statsmodels AnovaRM 的 F／df 一致 |
| 配對 | 差值 [1,2,3,4]：mean=2.5、sd=sqrt(5/3)、df=3；t=2.5/(sqrt(5/3)/2)，與 scipy ttest_rel 一致；CI 與 scipy confidence_interval 一致 |
| 校正 | family_size=6 的 p_adj=min(6*p,1)；不得漏計 family 或自行改成最顯著比較 |
| 拒絕 | 重複／缺試次、跨 metric／unit／method、NaN、缺條件／少人、零差值變異不冒稱有效結果 |

新統計 unit 先 SPEC，再獨立 oracle／已知答案、line trace、impact、M0／mutation 與 VERIFY。所有數字由腳本產生，方法適用性不由 tests 核可。
參考：[Pingouin rm_anova](https://pingouin-stats.org/build/html/generated/pingouin.rm_anova.html)、[SciPy ttest_rel](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html)。來源支持軟體定義，不能代替本研究納入／方法依據。
依賴 repeated-measures-study-design／aggregation-levels，KB judge 未取得；正式統計仍需使用者的明確範圍選擇及預先固定設定，並列為歷史重現或新分析。
