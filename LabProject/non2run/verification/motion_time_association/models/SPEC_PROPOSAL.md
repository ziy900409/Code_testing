# 動作時間—表現關聯模型 · 接口提案

2026-12-10；基線 `8e6cace7d86d5efcc8c3f41e5cb92752782775c0`。DRAFT，等上層 SPEC freeze 才可寫 production；本文件沒有執行研究資料關聯。
舊 Score gate 與舊程式不修改。新增 stage 僅依本輪授權作 EXPLORATORY_USER_AUTHORIZED，method PROVISIONAL、researcher judge=null、獨立速度／片段真值未建立。

## 接口與輸入

`prepare_cohorts(rows, settings, axes=None)` 回傳 `cells` 與 `audit`；`fit_models(prepared, settings)` 回傳模型列與診斷列；`summarize_sensitivity(models, settings)` 回傳共同集合與 available 的效應／集合差異。
`model_schema()` 回傳版本、必需欄名、固定狀態／reason 與可空欄位；不依看到的資料決定家族數或 scenario。
rows 為錄製層級長表；每列含 job_id、subject、task、condition、system、fs、capture_trial、threshold_mm_s、scenario_axis、scenario_id、兩個候選值與個別 status/reason、已經正確配對的端點。
每一 job 的 subject/task/condition/system/fs/capture_trial 及端點在全部 T／scenario 必須一致；job×T×axis×scenario 重複拒絕。配對來源及 cell 讀取由上層來源模組負責，不在模型層重新推測。
值需真正 numeric scalar，拒絕 bool、numeric string、NaN、inf；None 表示缺失。fraction∈[0,1]、median≥0；accuracy∈[0,100]、hittcount≥0且整數；Score僅要求有限（待上層 freeze 確認尺度）。缺 endpoint 不裁減其他 endpoint。

## 集合與固定模型格

Baseline 固定四任務×2metrics×6T×2cohorts；Score家族96，auxiliary家族144（四accuracy＋兩Flick hittcount）；每個格都輸出，包括不可估格。
AVAILABLE 使用當 T／scenario 的該 metric 與 endpoint 完整錄製；COMMON_ALL_THRESHOLDS 使用該 metric×endpoint 在所有六T皆完整的錄製。
stress 的 COMMON_ALL_AXIS_AND_THRESHOLDS 在同一 axis 的全部固定 scenarios×六T取交集；rule-grid、marker-subset、filter 三軸各自取交集，不能交叉合成 full factorial。
先固定錄製交集，再用既有 association_set 保留各人≥2筆、含B和非B；每格保存母集合、預模型集合、實際模型集合、排除錄製／受試者與原因，不以不同T的n相同冒稱名單相同。
四任務分開、每次僅一metric；缺median不填0；錄製為觀測列、受試者為CR1群聚單位，不把影格、片段、threshold重複列當額外觀測。

## 舊 kernel 與新家族

重用 `performance_motion.fit_association(frame,outcome,metric,adjust=True)`，不可 monkeypatch FAMILIES；它可接受兩個新metric欄名，但原函式硬編家族8/12。
Baseline估計後對輸出的每個係數，以同一se、t(G−1)重新產生 Bonferroni p=min(1,p×新家族) 與同時95%CI；同步覆寫頂層family與記錄legacy_kernel_family，不能留下舊8/12的同時CI。
CR1以受試者累加score，修正G/(G−1)×(n−1)/(n−k)；SVD pinv及row-major沿舊函式。至少六人、B與非B、rank=n_parameters、n>k、VIF<20、scaled condition number<1e8、有效covariance及adjusted-y變異門檻完全沿舊版。
`beta` 為 outcome units／metric units；`partial_r` 為 nuisance-adjusted x/y residual 的正規化內積（由舊diagnostic的metric_partial與metric_y_partial），另列公式與不可估原因，絕不以cluster t反推出r。
stress 僅 DESCRIPTIVE_STRESS，保存beta、partial_r、n、rank／reason及集合；不輸出p、se、CI或嵌套係數中的推論欄位，避免錯誤選擇性推論。
建議敏感度輸出為相對該軸baseline的delta_beta、delta_partial_r、exact sign、同名單旗標、added/removed IDs；None保留，不把近零容差用作改號、門檻選擇或研究有效性界線。

## 最小模型schema

每列：schema_version、task/outcome/metric/T/axis/scenario/set_kind、analysis_role、method_status、researcher_judge、family、legacy_kernel_family、status/reason、n_observations/n_subjects、recording_ids/subject_ids、pre_model_ids/excluded_ids、beta/partial_r、beta_units、partial_r_definition、condition_adjusted、design_columns/rank/parameters/residual_df/clusters_df、dependency_hashes。
Baseline另含target coefficient的se、p、p_bonferroni、95%CI、simultaneous95%CI及完整model（新家族）；stress不能包含上述推論欄位。非估計列的beta/r與推論欄位為null，不能沿用前格結果。
所有輸出必須JSON可序列化，不能有NaN/inf；diagnostic另表只含該格實際模型錄製，保留fitted/residual/leverage與partial columns。

## 驗收提案與方法風險

synthetic：手列跨T缺median使common整job排除、available僅當T排除；不同metric和endpoint互不裁減；baseline輸出96+144格；空格不縮家族。
synthetic：已知人內斜率、純人間反例、B缺失、少於六人、rank／無adjusted-y變異；獨立statsmodels完整covariance與新家族p/CI；partial-r以獨立nuisance residualization核對。
synthetic：stress不洩露任何推論欄位；共同集合跨axis×T固定；型別、範圍、重複、跨T身份／端點衝突拒絕；空輸入與不可估結果可序列化。
沿舊數值判準：係數rtol=atol=1e−9、covariance rtol=1e−9/atol=1e−8；r比較atol=1e−10（提案，待freeze）。M0與突變須將assertion、errors、exit分欄，崩潰不算kill。
影響解讀：小群聚CR1近似、bounded accuracy的線性模型、非隨機可用集合、T／rules／markers／filters為假設stress、system與fs共變、原資料無事件同步；均不得作因果或方法已validated宣稱。
不做時間三段關聯、B contrasts、舊主分析、M2重建；不以Score挑門檻或剔離群。方法適切性和保留判定仍由研究者決定，本文件不改KB或judge狀態。

## 依賴快照（唯讀）

- performance_motion.py SHA256 `939ea4578dcaa19bf55d44c915340092949cff694c890020790496827b07d613`
- angle_emg_score.py SHA256 `e794ae5b7aa5c34b2c1d2cf019af7d3b10454f2f2855d2912ce187a401107d15`
