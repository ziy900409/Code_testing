# 動作時間結構—表現探索性關聯 · 事前規格

2026-12-10；基線8e6cace；使用者授權新探索階段及完整紀錄。規格先於production與任何真實關聯擬合；舊分析及gate不變。

## 研究問題與界線

同一人在相同任務、調整條件後，原兩項錄製指標與Score／accuracy／hittcount是否有設定依賴的線性關聯？所有結果探索性、method PROVISIONAL，researcher judge與最終保留判定null。
僅low_speed_fraction及moving_speed_median；四任務分開。Score主要，accuracy四任務及hittcount兩Flick輔助；其他兩任務缺hittcount不反推。不合併原始Score、不計每秒率、不複製每幀／片段總分、不新增時間段表現模型。
本輪新gate為USER_AUTHORIZED_EXPLORATORY_ONLY，明記獨立速度／片段真值未建立；不開啟或偽造舊OPEN_VALIDATED_AND_FIXED。

## 來源、觀測單位與集合

只從config明指的robustness final path+seal開始，逐reference／reuse核對status、seal、validator報告指標及checks。相同泛用role可重複，只有本輪消費的精確path+seal須唯一；不按日期猜版本。
原motion-time母集合與不可估原因不變。讀既驗baseline、96格grid、marker/filter表；重驗原motion bytes，不解析或重濾C3D，不用heading/finger/M4裁集合、不重做M2或原主分析。
fresh workbook/staging cells的value/type/cache/location及原配對全量核對；只沿既驗capture及Cortex GridShot唯一分期例外。score workbook僅容許全verified cells完全相同的包裝bytes修訂，staging／motion hash不放寬。動作20／150秒不是確認計分時長，不假同步。
一個模型的一列是一個job錄製，受試者是cluster。長表的T與scenario只是同一資料的替代設定，不增加獨立n；不因缺一端點裁其他端點。
原不可估母錄製與explicit unsupported分支展開None及原因；原可算分支未知缺列視為source corruption。無移動只令median=None，low fraction仍可為1；不得整列清空或填0。
各task×endpoint×metric獨立建AVAILABLE；baseline COMMON_ALL_THRESHOLDS在完整六T取錄製交集，stress COMMON_ALL_AXIS_AND_THRESHOLDS在該axis全部scenario×T取交集。保留各集合原始IDs，再沿舊每人≥2筆、含B與非B門檻，記實際擬合IDs及原因。

## 固定模型、家族與敏感度

baseline固定六T=[1,2,5,10,20,50]、min=0.10s、gap=0.05s；無主要T。COMMON與AVAILABLE都呈現，沒有依結果挑T或人。
沿舊單一metric人內置中、受試者FE、condition調整、SVD row-major、CR1及t(G−1)，G≥6、n>k、full rank、VIF<20、scaled condition number<1e8與adjusted-y gates沿舊，不改舊kernel。
新wrapper須把所有輸出係數的家族/p校正/同時CI重算，不能殘留舊8/12。baseline Score家族96=4task×2metric×6T×2cohort，輔助144=(4accuracy+2hittcount)×2×6×2；不可估格不縮家族。
beta為原outcome／原metric單位；partial_r為subject及condition殘差化x/y之normalized dot。r僅描述點估計，不用cluster t反推r或套獨立樣本Fisher CI。beta另報95%及Bonferroni同時95%CI、raw與校正p。
rule_grid=16規則×6T；marker_subset=baseline+3pairs×6T；filter=6branches×6T，各axis只作DESCRIPTIVE_STRESS效應／集合敏感度，不輸出任何嵌套p、SE、CI或covariance。沒有跨軸全因子、未調整替代模型、LOSO或儀器子模型推論。
各axis與T比較beta、partial_r、可估性及集合差，明列COMMON與AVAILABLE、不以顯著格數投票。診斷提供實際模型列、fitted/residual/leverage/partial值及accuracy越界／count負預測；不依殘差或Score移除離群、不自動換log/GLM。

## 可執行合約

source_preflight(root,config,progress=...)回傳references、recordings(沿verified job補capture_trial)、rows、score_cells/staging_cells、identity/pairing/endpoint/key audit、inputs_before與coverage；rows由normalize_rows(recordings,primary_tables,secondary_tables,config)先生成，再按job配已驗端點與來源指標。
長表必有job_id/subject/task/condition/system/fs/capture_trial、scenario_axis/id/T、兩metric及各自status/reason、三outcomes及其status、original_status/reason與row_source(file,row_index)。同job身分／端點跨設定一致，job×axis×scenario×T唯一。
axis/id固定：baseline/baseline；rule_grid/min_{m:g}_gap_{g:g}；marker_subset/baseline,markers_1_2,markers_1_3,markers_2_3；filter沿舊baseline/cutoff_6/cutoff_20/pad_even/pad_constant/padlen_21。沒有跨axis合併重複母列。
prepare_cohorts(rows,config,axes=None)回dict(cells,audit)；每cell保存key、pre_model_ids、recording_ids、excluded_ids、rows。fit_model(frame,outcome,metric,family=96,adjust=True,inferential=True)回(model,diagnostic_df,included_df)；fit_models(prepared,config)回dict(models,diagnostics)；summarize_sensitivity(models,config)只摘要effect/cohort，不選最佳。
固定每task/endpoints/metric/scenario/T/cohort皆有model格(含不可估)；baseline共240，stress共6240。任何不可估beta/r/推論欄為null；stress推論欄完全省略，不以零代值。
輸入拒bool、numeric string、NaN/inf；None是合法缺失。fraction∈[0,1]、speed≥0、accuracy∈[0,100]、count非負整數、Score只要求finite不假定正數。輸出嚴格JSON，無NaN/inf。

## 驗收、紀錄與交付

已知模型答案與scratch鑑別見validation/SPEC.md及spec_mutation_results.json；reference不交implementer。新增cohort／source checks須先以手算輸入及scratch fault證明鑑別，再做production；mutants分assertion failures/errors/exit，crash不算kill。
係數與partial_r rtol/atol=1e−9、covariance逐元素|A−B|≤1e−9·|B_ij|+max(1e−8, 1e−9·max|B|)（B為獨立oracle covariance；D018事後修訂，原為atol=1e−8/rtol=1e−9），整數IDs／集合精確；只作工程容差。合理輸出為fraction[0,1]、r在[-1,1]容1e−10 roundoff，n及df符合集合；無研究通過閾值。
root記append-only EXECUTION_LOG.jsonl與DECISIONS，agent各寫WORKLOG(UTC、目的、命令、輸入版本、輸出、狀態、限制、下一步)，固定前置規格／config SHA再擬合。真實資料、IDs、數字、例外與private logs只寫研究root新6.Reproducibility；repo僅通用程式與純合成證據。
沿.venv-analysis、不裝依賴、不driver、不覆寫舊封存、不自動commit/push。凍結code、tests、fixtures、config、版本與RUN；避免複製非runtime退役來源快照造成Windows長路徑。交付繁中報告、全部設定／集合表、圖、不可估理由、獨立cells/模型重算、hash/seal及handoff。
方法限制：小群聚CR1近似、bounded/count端點線性描述、資料可用性選擇、儀器/fs共變、全scenario未獨立驗證。顯著關聯不等於量測有效或因果；不顯著不證明無關聯。研究者judge及保留判定始終留白。

## 修訂紀錄

- D018（使用者2026-12-11授權，事後修訂）：validation_01因covariance逐元素固定atol=1e−8失敗50/6486（全為理論≈0元素的浮點雜訊，整體相對誤差≤2.6e−13；其餘報告量全部在原容差內通過）。僅covariance比較加入矩陣尺度下限1e−9·max|B|；其他容差、設計、集合、家族、gate與judge均不變。舊封存preflight_01/02、analysis_01、validation_01保留為歷史。
