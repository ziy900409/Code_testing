# 新探索關聯驗收 · 事前規格提案

> Base 8e6cace；新增單元，既有四任務與動作時間規格／證據不改。依 sci-code-verify；所有方法項 status.judge=null、PROVISIONAL。

## 1. 結論與介面

scratch參考：9/9 checks通過、8/8合理突變由assertion揭露，0 errors；逐項執行輸出見spec_mutation_results.json。
先固定可獨立判準，再驗 production。不得把工程 PASS 寫成物理分段、門檻或研究方法已驗證。
暫定 adapter：`fit_model(frame,outcome,metric,family=96,adjust=True,inferential=True)` 回 `(model,diagnostic,included)`。
`model` 沿既有 coefficients、covariance、design_columns、n_observations、n_subjects、clusters_df、family、method_judge，新增 partial_r（nuisance 殘差間相關）。
輸入是已對齊的一錄製一列；`included` 代表真正進模型的集合，讓驗收可獨立重建設計。
root凍結SPEC/config後，cohort／source／effect-only介面以root可執行合約為準；此處不更改production。

## 2. 已知答案

| 輸入 | 預期 | 判準來源 |
|---|---|---|
| 六人、四條件、三錄製；u=(-1,0,1)、v=(1,-2,1) | adjusted slope=2、partial r=sqrt(4/7)；between 反向 | 手算正交向量 |
| 同上，省條件調整 | slope=241/143 | 手算 covariance/variance |
| 每人 slope 略異，Score 比例1/1000/100000 | 完整係數／CR1 covariance／t5／96項Bonferroni CI | statsmodels獨立dummy design |
| 1人、5人、6人；rank/no x/adjusted y無變異 | 前兩拒絕、六人可估；退化拒絕，家族仍96 | 已固定可估規則 |
| 缺指標、缺端點、None、重複key、accuracy越界、negative count | 分開集合、不補0；重複拒絕；非法端點不進模型 | cohort_checks.py已執行 |
| COMMON_6T vs AVAILABLE、兩metrics缺失位置不同 | 每task×outcome×metric交集；共同axis×T集合另列 | cohort_checks.py已執行 |
| 固定家族部分不可估／effect-only axes | Score96、aux144不縮；其他軸無p/CI | 探索範圍固定 |
| 動作窗20s、成績duration不同／score gate | 不產生rate；只有明示exploratory解鎖 | 既有source grain與新授權 |

## 3. 合理範圍

| 輸出 | 範圍 | 超出代表 | 依據 |
|---|---|---|---|
| partial r、p、調整p | [-1,1]、[0,1]、[0,1] | 算術或欄位錯誤 | 定義 |
| CR1 covariance | finite、對稱、對角≥−1e−10 | covariance實作錯誤 | 既有容差 |
| n | 唯一錄製／condition粒度列數 | 每幀／片段偽重複 | 新授權與既有grain政策 |

## 4. 方法項（研究判定保留）

| ⏰ 決策 | 替代方案 | 影響量測 | 概念／status.judge | 判定 |
|---|---|---|---|---|
| 個人FE、人內置中、條件調整 | pooled、未調整 | synthetic已知反向與混雜；執行輸出另存 | within/conditioning=null | PROVISIONAL |
| CR1、t(G−1)、G≥6 | asymptotic normal／無修正 | scratch mutants量測 | small-cluster-inference=null | PROVISIONAL |
| COMMON_6T與AVAILABLE並列 | 全端點全metrics合併裁減 | 缺失fixture量測 | missingness/cohort=null | PROVISIONAL |
| 六T全列、無primaryT／固定96與144 | 依結果挑T或縮家族 | 不可估槽fixture量測 | multiplicity=null | PROVISIONAL |
| 分段候選與新關聯只探索 | 物理狀態推論 | 不以成績選門檻 | motion-segmentation=null | PROVISIONAL |

## 5. 提案與交接

所有學習需求留本專案，不改其他KB。上表不能由agent寫研究核可。
implementer只收 inputs.py、checks.py、此介面提案；scratch reference永不進repo或交付implementer。
每項執行記錄目的／命令／輸出／狀態／下一步於WORKLOG；錯誤、assertions、exit分欄，crash不算kill。
production後重驗相同錯誤類型；實資料所有數值、ID、例外與輸出只存private研究區。

## 6. 凍結後增量判準

cohort/source scratch M0 13/13、8/8 assertion kill，0 errors；原始逐項見cohort_spec_mutation_results.json。
prepare_cohorts必須保留6480固定格；一格觀察n只取實際錄製，baseline COMMON_ALL_THRESHOLDS及stress COMMON_ALL_AXIS_AND_THRESHOLDS精確列ID。
normalize保留2母×27scenario×6T=324合成列、None不填0、invalid母完整展開、unsupported單row展6T、markerbaseline只複製既有baseline。
獨立validator不import新source/models作oracle；它自行openpyxl雙mode全量讀cells、自行literal端點／Counter配對、raw table指標、集合交集及statsmodels dummy design。
底層archive IO/hash及既驗C3D reader可共用；本輪不解析C3D，不能宣稱獨立重驗物理速度或片段真值。
validator已知正確report由先經獨立判準的production形成；驗收設計另外用手算slope/r與statsmodels；不以production自比當獨立答案。
validator突變與壞report均保留assertions/errors/exit；誤放stress推論、錯family、錯beta/cov/ID/pointer/value及formula-cache／GridShot配對必拒絕。

## 7. validator突變輪次檔與證據效力（2026-12-10 13:46 UTC增補）

| 檔案 | 內容 | 效力 |
|---|---|---|
| validator_mutation_round_01.json | M0 11 core checks；8突變；repo_tests欄只是字串標籤、未實際執行 | HISTORICAL：無utc、無source SHA，不作現行程式證據 |
| validator_mutation_round_02.json | M0 11 core＋repo unittest 9 tests；8突變；兩突變assertion訊息為空字串 | HISTORICAL／STALE：無utc、無SHA，且其後validate.py、validator_checks.py、engineering.py、validation test皆已變更 |
| validator_mutation_round_03.json | engineering.py `--evidence`輸出：utc、status、source_sha256（執行前）／source_sha256_after（執行後）、summary、逐突變results | 現行證據；只在列出的SHA與現行檔案一致時有效 |

round_01/02保留原樣不改不刪。round_03判準：core M0無assertion/error、每個突變只以assertion殺死（error/crash不算kill）、repo unittest M0全過且repo欄0 error、執行前後SHA相同，才為PASS；core與repo欄分開計數。綁定檔：validate.py、reproduction_io.py、validator_checks.py、io_checks.py、inputs.py、checks.py、cohort_checks.py、engineering.py、tests/test_motion_time_association_validation.py，及repo test實際import的models/sources/io。任一SHA變更即需新輪（round_04起），不得沿用round_03。
engineering.py位置參數輸出仍是逐列list（entry單元fresh_validator_mutations依此解析）；SHA信封只寫到`--evidence`路徑。全為合成資料；PASS只代表validator能拒絕這些已知錯誤，不代表研究方法或物理分段已驗證。
round_04（2026-12-10T16:04:02Z，association_baseline_guard）取代round_03：D016修改io.py（60a5c20d…→c671b4e3…），其餘11個綁定檔SHA不變；round_03自此為HISTORICAL，不作gate。

## 8. D018 covariance已知答案（2026-12-11增補，append only）

| 輸入 | 預期 | 判準來源 |
|---|---|---|
| 合成covariance B＝diag(geomspace(1e5,1e9,10))＋近0非對角1e−3；A＝B加非對角雜訊0.3／最大元素+1.5；小尺度B（max\|B\|＝0.5）加5e−9；反例：單元素+1e−7·max\|B\|、小尺度+2e−8、NaN/inf、形狀不符 | 前三者經compare_model接受（舊固定atol=1e−8規則拒絕）；反例皆以AssertionError拒絕（訊息含最大\|A−B\|/bound比值）；validator常數＝config engineering_tolerance三值 | D018修訂規則手算：\|A_ij−B_ij\|≤1e−9·\|B_ij\|＋max(1e−8, 1e−9·max\|B\|)，B為獨立oracle；round_06起綁定 |
