# Asymmetry 成績與動作特徵執行計畫

2026-12-07（Europe/Amsterdam）；規劃基線 `363f231`。本輪交付執行計畫，尚未新增計算程式或執行真實資料分析。後續執行須另記實際程式版本、來源與環境。

主要回答「同一人表現較好時，伴隨哪些動作特徵」，再以 B 對 I、DA、HS 的成績、動作及重複試次變異，評估研究假設。這是既有資料的延伸再分析；先前已看過部分結果，不稱預先註冊或獨立重複研究。

## 1. 已確認的研究方向

| 項目 | 本輪決定 |
|---|---|
| 任務 | LargeFlick、SmallTrack、GridShot；分開分析，SmallFlick 不納入本輪 |
| 任務特徵 | LargeFlick 為穩定任務；SmallTrack、GridShot 為靈活任務；此分類來自研究者 |
| 對象 | Vicon 與 Cortex 均納入；沿既有全域身分，不合併跨儀器同名代號 |
| 主要研究問題 | 同一人的成績變化與動作特徵變化是否相關 |
| 研究假設 | B 在 LargeFlick 更穩定，在 SmallTrack／GridShot 保有靈活性 |
| 主要成績 | Score，越高越好 |
| 輔助成績 | accuracy、擊殺數；依來源實際可用性，分端點建立集合 |
| 保有靈活性的判準 | 以 Score 不劣為主要判準，accuracy／擊殺數輔助判讀 |
| 可接受下降幅度 | 尚未設定；`noninferiority_margin=null`，本輪不作不劣性通過／未通過判定 |
| 成績一致性 | 所有任務檢查重複資料；LargeFlick／SmallTrack 依有效試次估計，GridShot 無重複資料，無法估計跨試次一致性 |

B 的比較對象固定為 I、DA、HS，逐一呈現，不將三者合成一組。動作指標方向尚無「越大越好／越小越好」的研究者定義；動作差異須搭配成績解讀。

## 2. 現有基礎與本輪新增範圍

| 項目 | 現有依據 | 本輪工作 |
|---|---|---|
| 原始來源、身分與試次配對 | [角度—EMG—Score 規格](verification/angle_emg_score/SPEC.md)、[交接](verification/angle_emg_score/HANDOFF.md) | 沿封存來源鏈重新驗 hash、唯一鍵、原成績儲存格與動作窗 |
| 成績語意及欄位覆蓋 | [次要端點規格](verification/accuracy_hittcount/SPEC.md)、[欄位查核](verification/angle_emg_score/SECONDARY_ENDPOINTS.md) | 重用定義；逐任務核對欄位與有效值，缺欄不補造 |
| M–R 平均角度／時間 SD | `tools/asymmetry_exploration.py:duration_angles` 已支援 20／150 秒，時間 SD 使用 `ddof=0` | 優先從已驗角度陣列／摘要重用；時間 SD 新增成績關聯的驗收 |
| 手指 heading 分散面積 | [heading 規格](verification/heading_analysis/SPEC.md)、[座標定義](verification/mouse_frame_dispersion/SPEC.md) | 延伸 SmallTrack／GridShot 的來源與有效性檢查；新增 150 秒介面 |
| 人內關聯模型 | `tools/angle_emg_score.py:fit_within`，個人固定截距、條件調整、CR1／t 區間 | 在新集合重估本輪指標；既有平均角度結果只作參考 |
| B 對照及成績一致性 | 既有分析未直接完成本輪全部問題 | 新增成績／動作配對差、逐試次成績與重複試次 SD |

目前來源的 accuracy 涵蓋三個目標任務；原欄名 `hittcount`＝擊殺數，只在本輪的 LargeFlick 有欄位，SmallTrack／GridShot 缺欄。若另取得兩任務的原始擊殺數，須先新增來源、配對及比較家族規格，才加入模型。

accuracy＝100×擊殺數／開槍數，單位為百分比，效果差使用百分點；原始逐筆開槍數未取得，不反推分母。Score 計分公式及實際計分起迄未確認，20／150 秒動作分析窗不能當計分時長，不計算每秒擊殺率。

本輪以動作捕捉與成績為範圍，EMG 不列入模型或必要納入條件；沿用舊來源鏈時，不因 EMG 缺失刪掉可用的成績—動作配對。

## 3. 執行順序與階段出口

```mermaid
flowchart TB
    accTitle: Asymmetry Performance Motion Analysis Workflow
    accDescr: 先固定來源與方法，再驗證新增計算；三條分析支線分別記錄可估狀態，最後獨立核對與交付。
    source_audit["核對來源與試次"] --> freeze_specs["固定指標與分析規格"]
    freeze_specs --> verify_units["驗證新增計算單元"]
    verify_units --> associations["成績與動作關聯"]
    verify_units --> contrasts["B 對其他條件差異"]
    verify_units --> repeatability["重複試次成績一致性"]
    associations --> independent_checks["獨立重讀與重算"]
    contrasts --> independent_checks
    repeatability --> independent_checks
    independent_checks --> report_archive["交付報告與封存"]
```

| 階段 | 工作 | 出口與限制 |
|---|---|---|
| P0 來源預檢 | 定位已驗封存、重讀成績欄位、對照 motion／分期／試次、盤點兩套儀器的標記與窗長 | 來源清單、覆蓋表、未匹配／歧義表；只做配對與品質盤點，不估新關聯 |
| P1 固定規格 | 寫來源規格、逐單元 SPEC、統計集合、比較家族、缺失與狀態規則 | `analysis_config` 與方法決策紀錄固定後才估新關聯；方法未核可者保持 provisional |
| P2 計算驗收 | 新增可變窗 heading 組裝、成績一致性與條件比較；執行合成已知答案、trace、M0、突變 | 各新單元實作驗收通過；舊函式不變者不重跑舊證據產生器 |
| P3 指標與分析 | 重用合格角度；依已驗流程產生 heading；三條支線各自建立集合、模型及診斷 | 逐項 `ESTIMATED`、`DESCRIPTIVE_ONLY` 或不可估狀態，不因一支線缺資料阻擋其他合格支線 |
| P4 獨立核對 | 重讀原成績 cell、獨立列舉集合、重算指標摘要、對照 statsmodels／手算統計 | 實作錯誤須修復並在新階段重跑；無資料／不可估可作合法結果，不能偽裝成估計成功 |
| P5 報告封存 | 繁中 HTML、PNG／SVG、表格、來源／方法／限制及完整驗收 | 輸入與舊封存不變；新階段有 hash、版本、重播指令與 seal |

## 4. 配對、分析窗與資料品質

主鍵為 `subject × task × condition × capture_trial`。保留 `system`、原成績試次、`staging_trial`、檔名試次、job_id、來源相對路徑／hash、成績 workbook／sheet／row／cell、標記映射、原始 indices、fs 與單位。

- 先依 [已驗 capture 政策](verification/asymmetry_exploration/CORTEX_STAGING_SPEC.md) 串接；LargeFlick／SmallTrack 的 Cortex B 成績 1–3 對 capture 1–3，staging 原值保留；GridShot 沿唯一正式分期／補錄政策。
- GridShot 的補錄不能當第二個獨立正式試次；研究者已確認沒有可用的其他重複試次或測試日。
- 任務窗：LargeFlick／SmallTrack 為 20 秒，GridShot 為 150 秒；Vicon 由第一樣本起，Cortex 由唯一分期 `start−1` 起，採半開區間，不再次扣 C3D first_frame。
- 兩端須為同一次錄製／任務配對；計分起迄尚未確認時，結論限錄製／任務層級關聯，不能宣稱精確同時段的控制機制。
- 逐試次成績保留；若來源只有條件平均，動作特徵先在同一有效錄製集合彙整成一列，不把一個成績複製至多試次。條件平均來源無法估計跨試次成績 SD。
- 重複鍵、一對多、多對多、來源衝突明確隔離；端點缺失逐項記錄。成績描述可保留未配對動作的有效成績，成績—動作關聯只納入有效配對。
- 窗不足、非有限值、無效 residual、標記不唯一或零長角度向量拒絕該指標；不補零、不截短窗、不以零座標推定缺失。
- 新 heading 主分析要求所需標記整窗有效，不自動套用 SmallFlick 的 M2 補值或個人排除規則。本輪若需補值，先以獨立方法增量評估，不沿結果挑替代試次。

來源 hash／封存完整性失敗時，受影響來源鏈停止運算。依既有規則，只有指定成績工作簿可在另存新舊 bytes hash、全部原 cell／type／cache／location 完全相同且重驗通過時使用例外；其他來源不自動放寬。真實資料根目錄依現有研究導航／交接定位，定位不唯一時只釐清該缺口。

## 5. 動作指標與計算定義

主要候選固定為以下兩項，各自分析，不依與 Score 的相關係數或 p 值取捨。某項不可算時保留狀態，不用新指標替補其主要位置。

| 指標 | 定義與單位 | 本輪角色 |
|---|---|---|
| `heading_area` | M2 與 `R.M.Finger1` 的水平相對位置，轉入滑鼠 yaw heading 後，`A=5.99π√det(Cov_xy)`；sample covariance `ddof=1`，單位 mm² | 手指相對滑鼠的水平分散量；小值或大值均不預設優劣 |
| `mr_angle_sd` | `u=M2_finger−M1_finger`、`v=R2_finger−R1_finger` 的三維向量夾角序列，任務窗時間 SD，`ddof=0`，單位度 | 相對姿態的時間變動；與重複試次成績 SD 分開 |
| `mr_angle_mean` | 同一已驗三維夾角序列的時間平均，單位度 | 姿態描述與既有結果連結；本輪不新增主要假設 |

表中滑鼠 M2 與中指向量標記為不同來源角色，正式欄位使用明確全名，避免同名混淆。Vicon／Cortex 的原生標籤依既有白名單逐來源唯一映射，記來源單位；轉 mm 時同時保存比例，面積隨長度比例平方換算。

前處理沿既有定義：先選任務窗，再對標記逐座標作二階 Butterworth lowpass `10/0.802 Hz`、雙向 `sosfiltfilt`、odd pad 9；使用原 fs，不重採樣來湊一致。heading 僅移除水平 yaw；不宣稱移除完整三維姿態影響。面積係數 5.99 與圖形半徑係數 2.45 分開保存，橢圓不稱平均值信賴域。

`mouse_frame_dispersion.cluster_window` 與 `analyse_mouse_frames` 目前明確限制 20 秒。新增可變窗 heading 介面，保留舊介面與證據；20 秒必須與舊 heading array／area 一致，150 秒新增原索引／完整窗及獨立 oracle。只需要 heading 的來源，不因診斷用 plane 座標或雜訊對照標記缺失而拒絕；分別驗證所需幾何條件。

M–R SD 若可由已驗封存陣列重播，優先重用；若摘要只有平均、不含可驗 SD，須從固定來源重算並獨立核對。不得呼叫舊 `Kinematic_function.included_angle` 的四點覆寫分支。

## 6. 統計分析與估計對象

### A. 主要：同一人的成績—動作關聯

每任務、每動作指標單獨擬合：

```text
xW_it = x_it − mean_i(x)，均值在該模型有效集合內重算
y_it = α_i + βW·xW_it + γI·I_it + γDA·DA_it + γHS·HS_it + ε_it
```

`y` 以 Score 為主要，accuracy／LargeFlick 擊殺數為次要。受試者固定截距吸收人間固定差異；主要解讀 βW：「同一人，控制條件後，動作指標增加時伴隨多少成績差異」。每次一個動作指標，不同時加入兩項或再加入全部角度／EMG。人間均值散點另列為描述。人內、人間關聯分開的原則見 [Bakdash 與 Marusich](https://doi.org/10.3389/fpsyg.2017.00456)。

沿既有 OLS／受試者群聚 CR1／t(G−1) 推論，輸出原始與家族同時 95%CI、原始與校正 p。CR1 使用 `G/(G−1) × (N−1)/(N−K)` 校正；此處延續既有探索方法，小群組區間仍為近似。

各集合至少六人，每人至少兩筆有效配對且有 B 與至少一個非 B 條件；滿秩、正殘差自由度、VIF<20、標準化設計 condition number<1e8，並有調整後指標及端點變異。這些是計算門檻，未代表檢定力充足。未達條件時保留描述與不可估理由。

每筆有效配對在主模型等權，缺失可能使不同人／條件的有效筆數不等；另做條件等權平均敏感度。面積效果報每 1 及 10 mm²，角度 SD 報每 1 度；accuracy 使用百分點、擊殺數使用原始計數差。端點各有有效集合，不要求另一端點或另一動作指標同時有效。

主模型為各條件共用斜率，不能據此宣稱 B 有獨特機制。GridShot 的人內資訊來自不同條件，無同條件跨試次關聯。條件×動作交互作用不在本輪主模型；若後續研究問題改為 B 專屬斜率，另訂規格及樣本可辨識性評估。

### B. 輔助：B 對 I、DA、HS 的差異

每人×任務×條件先將有效試次等權平均，再對每個比較對象 C 計算 `d_i=mean_i(B)−mean_i(C)`，以受試者等權估計平均配對差、paired-t 區間與 p，df=n_pairs−1。每個 B／C 對比使用兩條件皆有效的人，至少六對才做探索性推論；保留實際試次數與各對比名單，不要求四條件全齊。

成績比較使用有效成績全集；動作比較使用該指標有效全集，不以動作缺失裁減成績結果。需對照成績與動作的同集合圖時另列共同集合，不能冒稱與各自全集相同。既有兩條件平均可由不同數量試次形成，須另列完整預期試次的敏感度。

Score 的正差代表 B 平均成績較高；面積／角度 SD 的正差只代表數值較大。LargeFlick 的成績水準、成績 SD 與動作差異分開報，不合成「穩定分數」或自動通過標籤。

SmallTrack／GridShot 的 Score 差值與區間先描述方向及不確定性。因 margin 未定，輸出 `NOT_ASSESSED_NO_MARGIN`；p>0.05、CI 含 0 或點估計非負均不能當不劣性通過。實用差異界限應有獨立依據，見 [Lakens](https://pubmed.ncbi.nlm.nih.gov/28736600/)。日後設定 margin 時須記是否已看本輪結果，另訂單側推論及多重比較，不追改本輪結論。

### C. 輔助：重複試次成績一致性

LargeFlick／SmallTrack 每人×條件×端點輸出有效試次數、逐次值、平均與 sample SD（`ddof=1`）。至少兩次才能算 SD；只有一次時為 `NOT_ESTIMABLE_SINGLE_TRIAL`，不能輸出 0。LargeFlick 包含 Score／accuracy／擊殺數，SmallTrack 包含 Score／accuracy。

畫原試次／可證實的實際執行順序曲線，呈現練習或疲勞趨勢。capture 編號若只有配對意義，不冒充實際時間順序。SD 包含趨勢與波動，不能由三次測試估出可靠的個人變異常數。

B／C 的 SD 差以兩條件皆完整達到已確認預期次數、且次數相同的人為主要描述集合；預期三次須先由 P0 核實。另列所有至少兩次者的描述，標出不等次數。呈現個人 SD、配對差與群組平均／中位數，這一輪不新增 SD 優越性 p 值或自動判定「B 更穩定」。

GridShot 三項端點均記 `NOT_ESTIMABLE_NO_REPEATS`（缺擊殺數另列缺欄原因）；單次時間切段不代替獨立重複成績。ICC 可作未來補充，需先固定 model／single 或 average／absolute agreement 等定義及有效設計後另立規格，本輪不默認執行或以 ICC 決定穩定優劣，見 [Koo 與 Li](https://pubmed.ncbi.nlm.nih.gov/27330520/)。

### 比較家族、診斷與敏感度

| 家族 | 固定項數 | 用途 |
|---|---|---|
| A1 | 3 任務×2 動作指標＝6 | 主要 Score 人內斜率 |
| A2 | accuracy 3 任務×2＋LargeFlick 擊殺數×2＝8 | 次要端點人內斜率 |
| B1 | 3 任務×3 個 B 對比＝9 | Score 條件差異 |
| B2 | accuracy 3 任務×3＋LargeFlick 擊殺數×3＝12 | 次要成績條件差異 |
| B3 | 3 任務×2 動作指標×3 個 B 對比＝18 | 動作條件差異 |

各家族使用固定 Bonferroni 項數，不能因缺件、不可估或未執行縮小。各家族分開解讀，不宣稱控制整個研究的總錯誤率；輔助家族的顯著結果不取代主要問題。Score／accuracy／擊殺數可能來自同一計分過程，不當三份獨立佐證。

預定診斷：實際 n人／n筆、各條件筆數、缺值／排除、原值範圍、accuracy 的 0／100 邊界、計數非負整數性、rank／df／VIF、殘差／QQ／槓桿值、調整後指標範圍及擬合越界。accuracy 無開槍分母，維持百分點線性投影；擊殺數維持原始計數差，不宣稱二項機率或時長調整率。

固定敏感度為未調整條件的人內模型、同集合條件平均、逐人移除，以及 Vicon／Cortex 分層。分層未達門檻只作描述；儀器與個人／批次不能分離時，不稱完全校正儀器差異。若有可驗實際執行順序，再於估新關聯前固定順序調整模型。所有版本並列，不依顯著性改主模型、挑人或挑條件。

## 7. 程式工作拆解與驗收

以下為計畫中的新檔案，尚未建立；實作前逐單元 SPEC 應記公式、介面、單位、前處理、合理範圍、已知答案、獨立 oracle 與方法未決。各計算單元以一至四個相關函式為範圍，避免以整條 pipeline 代替驗收。

| 工作項 | 建議位置 | 主要驗收 |
|---|---|---|
| 來源、集合及統計規格 | `verification/performance_motion/` | SOURCE_SPEC、ANALYSIS_SPEC、決策紀錄，與本計畫相互引用 |
| 可變窗 heading 組裝 | `tools/heading_duration.py`、`verification/heading_duration/` | `heading_window`／`analyse_heading_window` 支援 20／150 秒；20 秒與舊輸出相容，150 秒獨立核對 |
| B 配對對比 | `tools/performance_motion.py`、`verification/performance_contrasts/` | 受試者等權、正確方向、pair-specific 集合及固定家族 |
| 重複試次摘要 | `tools/performance_repeatability.py`、`verification/performance_repeatability/` | SD 的 ddof、試次數門檻、GridShot 與缺欄狀態 |
| 新來源組裝與模型執行 | `tools/performance_motion_run.py` | 唯一鍵、集合獨立、指標與成績粒度、重用 FE／CR1 前後驗證 |
| 圖表及報告 | `tools/performance_motion_report.py` | 繁中、單位、正負號、區間、真實連結與不能判定的事項 |
| 合成測試與獨立核對 | `tests/test_performance_*.py`、`tests/test_heading_duration.py`，各單元 `VERIFY.md` | known-answer、trace、impact、M0、突變；原 cell、集合、指標與統計獨立重播 |

以下是待執行的已知答案判準，並非已通過的測試紀錄：

| 合成案例 | 必須得到的結果 |
|---|---|
| 四點 M–R 夾角同向／正交／反向；單獨移動第四點 | 0／90／180 度；第四點變動應影響角度 |
| 角度摘要直接輸入 0、90 度 | 平均 45 度、時間 SD 45 度（ddof=0）；與濾波測試分開 |
| 相對 xy 為 (0,0)、(2,0)、(0,2)、(2,2) | sample covariance=diag(4/3,4/3)，面積=5.99π×4/3 |
| 已知局部手指運動加由零起始的滑鼠水平 yaw；整體共同平移／固定水平旋轉 | 移除 yaw 後還原局部軌跡；共同平移不影響相對軌跡，固定場景旋轉只旋轉軌跡而不改面積；不要求完整 3D 傾斜不變 |
| 長度數值乘 10；來源 m 轉 mm | 面積乘 100；m² 轉 mm² 乘 10^6 |
| 20 秒舊／新介面；150 秒完整窗／不足窗 | 20 秒陣列與面積在預定容差內一致；150 秒正確 indices／樣本數，不足窗明確拒絕 |
| 成績 10、20、30；單一成績 20 | 平均 20、跨試次 SD 10（ddof=1）；單次 SD 不可估 |
| B 平均 30、C 平均 20 | B−C=10；增加某人的試次數不增加其在群體平均中的權重 |
| 純人間關聯、人內關聯為零的反例；已知人內斜率 | 人間關聯不冒充 βW；FE 斜率與獨立設計矩陣／statsmodels 相符 |
| 重複／一對多鍵、成績為條件粒度、混合試次型態 | 歧義隔離、不膨脹；先聚合動作、不複製成績；違反型態契約明確拒絕 |
| 僅某端點缺值；GridShot 缺重複；margin=null | 各集合獨立；無重複不輸出 0；即使差異不顯著也不輸出不劣性通過 |
| 家族項目不可估、CR1 校正或群聚省略的突變 | 家族項數保持；獨立 covariance／t 區間核對能揭露錯誤 |

數學恆等／陣列相容性建議預先固定 rtol=1e−9、atol=1e−9；統計 oracle 的係數及 covariance 容差各自寫進 SPEC，不依真實結果調寬。角度界限 [0,180] 度、SD 非負、面積非負及單位轉換為計算檢查；追蹤誤差、人體合理活動範圍與濾波適用性仍需方法依據，不以同批資料極值當生理門檻。

突變在暫存副本執行，先 M0，再注入錯誤的 yaw 符號、窗長、單位平方、ddof、配對方向、未置中、群聚省略或把單次當 SD=0。assertion 失敗、errors、exit code 分欄，crash 不算成功攔截。實作證據未執行前不寫 PASS。

## 8. 交付與資料存放

repo 僅保存本計畫、通用程式、方法規格及純合成測試／證據。真實身分、來源檔名、試次、數值、圖、報告、例外與執行證據依既有規則存研究根目錄下新的 `6.Reproducibility` 階段，不在 Git 留副本。

研究區交付至少包含：

- `source_manifest`、成績欄位／標記覆蓋表、`analysis_config`、端點定義及配對／缺失／排除稽核。
- 逐錄製動作指標、逐試次成績、各模型及各 B／C 對比集合、個人條件平均與重複試次摘要。
- 人內係數／covariance／區間／校正、B 對比、診斷、全部固定敏感度及狀態理由。
- 成績—動作人內圖、調整後 partial 圖、B−C 差值圖、逐人重複試次曲線及 SD 圖；GridShot 明列不可估一致性。
- 繁中 `REPORT.html`、PNG／SVG、獨立核對紀錄、版本／環境／工具快照、RUN 指令、輸入前後 hash、輸出 hash 與 seal。

報告依序回答：表現較好時的動作特徵、B 在各任務的成績與動作差異、重複試次成績一致性，以及不劣性尚無法判定的範圍。一般散點不覆蓋調整模型線；partial 圖只顯示實際資料支持範圍。文字區分關聯、條件差異、工程驗收與研究假設，避免因果機制或已證明保有靈活性的敘述。

## 9. 執行界線與完成條件

執行沿用 `.venv-analysis`，不自動安裝／更新依賴；不執行歷史 driver，不覆寫原資料、既有 Excel、SPEC 或封存。方法學習需求留本專案，不擴寫其他專案的 KB 佇列，不代研究者提升 `status.judge`。

目前交付範圍為計畫文件；P0–P5 尚未執行。下一個可執行工作為 P0 的唯讀來源與覆蓋預檢，再落實 P1 各單元規格。缺擊殺數、無 margin、GridShot 無重複，均不阻擋其他可完成分析。

後續整體交付完成條件為：來源與舊封存完整性通過；新增實作與獨立核對通過；所有預定項目均有估計或明確不可估狀態；報告、圖表與重播指令可用。失敗階段保留 INCOMPLETE，重試使用新目錄。實作通過不替代方法核可；本輪不能完成的研究判定須保留在報告中。
