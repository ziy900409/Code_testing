# Asymmetry MVC 學習需求（未寫入 KB）

本輪已 fetch 既有 KB；讀取 `origin/main a5cb69ab9edaba5d951831fd12896ad221bfeb51` 的 AGENTS、STATUS、learner、概念清單與 from-code-verify 佇列。
下列概念尚未建立，status.judge 未取得；不代填理解或方法核可。
KB 現有佇列明限已授權的另一研究專案；本輪程式／合成證據只許存 non2run，因此需求留此，不擴寫外部 KB。

| 擬議概念 | 程式需求 | 卡住的方法項 | 閱讀／證據起點 | KB 位置 |
|---|---|---|---|---|
| mvc-reference-channel-identity | 精確名稱與分母順序；候選字典不等於實際貼點 | VERIFY M1：跨設備通道／肌群 mapping | 同試次通道設定、電極貼點紀錄；固定候選 AST 僅歷史碼證據 | 待建立 |
| mvc-denominator-provenance | 現存表算術與 MVC 計算／適用性分開 | VERIFY M2：MVC 試次、濾波／包絡／最大窗；M3：公式 cache 接受策略 | 原 MVC 計算規格與凍結來源／公式重算紀錄；文獻來源待研究者提供／另行核實 | 待建立 |

## 2026-12-01 計算單元需求

本輪 fetch 既有 KB 並讀 origin/main a5cb69ab9edaba5d951831fd12896ad221bfeb51 的 AGENTS、docs/STATUS、learner、queue 及下列已存在概念頁；judge 皆 null。
只更新本研究的需求，不把其他專案的學習骨架當成本研究方法證據，不擴寫限定 NTSU_Wei-Hsuan 的 KB queue。

| 概念 | 本輪需要的判定 | 卡住單元 | 閱讀／來源起點 | status.judge |
|---|---|---|---|---|
| residual-analysis-cutoff | 原碼 c=.802、二階雙向與各 notch／motion cutoff 的依據及邊界 | filtering、mvc_preprocess | 固定 EMG_function 26–60、367–403；KB 同名閱讀指引，不能替代本研究參數來源 | null |
| rigid-body-cluster-tracking | 靜態虛擬肘參考、marker rows、退化與上臂軸提案 | calibration、segment_frames | Kinematic_function 47–191、555–634、862–1017；同次貼點／靜態姿勢來源未取得 | null |
| euler-sequence-joint-angles | 列軸旋轉、offset 方向、elbow zyx／wrist zxy 的序列與輸出軸 | joint_rotation、kinematic_angles | 固定 193–377；KB 同名指引，研究者須判本研究慣例 | null |
| mvc-denominator-provenance | 原試次順序、lowpass 單點最大、跨試次最大、正式 reference | mvc_preprocess、normalization | non2run_emg_processing 110/167、Find_MVC_max 454–483；實際產出與 frozen reference 另缺 | 未建立／未取得 |
| peak-selection-definition | 六個角運動通道、正負峰、adaptive15／同值／缺峰及正式 search | peak_detection | plotFig_function 411–527；固定閾值 API 只是暫定介面 | 待建立 |
| peak-window-definition | 秒窗、端點、峰時鐘到逐通道原時間、完整支撐 | peak_windows | plotFig_function 335–363、577–610；既有 Cortex 同步決策 | 待建立 |
| spectral-median-definition | 幅度／功率、DC/Nyquist、歷史 grid、完整窗及每列／秒斜率 | spectral_metrics | EMG_function 806–922、992；正式方法／頻譜窗未決 | 待建立 |
| aggregation-levels | 事件／試次／受試者等權的層級、signed negative max | window_summary | plotFig_function 361–407、Statistic_table 86/147；納入／條件來源須補 | 待建立 |
| ellipse-covariance-definition | sample covariance、5.99／2.45 係數及正確軸比所代表的研究量 | ellipse_metrics | gen_function_001 253–303；同名模組的當年解析未證實 | 待建立 |

所有學習需求保持暫定；實作驗收與 candidate 行為核對不填 researcher judge，也不替研究者撰寫概念理解。

## 2026-12-01 整合／統計／比對

origin/main 仍 a5cb69a；既有三份相關概念 judge=null，aggregation-levels 與下列概念尚未建立。只記本研究需求，不擴寫受限定的外部 KB queue。

| 概念 | 需要的判定 | 卡住項目 | 閱讀／來源起點 | status.judge |
|---|---|---|---|---|
| repeated-measures-study-design | 實驗單位、條件與配對、有效試次／缺失、模型／假設／多重比較、效果量與 CI | 正式 aggregation／statistics | 原研究設計／事前分析規格；候選 Statistic_table 的 rm_anova／Bonferroni 僅靜態線索 | 未建立／未取得 |
| comparison-tolerance-provenance | 相同指標／單位／窗的可比性及數值／顯示精度容差依據 | 舊結果正式 pairs 與 numerical comparison | 認證 workbook／sheet／cell、計算精度規格；不能從舊差值回推 | 未建立／未取得 |

整合已知答案與合成 impact 只證明工程／算術；不代寫研究者的定義、理解或方法核可。

task_dispersion 實作：使用者已明確選歷史定義重現並提供Vicon起點與十二資料夾各為不同人的來源事實；不將此記成ellipse／filter／repeated-measures概念judge通過。真實數值與方法限制留研究目錄，KB queue仍不擴寫其他專案。

高面積診斷：`ellipse-covariance-definition` 尚待建立／`rigid-body-cluster-tracking` judge=null；需判定全域向量分散、隨物體轉動座標與幾何／追蹤誤差各代表的研究量。新計算只提供trace／known-answer／impact及研究區探針，不提升judge，不將mouse-frame或短區塊去均值變成正式方法。閱讀起點沿用固定候選的ellipse函式、現有calibration及本次SPEC，外部KB queue不擴寫。

隨滑鼠轉動座標重算：研究者要求以滑鼠座標作診斷並重做分析；heading／plane 兩種座標並列，結果為 PROVISIONAL_DIAGNOSTIC_ONLY。`ellipse-covariance-definition`／`rigid-body-cluster-tracking` judge 仍為 null；需研究者判定研究量是全域相對位置或滑鼠座標下的手指相對位移，不由本次結果代填。
