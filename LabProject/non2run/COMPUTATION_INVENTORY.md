# Asymmetry 計算清單與依賴

## 已執行的角度—EMG—Score 整合（2026-12-03）

本輪已完成來源整合、三組探索關聯、敏感度、報告與獨立核對。規格與續作見 [SPEC](verification/angle_emg_score/SPEC.md)、[HANDOFF](verification/angle_emg_score/HANDOFF.md)；實際數值／來源／seal 只留研究區。

| 程式／證據 | 範圍 |
|---|---|
| `tools/angle_emg_score.py` | 歧義鍵隔離、試次型態正規化、成績粒度對齊、人內置中、B 參考對數比、固定截距／CR1模型與人間描述 |
| `tools/angle_emg_score_run.py` | 上游封存／來源／cell核對、同錄製同窗串接、端點獨立集合、主模型／診斷／逐人移除／固定敏感度、版本與前後hash、M0／突變與封存 |
| `tools/angle_emg_score_report.py` | 個人內描述與部分調整圖、係數／診斷／人間圖、PNG／SVG、繁中HTML及產物驗收 |
| `verification/angle_emg_score/publish.py` | 重出圖與報告；數值表逐檔沿封存複製，不重新選指標或估計結果 |
| `verification/angle_emg_score/verify_report.py`、`inputs.py` | 獨立原成績cell、角度陣列、EMG來源鍵、分析集合、設計矩陣／群聚區間重播及純合成line trace |
| `tests/test_angle_emg_score.py` | 十項合成已知答案與獨立statsmodels判準；型態／全域身分、粒度、缺值獨立性、置中、單位／方向與人內估計 |

沒有修改舊四點角／濾波／EMG處理或封存。正式 MVC 與 Cortex 同步限制保留，方法 provisional，不作因果中介；accuracy／hittcount 新端點現已完成，見下節。下方歷史候選盤點與較早支線的限制仍依其當時範圍判讀。

## 已執行的 accuracy／hittcount 次要探索（2026-12-03）

規格、操作與驗收交接見 [SPEC](verification/accuracy_hittcount/SPEC.md)、[README](verification/accuracy_hittcount/README.md)、[HANDOFF](verification/accuracy_hittcount/HANDOFF.md)。來源與科學數值不進repo。

| 程式／證據 | 範圍 |
|---|---|
| `tools/accuracy_hittcount.py` | 端點獨立集合、逐筆原cell附接、人內變異門檻、原單位效果與人內秩敏感度 |
| `tools/accuracy_hittcount_count.py` | 固定Poisson log-mean QMLE敏感度、個人截距、群聚CR1／t、無offset及非計數率解讀 |
| `tools/accuracy_hittcount_run.py` | 來源鏈／版本／雜湊與定義預檢、既有特徵重用、模型／診斷／敏感度、候選數值重新驗收及新階段封存 |
| `tools/accuracy_hittcount_report.py` | 原始人內與調整圖分開、係數／診斷／逐人移除、Score描述比較、繁中HTML及圖檔／字形／連結驗收 |
| `tests/test_accuracy_hittcount.py` | 八項合成判準；端點缺失、原cell／串接、試次／粒度、置中、單位、已知斜率、獨立OLS與計數score求解 |
| `verification/accuracy_hittcount/verify.py`、`inputs.py` | 實際候選排序、原cell／角度與EMG來源鍵、集合與全部主模型的獨立重播、純合成逐行trace與封存驗證 |

主結果保留Score，本單元是在看過Score後的次要探索；原角度—EMG模型及同批B對照候選不重選、不重算。計分時長／實際分母、正式MVC與Cortex同步的限制分開保留。

## 新增原始 EMG 流程清單（2026-12-03）

十二人原始一致處理、B／M–R 探索的全部程式對照、測試、已提交版本與封存追溯，見 [原始 EMG HANDOFF](verification/emg_cohort/HANDOFF.md)；後續僅條件活動另見 [其 HANDOFF](verification/emg_condition_activity/HANDOFF.md)。各有自己的 SPEC／VERIFY，不能以本文件下方舊候選碼清單中的「沒有新驅動／沒有真實計算」概括當前狀態。
下方仍為固定候選的靜態盤點；新流程並非已證明與當年每份 Excel 同方法、同分母。候選來源證據與新實作／方法適用性分開保存。

2026-12-01；續接 HEAD `adc7dca`；候選 `2ec841e6373529f807b6a1c1b56a57ead5189eef`。
本表為 ai-extracted 靜態碼事實，不是當年產出版本／方法核可；完整 blob、SHA-256、函式與 call 行號見 `verification/computation_inventory/SOURCES.json`。
原碼數值參數與算式見 NUMERIC_PARAMETERS.json；路徑／測試／時窗賦值的遮蔽 locator 見 OVERRIDE_LOCATORS.json（locator 候選不等於已證明覆蓋缺陷）。候選 statistic.R 為空 bytes，另存 SUPPLEMENTAL_SOURCES，不能作為統計方法定義。
只用 git show／AST，未切換歷史分支；以下「行」均指固定候選。沒有真實訊號、識別或衍生量。

## 任務與輸出

| 任務來源 | 使用的計算／輸出 | 來源定位／差異 |
|---|---|---|
| non2run_LargeFlick_main | 滑鼠平面橢圓面積、指間／指節角摘要、校正關節 Euler 角、角速度／加速度、iMVC 均值／最大、每秒均值斜率、頻譜中位數斜率 | 284–515；另算 distance 但無後續讀取；此版本沒有呼叫 plot_arm_angular；不能由檔名推定全部任務 |
| non2run_SmallFlick_main | 同上主要運動學／EMG 摘要 | 251–482；另有 133 的 find_peaks_cwt 測試片段，沒有正式指標鏈證據 |
| non2run_Spider_main | 上述摘要加正／負角速度、角加速度峰及對應 EMG 窗 mean／max | 242–510、695–965；含兩套儀器及後段測試覆蓋 |
| non3run_LargeFlick | 多任務／兩套儀器分支、上述摘要與峰窗 | 263–531、745–1016；不是可直接執行的單任務入口 |
| non2run_emg_processing | 原始 MVC 低通包絡輸出，每試次各欄單點最大，再跨試次最大 | 110、136、167、193；不是 RMS 最大窗 |
| Statistic_table | 按明列條件／受試者篩選後等權平均、後續重複量數／posthoc | 86、147；統計不在本次執行範圍，群組納入／排除仍需外部設計證據 |

## 計算單元（依依賴排序）

| 單元（新介面） | 歷史來源定位 | 依賴／既有證據 | 缺口 | 預定驗收 |
|---|---|---|---|---|
| filtering：butter_sos、zero_phase | EMG_function 367–403；Kinematic_function 996–1000；driver 263、745 | 每通道已驗證時鐘／fs；尚無濾波驗收 | c=.802 原由、notch 依據、原套件預設邊界未確認 | 解析增益、BA filtfilt、脈衝位置、Nyquist／padding 拒絕 |
| mvc_preprocess：rectify、moving_stats、trial_maximum、across_trials | EMG_function 130–226、454–483 | filtering；mvc_reference 只驗表 | 實際 MVC 試次、缺失、時間標籤、跨設備同等性 | 小陣列／平台／脈衝／正弦，單點與窗最大鑑別 |
| calibration：cluster_basis、transform_point、virtual_marker、zup_to_yup | Kinematic_function 555–634、862–946 | 原標記座標／長度單位 | 靜態參考、p1_all 第 6 列、當年姿勢來源；無 EMG 係數校正來源 | 已知旋轉／平移、逆轉換、距離／手系、退化拒絕 |
| segment_frames：arm_frame、forearm_frame、hand_frame | Kinematic_function 47–191 | calibration＋動作低通 | arm 額外 cross 產生退化；提議修正須研究者 judge | 已知三軸、SO(3)、旋轉共變、退化／缺點拒絕；候選缺陷另驗 |
| joint_rotation：relative_rotation | Kinematic_function 193–232 | 有效 segment／靜態 frame | 只有 proximal offset 分支返回零矩陣；正式 offset 選擇待決 | 恆等、靜態抵消、非交換轉動、共同旋轉不變 |
| kinematic_angles：angle_between、euler_angles | Kinematic_function 235–377、796–858、1019–1072 | joint_rotation／已明確選取的點向量 | 四點 included_angle 被後行覆蓋；Euler 內／外旋及座標意義待判 | 0／90／180 度、四點鑑別、SciPy 重建、gimbal lock 拒絕 |
| normalization：diagnostic_percent | driver 470、953；mvc_reference／loading 已驗 | 分母及唯一精確通道對應 | 正式 reference 尚不可用 | 合成比例／順序／零分母拒絕；結果永遠 diagnostic_only |
| peak_detection：local_peaks | plotFig_function 411–462、465–527 | 已截取且有限的角速度／加速度 | 自適應 15 峰／100 次／同值刪除／缺峰無正式方法 | 固定明示閾值的正負峰／平台／同值／端點；不自動取代歷史選峰 |
| peak_windows：peak_windows | plotFig_function 335–363、577–610 | 已證明共同時間軸、逐通道原時間；peak_detection | emg_table 固定 ×10／±50、邊界未寫入 np.empty；無秒窗依據 | 半開秒窗、不同 fs／原點、完整支撐、同值峰／邊界拒絕 |
| spectral_metrics：spectral_median、linear_slope | EMG_function 806–900、922、992 | native 帶通→notch→歷史 Fourier 重取樣→獨立完整窗 | 歷史累加幅度非功率、N2 grid 與實際 FFT 長度不符、尾窗沿用 N；slope 是每列而非每秒 | 已知 FFT bins、幅度／功率鑑別、非 2 次冪、零能量拒絕、斜率時間尺度 |
| window_summary：describe、block_means、event_summary、group_means | driver 341、407、493、515；plotFig 361–407；Statistic_table 86、147 | 明列時窗／單位／分組 keys | 峰負值 max 並非幅值 max；群組權重／納入規則待決 | 手算均值／ddof=0、mean-of-means／max-of-max、尾窗與缺值拒絕 |
| ellipse_metrics：ellipse_metrics | gen_function_001 253–303；同名 gen_function 有解析歧義 | 明列平面座標 Nx2 | 5.99 與 2.45² 不同；historical r 用分量距離非半軸比 | 對角 covariance、平移／旋轉／尺度、退化拒絕；r 舊式僅診斷 |

## 處理順序及界線

EMG_processing：每通道原 fs → 二階 Butterworth bandpass [20/.802,450/.802] Hz → 依格式順序串接二階 bandstop → abs。
lowpass 分支在原 fs 以二階 10/.802 Hz 雙向低通後才 Fourier resample；moving／RMS 分支對已整流且 Fourier resample 的訊號計算窗。
參數的字面值與分支順序可由碼取得，研究適用性未取得；本次新 API 不含研究預設、不重取樣、不製造新時間欄。
EMG_function 模組 overlap=.5，函式預設=.95；內層 step=int(W*(1-overlap))，外層預配長度卻用資料長度清單的 shape。這是候選矛盾，不據此選正式窗。
csv／c3d notch 清單依固定 blob 保存為數值參數 metadata；若任一 cutoff ≥ 單通道 Nyquist，明確拒絕，不移除該 notch。
動作的手指／平面分支先 10/.802 Hz；上肢分支先重建虛擬肘，再 6/.802 Hz，並非同一濾波流程。座標輸入長度單位沿用來源；目前不能把數值一律標 mm。
校正是叢集局部座標重建虛擬標記及 static offset；沒有來源授權做 EMG 基線或感測器係數校正。
各候選 task driver 的 distance 與 ellipse 回傳 r 只有 Store、沒有 Load；見 UNUSED_INTERMEDIATES.json。distance 不列成新研究輸出，ellipse ratio 的新／舊式只為合成方法診斷，不新增正式指標。
原角微分 adapter／timing 驗收只涵蓋既有平滑小角定軸與時間縮放，保留其限制；本輪不重寫或擴稱任意角動作驗收。
峰搜尋 formal task window、EMG 秒窗、頻譜主窗及分期映射未定；新局部峰偵測只提供可傳參數的暫定介面，歷史 adaptive selector 只靜態盤點。
所有單元為純計算／diagnostic_only；沒有新科學驅動、不重算真實 iMVC、不跑十二人／統計；start-1、analog index/fs、t_EMG=t_C3D-T 不變。
KB origin/main a5cb69a 已讀；已有相關概念 judge=null，其他概念未建立。學習需求留本 repo，不修改限定其他專案的 KB 佇列。
