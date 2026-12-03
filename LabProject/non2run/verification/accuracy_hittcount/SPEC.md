# accuracy／hittcount · 次要探索分析事前規格

本輪在已看過 Score 結果後展開；方法 provisional，不替研究者簽核。驗證根沿用 verification。既有未提交工作不修改。所有真實數值與文件只寫研究根全新階段，失敗留 INCOMPLETE，重試另建。

## 來源、定義與分析集合

依指定三階段的 seal、run 狀態、驗證 PASS 及交互 seal 引用選輸入，非日期排序。逐檔驗 manifest；重新驗目前原始來源 SHA256。只有 All_Score.xlsx 可在 bytes 不同但完整原 cell/value/type/cache/location 完全相同時通過指定例外；其他變更拒絕。結束再驗來源與上游。

重用已驗正式任務窗 M–R 三維平均夾角（度）、十二人一致原始 EMG 任務 RMS 與既定前三肌群。u=M2−M1，v=R2−R1，不呼叫舊 included_angle。不重算訊號、不重選候選、不重跑夾角–EMG；B 主要條件對照及既有 Score／B 模型、圖表逐檔保留來源或原樣重用。

鍵為全域 subject×task×condition×capture_trial，正整數契約；原成績試次、staging_trial、capture_trial、trial/job_id 與所有來源證據並存。依已驗 score_source 的分頁／列對原始 cells 作一對一重播，另交叉核對 capture 政策與來源鍵。任何歧義隔離，不能膨脹。

各端點分別建立 A：angle+endpoint；C：angle+emg+endpoint（每次一肌群）；不按 Score 或另一端點篩選。每人至少兩筆才進模型，逐筆記缺值或排除理由。若成績粒度為條件，先以同一完整錄製集平均特徵成一列，不複製成績。

原欄名 hittcount 保留，不改名 hitcount。保留 accuracy／hittcount 原值、cell、cache、type、number_format；只有直接來源或研究者證據才確認定義、方向、分母與時長。百分格式只是顯示尺度證據，非成功／失敗定義。沒有分母不反推。不以20／150秒作 scoring exposure。

## 估計對象與選擇規則（先於本輪關聯結果固定）

端點定義字典先封存於預檢；記錄已確認與未決。若只有連續 accuracy 數值且無已驗成功／失敗分母，不擬合二項模型；先記尺度、邊界比例、天花板及變異。hittcount 的整數性／非負性不能獨自確認計數對象；定義未決不宣稱命中率或計數比、不用 Poisson／offset。若後續有確認新定義，另建規格與階段，不追改本輪。

本輪通用主估計為原始數值的精簡線性投影，非機率或計數生成模型：
A: y_it = alpha_i + beta_theta*(theta_it−mean_i(theta)) + gamma_condition + error_it。
C: y_it = alpha_i + beta_theta*theta_W + beta_e*(e_it−mean_i(e)) + gamma_condition + error_it。
e=log2(RMS/B_ref)，B_ref 是原封存每人×任務×肌群有效B錄製RMS等權平均，不按新端點重算分母。個人內中心化在每個有效模型集合各自重算；個人均值另表，人間效應不與個人截距同放。
條件 B 參考；受試者是獨立單位，試次是重複量測。固定截距吸收不隨試次改變的人間差異。原值不翻方向；定義未知時只解釋「欄位數值差」，不能說表現提升。
OLS 係數、受試者群聚 CR1、t(G−1) 95%CI，沿已驗 fit_within；不增加隨機效應。CR1 有限樣本近似，小群組仍有限制。
至少6人、每人2筆、有B與非B、滿秩、正殘差df、VIF<20、標準化設計condition number<1e8。端點無人內變異或調整後無變異記 NOT_ESTIMABLE。模型不因p值切換。
A 固定6項（accuracy四任務、hittcount兩任務）；C 固定18項（六組×三肌群）。Bonferroni p與家族同時95%CI，無法估計不縮小家族。與既有 Score A=4、B=12、C=12 家族分列，非重新確認性成功機會。非推論性條件描述及人間描述不加入這兩家族。
效果以每1度／5度、EMG每增加10% RMS（beta_e*log2(1.1)）原欄位單位差及95%CI表達。只有確認百分尺度才稱百分點；原計數差、計數比、命中率嚴格分開。點對點圖只描述不加調整線；部分迴歸圖線限實際殘差支持範圍，區間是斜率CI、非預測區間。

## 診斷、敏感度與驗收

逐端點 EDA：n人/n筆、缺值、範圍、零、整數性、mean/variance、邊界、各條件與人內變異；未知邊界不假定。保存全係數/covariance、rank、VIF、角度–條件重疊與部分殘差範圍、擬合值越界、殘差／QQ／leverage。
固定逐人移除、同一完整集之條件平均、Vicon/Cortex分層、既有EMG historic_notch／edge_trim／flatline敏感度；另對端點做人內秩變換線性敏感度（midrank，人內排序、只作方向診斷，不替代原單位效果）。少於6人或不可辨識保留狀態。
C 同集不含EMG的基礎模型僅描述 SSE；不能因係數縮小／SSE下降推中介或因果。Score／accuracy／hittcount可能同計分過程，非三份獨立佐證；不以顯著與否差別宣稱效果不同。
合成必驗：唯一串接／歧義隔離／混合型態trial／不膨脹／條件粒度、端點缺失獨立、人內置中、單位及方向、已知斜率、純人間反例、statsmodels獨立設計與CR1/t oracle。新增函式以實際合成突變檢查漏端點過濾／錯單位／省群聚等，crash不當PASS。
真實資料另以 openpyxl 獨立重讀端點 cell，獨立枚舉集合、設計矩陣及 statsmodels 重播所有主模型；全部PASS才封存。PNG/SVG字型含中文、U+2212負號、下標；檢查字形警告、PNG非空、SVG/XML、HTML全部本地連結。報告繁中並先回答A/C、Score比較與穩健方向。

## 關聯結果前的研究者補充（覆蓋上文未決定義，原預檢不覆寫）

研究者確認四任務 accuracy=100×擊殺數／開槍數，皆以百分比儲存；hittcount=擊殺數，原欄名不改。accuracy 越高是此比值較高，hittcount 越高是擊殺數較多；不能把它們視為彼此獨立的佐證，亦不代替速度或綜合表現。原始開槍數未取得，禁止反推。計分時長仍未確認。
accuracy 主模型是百分點線性條件平均投影，不假設二項分母或常態同方差誤差；檢查0/100邊界、殘差及擬合越界。hittcount 主模型為原始擊殺數差的線性投影，群聚穩健區間不要求Poisson等均變異。原始值非負整數、零值、離散程度在預檢保存；不依p值選擇分布。
新增預定 hittcount 敏感度：Poisson log-mean QMLE（單人固定截距、B參考條件、angle_W及每次單一emg_W），log(mu)=alpha_i+gamma_condition+beta_theta*angle_W(+beta_e*emg_W)。受試者群聚 sandwich，CR1=G/(G−1)×(N−1)/(N−K)，t(G−1)區間；非等均變異仍以群聚sandwich處理。係數指錄製擊殺數條件均值的log比，沒有offset，不稱命中率或每秒擊殺率。需非負整數、每人總數>0、設計滿秩、同樣本門檻、收斂及有限covariance；保留Pearson dispersion與score殘差。只作固定敏感度，不另挑顯著p值。
新計數模型以手算已知log(2)斜率、獨立scipy score-equation求解、statsmodels GLM群聚covariance核對；原模型以獨立statsmodels OLS重播。比較家族維持A=6、C=18，敏感度不作另一次成功機會。

## 未決事實與方法依據

待補：原始每筆開槍總數、原始成功／失敗／目標總數及實際計分起迄。已確認公式與尺度以本節補充為準，不把歷史預檢未決狀態冒充當前狀態。
正式MVC未建立；e不是%MVC；Cortex延遲／漂移無紀錄；儀器、個人、批次不可完全分離；同批B對照選肌群保持探索性。
方法學習需求：小群組推論、界限端點的線性投影、條件調整後估計對象。KB既有佇列僅收別專案，沿前輪決定不擴寫、不代研究者judge。
參考：statsmodels 官方 cov_cluster 及 get_robustcov_results（CR1校正及groups−1 t）；KovaaK官方 PerformanceFiles 僅說明可有射擊／傷害等不同欄位，不能據此認定本實驗匯出定義。
