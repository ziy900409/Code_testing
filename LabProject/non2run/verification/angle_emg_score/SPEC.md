# 中指—無名指夾角、EMG 與成績整合 · 執行前規格

## 來源、串接與分析單位

驗證根沿用 verification；方法 judge 未取得，保持 provisional，不代研究者簽核。
依 sealed 來源鏈選取已驗 M–R 全任務角度、0327 分頁身分與 capture 政策、十二人一致原始 EMG 重算、獨立 PASS 驗證及 B 對照通道確認。排除歷史八人摘要。
先驗全部上游 manifest；重讀 All_Score 與0327、比對儲存格，原始科學來源重算 SHA256；結束再驗上游與來源。
來源預檢增量（本輪關聯結果前）：目前All_Score的bytes hash與上游不同，480列全部原cell/value/type/cache/location逐項完全相同。只允許此指定成績檔經exact-cell-equivalence閘門使用目前bytes，保存新舊snapshot與未知改變原因；其他來源hash變更拒絕。cell有差異亦拒絕，須另做配對稽核；不把檔案byte變更誤稱上游bytes完全不變。
鍵為全域身分×task×condition×capture_trial；job_id 為錄製外鍵，必須交叉核對完整 motion path/hash/start/duration。不得只依 job_id 或別名合併。
score_trial、staging_trial、capture_trial、工作簿/分頁/列/原cell、來源path/hash各自保留。
試次索引沿既驗positive-trial契約：ASCII正整數文字與整數轉為同一鍵；bool/浮點/非ASCII拒絕，原trial欄不覆寫。混合表示的重複仍隔離。
Cortex GridShot 沿既有唯一分期試次重錄政策；LargeFlick/SmallTrack B 的score 1–3連capture 1–3，staging原值保留。其他沿已驗capture政策。
重複鍵/一對多/多對多整個歧義鍵隔離；未匹配與衝突逐筆記錄，不猜配、不擴張筆數。
實際工作簿若有逐試次成績，保留試次重複量測；若只有條件分數，所有配對特徵先在同一有效錄製集合等權平均成條件列，分數不可複製。
獨立建立 A 角度–Score、B 角度–EMG、C 三者完整集合；不以另一端點缺失裁減其他集合。缺失不填零。
角度使用已驗正式窗時間平均：GridShot150秒，其餘20秒，M2−M1與R2−R1三維acos角，度。僅描述SD，不新增假設。
舊 Kinematic_function.included_angle 的四點分支被三點向量覆寫；不呼叫它，重用有獨立atan2 oracle的封存角度。
Score 研究者本輪確認四任務越高越好：score_better=Score，公式 identity；單位為工作簿原始分數單位，演算法及實際計分時長未確認。不能稱20秒表現機制。

## EMG 指標、公式與模型（看本輪關聯結果前固定）

沿 B 對照封存 candidate_ranking 的前三名，同批資料驅動選擇，非獨立確認。僅任務 RMS 振幅一族，不另挑結果。
RMS=sqrt(mean(filtered_signal²))，沿十二人原fs二階Butterworth[20/.802,450/.802]Hz雙向pad15、原任務窗，不重算/改法。
每人×任務×肌群 B_ref=所有有效B錄製RMS等權平均；e=log2(RMS/B_ref)，不加常數。固定增益/單位倍率在人內抵消，不是%MVC。
B_ref<=0/無有效B/原單位人內不一致拒絕該指標；保留原RMS及單位，不混合肌群。
分析前每個集合各自計算 xbar_i=該集合個人平均、xW=x−xbar_i；明列個人均值與儀器。B參考條件dummy I/DA/HS。
A: Score_it=alpha_i+betaW*thetaW_it+condition+error。
B: e_it=alpha_i+betaW*thetaW_it+condition+error；每次一肌群。
C: Score_it=alpha_i+betaTheta*thetaW_it+betaE*eW_it+condition+error；每次一肌群。
受試者固定截距直接吸收人間固定差異；thetaB/eB與截距共線，不把它們硬塞同一設計。另存個人均值表、人間散點及人間描述斜率（個人為單位、加儀器dummy，OLS t區間），與人內估計分開且不作主要證據。
選擇FE可避免小樣本隨機截距variance/optimizer問題；不依p值選擇模型。沒有隨機效應收斂宣稱。
OLS點估計；CR1=[G/(G−1)]×[(N−1)/(N−K)]×(X'X)^−1 sum_i(Xi'ui ui'Xi)(X'X)^−1，t(G−1)區間與p。
至少6人、每人至少兩有效觀察、有B及非B、正residual df、滿秩；無殘餘變異/調整VIF>=20/標準化設計condition number>=1e8則NOT_ESTIMABLE並保留描述。
每1度與5度報效果；B另轉每5度RMS倍數，C另轉每10%RMS增加的原分數差。原單位係數保留。
95%區間尊重受試者群聚；CR1在群組很少時仍為近似，不能當確認性證據。
固定主要比較家族 A=4、B=4×3=12、C=4×3=12；報Bonferroni p及家族同時95%區間。非可估者不縮小家族。

## 診斷、敏感度與交付驗收

保存設計rank、residual df、VIF、角度被條件解釋比例/殘差範圍、殘差/QQ/槓桿值、原始範圍、人內/間均值、群聚covariance與全部係數。
逐人移除重估同一模型，全部狀態/係數/方向列出；按Vicon/Cortex分層，少於6人僅描述。儀器與人員/批次不可分離，不稱完全校正。
另固定條件層等權彙整敏感度，以及原規格historic-notch/去邊0.5秒/排除既有flatline旗標的EMG敏感度。所有變化與納入集合列出，不按結果選版本。
C完整集合另估不含EMG的同樣本基礎模型，僅記描述性in-sample SSE差；不以係數變小宣稱中介，不以訓練誤差下降宣稱預測改善。本輪不做正式增益驗證。
圖：各任務流程計數；個人面板人內置中散點（顏色=條件、不同人分開）；模型調整partial圖另圖；主係數/95%CI；殘差/QQ及逐人移除。
不在未調整散點覆蓋調整模型線；partial線只畫實際partial支持範圍，不是個人預測帶；PNG+SVG。
合成必要判準：打亂列不改串接/歧義鍵無膨脹、condition分數不複製、各集合缺失互不影響、個人中心化和=0、純人間關聯不冒充人內、單位倍率抵消、Score高低方向轉換、FE/CR1與獨立statsmodels相符。
合成先跑已知答案與獨立oracle，再M0及突變（錯key/不置中/比值倒置/方向錯/忽略群聚）列pass/fail/error/exit，crash不算kill；全部證據放新研究stage，不重跑舊驗證產生器。
所有來源值/個人資訊/數值/圖/報告/真實錯誤只進研究根6.Reproducibility唯一新stage；repo只含通用程式/規格/合成測試。輸入前後hash不變、舊seal不變、失敗留INCOMPLETE、成功seal；保存工具快照/版本/環境/參數/RUN.ps1。

方法參考：statsmodels cov_cluster 官方文件（small-sample correction）與 get_robustcov_results（groups−1 t推論）；只是實作參考，不替研究者核可小樣本方法。
https://www.statsmodels.org/v0.14.1/generated/statsmodels.stats.sandwich_covariance.cov_cluster.html
https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html
