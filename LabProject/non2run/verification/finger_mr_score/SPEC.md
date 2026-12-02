# 中指–無名指 M–R 更正與內部簡報 · 執行前規格

基線 0b106ae；研究者本輪更正：u=R.M.Finger2−R.M.Finger1，v=R.R.Finger2−R.R.Finger1。
舊I–M程式/證據/研究封存全留作歷史，不改名冒充M–R，不沿用其手指有效性或結果。這是看過I–M結果後的定義更正再分析，不稱獨立驗證或新資料確認。
KB及方法judge沿用同一session既讀狀態，不代填；內部簡報圖採繁體中文、16:9、PNG與向量PDF，真實值只寫研究目錄新階段。

## 1. 科學與來源介面

新純單元 tools/finger_mr_angle.py 提供 locate_four/window_four/analyse_four，形狀/時鐘/拒絕契約沿用已驗I–M adapter，roles固定M1,M2,R1,R2完整名稱。
Vicon僅加原生RMD1/RMD2/RRG1/RRG2白名單；來源為固定2ec841e的gen_function_001.py:15 literal，hash沿用finger_angle_score/SOURCE_EVIDENCE。
四點必同一motion SHA、原錄製索引及clock；手指R.M.Finger2不是滑鼠M2。角色交換/跨來源/零向量/非有限/負residual/短窗/廣播錯配拒絕。
先start−1截正式[S,S+20)，再四點逐座標二階Butterworth低通10/.802Hz、sosfiltfilt odd pad9，再建u/v並呼叫既驗angle_between；degree [0,180]，主時間mean、次時間SD(ddof=0)。
不使用歷史included_angle、不執行歷史driver、不重建手指；3D節段夾角不稱純外展。
來源配對/分數cells/公式/cache/score-capture-staging標籤與Motion_File沿用已封存正式配對；重新驗seal、來源hash與同一key全集，MR四標記逐試次全新預檢，忽略I–M舊READY判定。
預檢可存未濾波20秒window cache及原index；計算沿用cache，獨立oracle重讀原C3D用另一個stack/index路徑及BA/scalar atan2核對raw/residual/filter/角度。
來源代表按每儀器完整配對motion相對路徑字典序第一個；若失敗不得換另一個湊成功；代表及獨立核對先於全批，代表/批次逐array及metric bytes一致。

## 2. 統計與納入（M–R結果前固定）

不改已凍結finger_angle_statistics/SPEC的估計法、normal Wald CI、單一BFGS/REML、產品調整敏感度或三項/六項Bonferroni家族。
同一有效角度–Score試次等權平均成每人每條件；每格至少一試次、四格完整、至少三人。accuracy/hitcount缺值只阻擋自身endpoint。
新cohort_sets必從全部原選定subjects出發列INCLUDED/EXCLUDED；整人缺Score也必列，修復舊excluded_subjects只巡訪有效表的漏列。
報告所有人數/試次數由實際集合產生，不硬寫12；缺值/無效MR造成的集合改變與定義更正分開，不依p值排除或換模型。
主問題是beta_W；beta_B描述人間差異；Score/accuracy/hitcount可能非獨立。Heading僅連同motion SHA及原窗之既封存primary，按新有效配對集合等權平均。
EMG/MVC既有儲存QC/缺件可按不變來源/hash/窗引用，標記定義更正不授予%MVC可用性；不重做不必要的舊證據產生器或改同步。

## 3. 已知答案及驗收

角度：0/90/180；只移第四點改變；共同旋轉/平移/正尺度不變；SciPy cosine distance與BA+atan2 oracle。
六個合成指標點明列I、M、R方向不同，M–R與舊I–M必產不同答案；RRG名不能猜RRD，不准回退I標記。
納入：整人無Score、缺一條件、重複trial、打亂列；獨立Decimal平均/既有REML profile/GLS核對，未修改統計單元不重跑舊mutation產生器。
新plot_stats.effect_band(x,b,se,family)回beta*x與normal Wald斜率不確定性帶；負x需交換端點、x=0帶寬為0；不是個別預測區間。
主圖1：人內中心化44或實際cells散點、主模型線/95%斜率帶；右側主/產品調整斜率CI。調整線不畫在未調整散點上。
主圖2：I/B/HS/DA個人配對與平均/既驗Cousineau–Morey95%CI；旁列六個Bonferroni同時95%差值CI，兩種CI清楚區分。
主圖3：accuracy/hitcount/heading分面，每單位各自座標；三項關聯之Bonferroni家族同時95%CI（單項98.3333%）；不混成同單位。
附圖：匿名逐人raw angle–Score面板、模型residual/QQ；不對每人四點新增檢定。所有圖/資料/講稿由封存指標產生，輸出標M–R與實際n。
圖中band/CI端點及圖data逐項與封存模型/contrast/table比對；PNG/PDF成對，字型用已安裝Microsoft JhengHei，不安裝依賴。
新單元先合成checks/參考判準，再M0/mutation(assertion/errors/exit兩欄、扣M0 reds，crash不算kill)、trace/impact/VERIFY；舊證據逐bytes保持。

## 4. 方法項與交接

| 項 | 決策 | 替代 | impact | 概念／judge | 判定 |
|---|---|---|---|---|---|
| M1 | 研究者更正M–R四點 | 舊I–M | 合成六點impact，真實差異僅研究區 | marker-segment-angle/未建立 | 定義按研究者；生理與方法暫定 |
| M2 | 同原處理與統計，重做MR有效集合 | 沿用I–M READY/結果 | synthetic membership checks | repeated-measures/未建立 | 暫定，不依結果調整 |
| P1 | 模型斜率CI、CM與Bonferroni CI分列 | prediction band/未校正顯著星號 | synthetic plotting checks | uncertainty-display/未建立 | 暫定；標示清楚 |

所有來源/真實例外/參數操作/數值/圖/報告只在研究root新階段，console僅一般狀態。舊成功與INCOMPLETE全保留，重試引用前次hash。
更新三份交接；UTF-8/資料隔離/新舊封存/來源與index/commit bytes通過後只commit本輪，原staged/unstaged保留，不push。
