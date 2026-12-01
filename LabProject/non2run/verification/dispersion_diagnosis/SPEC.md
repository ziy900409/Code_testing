# 高分散面積診斷 · 事前規格

2026-12-01；基線 b2baac34446cdd4b203c9a5019a52ae12d8288cf，初始工作樹乾淨；原科學程式、統計與封存不改。
研究者指定的身分／條件只寫研究階段 request.json；repo 的合成證據不含真實識別或數值。
先以封存 trial 指標重現使用者所指條件平均，已確認等權 mean 可重算一致。診斷不新增排除、插值、窗長或正式統計。

## 假設與固定探針

| 順序 | 可反駁假設 | 固定探針／預期區分 |
|---|---|---|
| H1 | 少數高試次拉高平均 | 各試次面積、占三次總面積比例；全三次皆高與單次拉高分開 |
| H2 | 相對位置有慢漂移／多位置狀態 | 全20秒／固定1、2、5秒block covariance partition、時間著色軌跡與相對x/y序列；區分段內分散與段均值變動 |
| H3 | 標記追蹤／跳點 | 重讀兩標記XYZ與residual、逐樣本位移、滑鼠標記間3D距離；不以零推定missing，不憑單一峰值認定錯標／硬體成因 |
| H4 | 程式處理或座標表達 | 原來源／20秒indices／units／native mapping／BA濾波重驗；原始與濾波area；若滑鼠三點可用，再作mouse-frame診斷，與全域XY結果明確分列 |

對照固定為指定個體全部四條件，及相同條件所有其他受試者的既存結果；不依診斷結果挑漂亮對照。
1／2／5秒只作預先列明的診斷分段，正式結果仍為原20秒。不把各段或訊號樣本當獨立受試者，不重跑p值。

## 新介面與已知答案

`covariance_partition(data, groups)`：NxD、N>=2且finite；groups長度N；sample total covariance＝within scatter/(N−1)+between weighted-centroid scatter/(N−1)。
回傳三份matrix與trace比例；比例指總變異(trace)，不是橢圓面積百分比；不可把determinant面積直接相加。
`step_lengths(points)`：Nx3，逐樣本Euclidean displacement；不自動乘fs、不指定生理異常閾值。
`pair_distances(points,pairs)`：NxMx3，每個明列pair每幀3D距離；缺值明確拒絕，不skipna。
`body_relative(mouse1,mouse2,mouse3,finger)`：各Nx3，逐幀重用已驗cluster_basis，回basis@(mouse2−finger)。兩個面內分量為rows[0,2]；全域XYZ與body XYZ皆保存，不冒稱正式解剖座標。
若額外滑鼠標記缺失或三點退化，mouse-frame探針標UNAVAILABLE並保存原因，不刪壞幀或換別的標記。

| 手算／獨立答案 | 期待 |
|---|---|
| xy=(0,0),(2,0),(0,2),(2,2)，groups=0,0,1,1 | total=diag(4/3,4/3)、within=diag(4/3,0)、between=diag(0,4/3)、between trace share=.5 |
| 共同平移／列重排 | 三份covariance不變，within+between=total |
| (0,0,0)→(3,4,0)→(6,8,0) | 每步長5，距離單位沿來源，不變成速度 |
| 3D剛體旋轉／平移 | mouse pair距離不變；已知mouse局部相對向量不變 |
| mouse=(0,0,0),(2,0,0),(0,1,0)，finger=(.5,-1,0) | body vector=(1.5,0,-1)，共同z旋轉0/30/60/90度後仍相同；global XY可變 |

## 驗收及判定界線

新純計算依已知答案、line trace、合成impact與M0後暫存mutation驗收；assertion／errors／exit分欄，errors不算kill。原函式與舊產生器不重跑／覆寫。
真實資料重讀、原始值、每步訊號、圖、來源hash與診斷數字只存研究根目錄的新階段；舊成功與INCOMPLETE逐bytes保留。
可給因果結論僅限已量測的程式／數學貢獻；真實動作、重新握持、錯標或硬體成因需外部紀錄，不由橢圓或NaN旗標單獨認定。
mouse-frame與去除block均值的反事實只作診斷；不升格正式方法或代填KB judge。相關concept沿用rigid-body-cluster-tracking／ellipse-covariance-definition的null／未建立狀態。
