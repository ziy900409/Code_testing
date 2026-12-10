# 分段及規則診斷 · 事前SPEC

2026-12-09；來源：上層 IMPLEMENTATION_PLAN.md／PARAMETERS_PROPOSAL.json；程式基線3633099。本單元只處理同錄製的既有速度及mask。
先寫本規格與已知答案，再於scratch證明檢查鑑別性，最後實作production；SPEC_REFERENCE.json只涵蓋stage／compare手算契約，不聲稱整條管線的獨立參考。

## 1. 介面及符號

| 函式 | 固定輸入／輸出 |
|---|---|
| stage_masks(speed,fs,threshold,minimum=.1,gap=.05,offset=0) | 非負有限1D速度；回masks:{raw,after_gap,final}、change_masks、stages三列與counts |
| compare_masks(a,b,fs,offset=0) | 等長非空0/1或bool mask；回不一致數／秒／比例、兩狀態Jaccard及退化狀態 |
| segment_overlap_graph(a,b,fs,offset=0) | 同狀態正長度全部重疊邊；回components與counts；原始索引半開 |
| rule_grid(speed,fs,thresholds,minima,gaps,baseline_minimum=.1,baseline_gap=.05,offset=0) | 回summaries與comparisons；不回所有密集mask |

fs為正有限Hz；offset為非負整數原始速度區間起點；曝光D=len(speed)/fs，不補位置末尾沒有速度的區間。
速度分類嚴格v>T，等號低速。先合併內部低速缺口duration<gap−1e−12，再去除移動島duration<minimum−1e−12；各一次、等長保留、窗首尾不合併。
stage摘要的中位數合併所有保留移動區間，不平均片段中位數；無移動中位數null。
counts保存gap新增、minimum移除、新增後又移除及最終低速數差；最後低速數差=移除數−新增數。
compare的空聯集Jaccard=null／ABSENT_IN_BOTH；全低速／全移動另標退化，不給方法PASS。
graph分量分ONE_TO_ONE、SPLIT_IN_B、MERGED_IN_B、COMPLEX_REPARTITION、ONLY_A、ONLY_B；只有ONE_TO_ONE算B−A邊界delta；碰窗相應邊界null，持續時間差是窗內可見長度差。
固定完整T與秒數網格；基準格必須存在，排除其自身後，每T替代規則只對基準比較。不讀Score、不選門檻或子集。

## 2. 已知答案及工程界線

| 案例 | 事前預期／來源 |
|---|---|
| [0]20格+[10]20格，fs100、offset13、T5 | 比例.5、中位10、曝光.4，片段原始邊界13/33/53；手算 |
| [10]9格+[0]4格+[10]9格，fs100 | gap後及最終22格移動；步驟不能交換 |
| 移動10格、低速5格、移動10格，fs100 | 等於min保留，等於gap不合併 |
| 移動50格速度10、低速20格、移動20格速度30 | 移動中位10；不是片段中位數平均20 |
| A=[1,1,0,0]、B=[1,0,1,0] | 不一致2/4；兩狀態Jaccard各1/3 |
| A=B且全低速 | moving Jaccard null；low_speed Jaccard 1；退化 |
| A=[10,30)、B=[12,32)、fs100 | ONE_TO_ONE開始／結束+.02秒、持續時間0；手算 |
| 一段對兩段；分離無重疊；邊界僅相接 | SPLIT／ONLY_A及ONLY_B；零長度不是邊 |
| fs100與200、非零offset、空狀態 | 秒數不round，總長完整、空狀態不填1；scalar oracle |

純量比例／時間及確定性彙整atol=1e−10；整數、mask、邊與分量完全相同。比例[0,1]、速度非負、時間非負，非有限或無效輸入拒絕。
oracle為逐元素Python掃描、statistics中位數、朴素全重疊邊與圖遍歷；舊production只作額外回歸對照，不當唯一oracle。
工程M0及突變分checks／repo assertions、errors、exit列出；crash不算kill。wrapper共享驗收案例，不冒稱獨立套件。

## 3. 方法項及研究者判定

| 決策 | 替代方案 | 影響實測 | 概念／status.judge | 判定 |
|---|---|---|---|---|
| 六T及原片段順序 | 固定完整壓力網格 | impact.json | 操作門檻可識別性／未取得 | PROVISIONAL |
| 同狀態重疊圖 | 強制一對一事件配對 | graph synthetic checks | 內部一致性≠外部有效性／待建立 | PROVISIONAL |
| 空狀態null及censored | 填1／硬配窗外邊界 | checks／mutations | 時間分母與邊界／null | PROVISIONAL |

無研究容忍度、無獨立真值、無新Score。學習需求留本單元；不提升或代填研究者status.judge。

| 方法項 | 研究者判定 | 日期 |
|---|---|---|
| 全部暫定方法 | | |
