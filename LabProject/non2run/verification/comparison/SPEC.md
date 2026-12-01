# 舊結果比對 · 事前規格

2026-12-01；基線 ce558a8；只讀舊工作簿，不啟動巨集／更新 cache。
`compare_records(new, old, pairs, tolerances)` 只對明示一對一 exact keys 與 cell locator，不能按列或模糊檔名配對。
兩邊 record key=subject／task／condition／trial／metric；unit／definition／window／source_set／inclusion_set 必有，並保留 archive lineage／舊 workbook hash、sheet、cell、formula、cached_value 分欄。
pair 不可重複 old 或 new；未配對保留 UNMATCHED；無身分／definition／unit／window 依據則 PAIRING_UNRESOLVED，無數值比較。
容差逐 metric/definition/unit/window 固定 atol／rtol>=0 與 basis，先於讀取結果保存；無容差返回 TOLERANCE_UNRESOLVED，禁止以 Excel 結果調整。
數值判準 abs(new-old)<=atol+rtol*abs(old)；只驗算術不判任一結果正確。
差異類別：SOURCE_DIFFERENT、INCLUSION_DIFFERENT、METHOD_DIFFERENT、IMPLEMENTATION_DEFECT、PRECISION_DIFFERENCE、UNEXPLAINED；前三者限明示 metadata 差異，不宣稱因果。
容差內 IN_TOLERANCE 不自動稱顯示精度原因；IMPLEMENTATION_DEFECT／PRECISION_DIFFERENCE 須外部驗證 evidence，不由差值猜。
範圍分列來源覆蓋／方法窗單位／中間最終值／彙整統計／圖數值與呈現；未跑欄 NOT_EXECUTED。現有指紋是候選合併線索，不能升格認證 pairs。
合成手算：old=10/new=10.1/atol=.2/rtol=0 通過；new=11 不通過，分類 UNEXPLAINED；unit 或 window 改變時不做數值比較。
合成打亂 row 不改 pairing；重複 pair、無 cell、無容差、非有限值與不明 subject 拒絕／保留 unresolved，不靜默排除。
驗收含 trace／impact、M0、索引硬配／放寬容差／忽略方法 mutation；repo／checks assertion、errors 與 exit 分列。
方法層：comparison-tolerance 與 aggregation-levels judge 未取得，無正式 tolerance／正式配對；本輪不能產生真實數值差異或因果結論。
