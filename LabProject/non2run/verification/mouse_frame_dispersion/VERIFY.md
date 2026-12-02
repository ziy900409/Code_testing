# 隨滑鼠轉動座標的分散面積 · VERIFY

基線 `3de6674`；新函式 `tools/mouse_frame_dispersion.py`，入口 `tools/mouse_frame_dispersion_run.py`；原科學單元、正式封存未改。
本文件不含真實身分或數值；真實結果見研究根目錄 `6.Reproducibility/mouse_frame_dispersion_20261201_01`（重算）與 `_02`（獨立核對）。

## 1. 結論

- 實作層：9 項已知答案測試通過；4 個 mutation 皆以 assertion 失敗被揭露（`MUTATION.json`，errors=0）；全回歸 129 項通過、1 項權限跳過。
- 真實重算：正式成功試次全部重算完成、無失敗；每試次全域面積與封存正式值一致；LargeFlick 正式 ANOVA 逐欄重現。
- 獨立核對：另寫程式（ba/filtfilt、逐幀 SVD Kabsch yaw、手寫 Gram–Schmidt、純量面積、pandas 平均、statsmodels AnovaRM、手算 GG ε 與 paired t）全數通過。
- 方法層：`PROVISIONAL_DIAGNOSTIC_ONLY`。座標選擇的研究意義、是否取代正式指標，需研究者判定；不填 KB judge。

## 2. 已知答案（tests/test_mouse_frame_dispersion.py）

| 測試 | 驗證內容 |
|---|---|
| heading 0/30/60/90° 與固定 40° 平面傾斜 | yaw 精確回復，不受固定傾斜影響 |
| 兩圈連續轉動 | unwrap 正確 |
| 已知局部擺動＋大幅 yaw | heading 面積＝5.99π√det(cov)（僅容許濾波衰減）；global 面積大於 5 倍 |
| 場景加固定旋轉＋平移 | heading、plane 面積不變 |
| 貼點平面傾斜 40° | heading 面積不變；plane 面積改變且法向量 |z|＝cos 40° |
| 手指只做垂直運動 | heading 面積不變 |
| global 與正式兩標記流程 | 面積與相對向量逐位元一致 |
| plane_frame 與 cluster_basis | 逐幀一致 |
| 窗與遮擋 | 20 秒半開區間；負 residual、錯誤秒數、錯誤 shape 拒絕 |

## 3. Mutation

| mutant | 結果 |
|---|---|
| heading 旋轉方向相反 | 2 failures |
| 不濾波 | 1 failure |
| plane 取錯面內軸 | 1 failure |
| 不移除 yaw | 1 failure |

## 4. 判定界線（不含數值）

- 在 LargeFlick 中，正式全域 XY 面積主要隨滑鼠 yaw 幅度變化；heading 座標下手指相對滑鼠的分散遠小於正式面積，條件間差異同樣不顯著。
- 更正（2026-12-01）：初版此處稱 heading 分散「接近追蹤雜訊」，屬未量測粗估。後續以剛性滑鼠標記 M2−M4 走相同流程量得雜訊底限，多數格遠低於手指 heading 面積；底限不含手指皮膚標記軟組織誤差。
- 指定高面積組在 heading 座標下不再一致居前；其正式面積高主要來自滑鼠整體轉動，而非手指在滑鼠上的位移。
- plane 座標受各滑鼠貼點平面傾斜（不同條件差異明顯）與手指高度落差影響，只作對照，不建議用於跨條件比較。
- SmallFlick 依原完整性規則三種座標皆維持 STATISTICS_BLOCKED；未補值、未排除。
- heading 面積包含手指在滑鼠上的位移與手指標記軟組織誤差，兩者無法由本資料分離；真實動作、握持與硬體原因仍需外部紀錄。
