# 手指在滑鼠上的位移（heading 面積）· VERIFY

基線 `538eb3a`；新函式 `tools/heading_analysis.py`，入口 `tools/heading_analysis_run.py`；規格見 `SPEC.md`。
本文件不含真實身分或數值；結果在研究根目錄 `6.Reproducibility/heading_analysis_20261201_01`（分析）與 `_02`（獨立核對）。

## 1. 結論

- 實作層：6 項已知答案測試通過；4 個 mutation 皆以 assertion 失敗被揭露（`MUTATION.json`，errors=0）；全回歸 135 項通過、1 項權限跳過。
- 真實分析：兩任務全部 selected 試次完成、無失敗；SmallFlick 兩個 M2 遮擋試次以剛體重建補值後，兩任務皆有完整 12 人統計。
  未補值試次的 heading 面積與已獨立核對的 `mouse_frame_dispersion_20261201_01` 一致。
- 獨立核對：Horn 四元數剛體重建、ba/filtfilt、SVD Kabsch yaw、純量面積、雜訊底限逐試次重算、pandas 平均、statsmodels AnovaRM、
  手算 GG ε、paired t 與 Bonferroni 同時 CI、Cousineau–Morey 區間，7 組分析全數通過。
- 方法層：`RESEARCHER_SELECTED_METRIC_PROVISIONAL_METHOD`；補值與尺度規則為研究者看過初步結果後選定，已照實記錄。

## 2. 已知答案

| 測試 | 驗證內容 |
|---|---|
| Kabsch 位姿 | 任意剛體運動下錨點逐幀重現，det(R)=1 |
| 連續 50 幀＋單幀缺口 | 重建值與真值一致（1e−9），有效幀原值不變，缺口紀錄正確 |
| 有效幀含雜訊 | 局部座標取平均，重建誤差小於單幀雜訊 |
| 拒絕條件 | 錨點共線、少於 3 點、有效幀過少 |
| Cousineau–Morey | 純個人位移差區間寬度 0；3×4 手算平均與半寬 |

## 3. 判定界線（不含數值）

- 兩任務的主分析在原始面積尺度上，條件間差異皆未達顯著；六對比較 Bonferroni 後亦無顯著。
- SmallFlick 的 log 面積敏感度分析，其 omnibus 結果與主分析不一致，但六對比較在 Bonferroni 後仍無顯著；結論應以主分析為準並說明此敏感度差異。
- 剛性檢查（研究後追加的唯讀探查，尚未納入封存階段）：少數試次的滑鼠標記間不符合剛體，可能使 heading 面積偏大；
  是否訂定剛性品質門檻需研究者事先決定，本階段未刪除或修改任何試次。
- 剛性標記雜訊底限不含手指皮膚標記的軟組織誤差；heading 面積仍包含手指在滑鼠上的位移與該誤差。
