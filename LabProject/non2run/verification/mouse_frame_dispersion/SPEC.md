# 隨滑鼠轉動座標的分散面積 · 事前規格

2026-12-01；基線 `3de6674`（高面積診斷已 commit）。研究者指示：「改用隨滑鼠轉動的座標作診斷，再做一次分析」。
本單元是診斷重算：正式全域 XY 指標、封存批次 `dispersion_execution_20261201_01/batch`、原主程式與正式統計都不改。
repo 只放規格、合成已知答案與程式；真實身分、數值、圖表只寫研究根目錄的新階段。

## 實作前已觀察到的事實（只讀盤點，數字留研究區）

- 正式成功的 286 個試次（LargeFlick 144、SmallFlick 142），20 秒窗內 M1／M2／M3（Vicon 為 MOS1–3）皆唯一、有限、residual 非負。
- 三點平面法向量與垂直方向的夾角因滑鼠／條件而異，部分條件傾斜明顯；手指與 M2 的垂直落差約 5–6 cm。
  因此「完整三點平面座標」的面內投影會混入不同程度的垂直分量，跨條件（不同滑鼠）比較受貼點平面干擾。

## 兩種座標（同時計算、分欄保存）

| 名稱 | 定義 | 角色 |
|---|---|---|
| global（正式） | `(M2 − Finger)` 的全域 XY；與封存值逐試次核對一致 | 對照，不改 |
| heading（主要診斷） | 每幀以 M1–M3 的水平投影做二維最小平方剛體旋轉，得相對第一幀的 yaw θ_t；把 `(M2 − Finger)` 的水平分量旋轉 −θ_t | 只移除滑鼠在桌面上的轉動；平面仍為水平面 |
| plane（對照診斷） | 沿用 `cluster_basis` 定義：原點 M1、第一軸 M2−M1、法向 (M2−M1)×(M3−M1)；取面內兩軸（rows 0, 2） | 與 Codex 探針相同定義，但改為濾波後；平行列出平面傾斜 |

共同規則：四個標記各座標先用正式濾波（Butterworth 2 階、10/0.802 Hz、sosfiltfilt、odd pad 9），再建座標；20 秒窗、area_factor 5.99、試次等權平均、
rm-ANOVA（correction auto）、六對 paired t + Bonferroni(6) 與正式相同。SmallFlick 依同一完整性規則仍會被阻擋，不補值、不排除。

## 介面與已知答案

`cluster_window(points, residuals, fs, start_1based, seconds)`：points N×4×3（M1, M2, M3, Finger）；與 `marker_window` 相同的 20 秒半開區間、不裁切、拒絕非有限或負 residual。

`heading_angles(mouse_xy)`：N×K×2（K≥2）；各幀去中心後與第一幀做二維 Procrustes：θ=atan2(Σ r×c, Σ r·c)。輸出 unwrap 後的弧度，θ_0=0；退化（點重合）拒絕。

`to_heading_frame(xy, theta)`：逐幀旋轉 −θ。

`plane_frame(m1, m2, m3, vector)`：逐幀與 `cluster_basis` 相同的正交基底；回傳 local N×3 與單位法向量 N×3。

| 合成情境 | 期待 |
|---|---|
| 三點繞垂直軸以 0/30/60/90° 轉動 | heading θ = 0, π/6, π/3, π/2 |
| 三點平面有固定傾斜（繞 x 軸 40°）再做 yaw | heading θ 仍正確 |
| 手指在滑鼠座標中做已知局部擺動（cov 已知），滑鼠同時大幅 yaw | heading 面積 = 5.99π√det(cov)；global 面積明顯較大 |
| 整個場景再加固定旋轉＋平移 | heading 與 plane 面積不變 |
| 手指只做垂直方向的運動 | heading 面積不受影響（局部擺動相同時一致） |
| plane_frame 與逐幀 `cluster_basis` | 逐元素一致 |

## 驗收與判定界線

- 單元測試涵蓋上表；另以暫存 mutation（θ 符號相反、未濾波、取錯面內軸）確認測試會失敗。
- 真實重算時：每試次 global 面積必須與封存正式值一致（rtol 1e−9），否則該次階段為 INCOMPLETE。
- 獨立核對另寫程式：直接 scipy butter/filtfilt、逐幀 SVD Kabsch 求 yaw、手寫 Gram–Schmidt、純量面積公式、statsmodels AnovaRM 與手算 paired t。
- 結果標 `PROVISIONAL_DIAGNOSTIC_ONLY`：不取代正式指標、不填 KB judge、不重新判定 p 值的研究意義；座標選擇的研究意義仍待研究者判定。
