# 四任務成績—動作增量規格

2026-12-07；依本輪研究者明確授權，在新關聯前固定。先行來源盤點已封存；真實路徑與結果只在研究區。
舊 [計畫](../../PERFORMANCE_MOTION_EXECUTION_PLAN.md)、[來源規格](../performance_motion/SOURCE_SPEC.md)、[分析規格](../performance_motion/ANALYSIS_SPEC.md)、[數值增量](../performance_motion/numerics_01/SPEC.md) 及既有證據不覆寫。

## 來源、集合及端點

- LargeFlick、SmallFlick、SmallTrack 各20秒，GridShot 150秒；沿原全域身分、selected 動作母集合、capture 與 Cortex GridShot 唯一分期政策。
- 主分析各指標所需標記整窗有效，不補值。heading、M–R、成績各有自身集合；缺 heading 不裁減其他集合。
- Score 主要；accuracy、原欄名 hittcount 輔助。兩 Flick 任務皆含三項；SmallTrack／GridShot 缺擊殺數，保留缺欄，不反推。
- SmallFlick 獨立呈現，沒有穩定／靈活分類。原 LargeFlick 穩定及 SmallTrack／GridShot 靈活研究假設保留為待判定。
- 原成績 cells/value/type/cache/location、配對、有效次數及來源 hash 重驗；真實資料只在研究根下新唯一階段。原三任務交付以固定 seal 前後查驗。
- 預檢發現舊SmallFlick角度摘要trial為數字字串；只沿既有positive_trial正規化核對，原值與canonical值均記錄。其他來源／窗仍須完全相同；首個拒絕階段保留INCOMPLETE。

## M2 剛體重建敏感度

- 只對 SmallFlick 滑鼠 M2 缺失幀，沿 [既驗方法](../heading_analysis/SPEC.md) 及 rigid_fill；不執行歷史 driver。
- M1/M3/M4 三錨點整窗有效、手指整窗有效、M2 至少100有效幀；模板錨點次奇異值 > 1e−6×max(首奇異值,1e−12)。不新增依結果選定的品質排除門檻。
- 第一有效 M2 幀的錨點為模板，逐幀 Kabsch det 校正；有效幀局部 M2 座標平均，只替換無效 M2；原有效幀、手指及成績保持原值。
- 保留補值幀 mask、原樣本半開範圍、秒範圍、最長連續缺口、模板幀、有效幀剛性 RMS／最大誤差（mm）；無法重建保留原因。
- 重建版本只替換 heading；角度及成績須與未補值版完全一致。全部 SmallFlick 人皆依自身有效性納入，不沿舊支線個人排除、log 或 ANOVA。
- 重新建立重建版模型及B對比集合，與未補值並列；沿同一固定家族及固定敏感度，不另挑顯著結果。

## 模型、對比與一致性

| 家族 | 固定項數 | 範圍 |
|---|---:|---|
| A1 | 8 | 四任務×2主要動作指標，Score |
| A2 | 12 | 四任務accuracy×2＋兩Flick擊殺數×2 |
| B1 | 12 | 四任務Score×3對比 |
| B2 | 18 | 四任務accuracy×3＋兩Flick擊殺數×3 |
| B3 | 24 | 四任務×2指標×3對比 |

不可估不縮家族。四任務全部重算 Bonferroni p 與同時95%CI，原三任務校正範圍已擴大；各家族分開解讀。
個人FE、人內置中、條件調整、群聚CR1／t(G−1)、SVD與row-major、可估門檻及原容差均沿既驗版本；每次一個主要動作指標。mr_angle_mean 僅描述。
每人條件內有效試次等權平均，再受試者等權計算 B−I／DA／HS；每對比名單與完整預期次數敏感度保留。
兩Flick與SmallTrack 先核實三次，逐試次值、平均與sample SD(ddof=1)；至少兩次，單次不能填0。SD差主要使用完整相同次數配對，另列可用次數版本；無SD推論。
GridShot 保持 NOT_ESTIMABLE_NO_REPEATS；margin=null，NOT_ASSESSED_NO_MARGIN。不計每秒率、不合併任務原始Score、不以不顯著證明靈活性。

## 驗收及方法項

| 已知答案／獨立判準 | 容差或結果 |
|---|---|
| 四任務分支及兩Flick擊殺數 | 20個主要／次要模型；家族8/12/12/18/24 |
| 人內模型、完整covariance、p、同時CI | statsmodels獨立設計；係數rtol=atol=1e−9，covariance atol=1e−8 |
| 剛體平移旋轉挖空M2；有效幀不變 | Horn四元數與真值；座標atol=1e−8，heading沿rtol=atol=1e−9 |
| 錨點／手指無效、99有效M2幀、共線 | 拒絕且保留原因；不得補手指 |
| 兩Flick擊殺數10/20/30 | 平均20，sample SD10；單次不可估 |
| 新家族與不可估項目 | 不減家族；p與同時CI獨立計算 |
| 四面板與SmallFlick全部圖 | 動態面板數、SVG標籤、PNG非空、連結與字形檢查 |

M0後在暫存副本突變：漏SmallFlick來源、擊殺數限制、舊家族、三面板、錨點有效性、填手指、門檻放寬、錯誤補值mask／範圍、SD ddof及群聚校正。assertion、errors與exit分欄，errors不算kill。
真實資料獨立重讀cells、核對配對／有效集合、BA filter／SVD heading、cross-dot atan2角度、Horn補值、主要模型、固定敏感度、B對比與SD；封存後再驗一次。
方法項：追蹤有效性、yaw定義、剛體假設、缺失偏差、濾波適用性、小群聚CR1及margin依據均 PROVISIONAL（status.judge 未提升）。學習需求留本專案，不擴寫其他KB。

```mermaid
flowchart LR
  accTitle: 四任務增量資料流
  accDescr: 原來源經預檢後建立各自集合；主分析與SmallFlick重建敏感度分開驗證封存。
  A[原始來源與舊封存] --> B[唯讀預檢與固定設定]
  B --> C[各指標整窗有效主分析]
  B --> D[SmallFlick M2重建敏感度]
  C --> E[獨立oracle與四任務報告]
  D --> E
  E --> F[前後hash與seal]
```
