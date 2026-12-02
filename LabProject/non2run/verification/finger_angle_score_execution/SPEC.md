# I–M 四點整合 · 執行前規格

2026-12-02；基線 eb0f80e；依本輪研究者明示定義，原提案與 SOURCE_EVIDENCE／REVIEW 保留。
既有非本輪 staged／unstaged bytes 已存 BASELINE；不執行歷史主程式、不重跑舊證據產生器。
KB origin/main：本輪 fetch 後唯讀；residual-analysis-cutoff judge=null；四點標記角與人內模型概念未建立，不代填 judge。

## 介面、定義及順序

`locate_four(labels, system)` 唯一 nominal 名稱；Vicon 額外白名單 RID1/RID2/RMD1/RMD2；保留完整 label 與原 index。
`window_four(points, residuals, fs, start_1based, roles, source_ids, expected_source, sample_indices)`。
points=N×4×3，roles 固定 I1,I2,M1,M2 完整手指名稱；source_ids 四項必須同一已核對 motion SHA；sample_indices=N×4，必須逐項等於原錄製 arange。
先按 start−1 截取 [S,S+20)，確認窗完整、四點有限且 residual≥0、原始兩向量長度>0，再逐點逐座標濾波。
沿用已驗 motion 設定：Butterworth 二階 lowpass 10/.802 Hz，實際 POINT:RATE，sosfiltfilt，odd padlen=9；截窗→濾座標→u=I2−I1/v=M2−M1→angle_between→摘要。
`analyse_four(window, filter_config)` 回逐樣本 degrees、濾波點、u/v、SOS；主要為等時間間距樣本算術 mean，次要為時間 SD（ddof=0）。
四點3D節段夾角為 [0,180]；不稱純外展角；手指 R.M.Finger2 與滑鼠 M2 完全分離。保留先前口述「中指–無名指」名稱差異。

## 配對與來源

`pair_records(scores, motions)` 以 canonical subject/task/condition/strict ASCII integer capture trial 唯一 join，打亂列不改結果。
score task 原 SamllFlick 保留，alias=SmallFlick；score_trial/capture_trial/staging_trial/Motion_File/原檔名各欄獨立。
儀器政策與 exact aliases 只沿用 _06，重新從工作簿 bytes 唯讀核對 _01/_03 與 _04 原 cells；禁止公式或缺 cache 自動變數值。
score 沒有時鐘欄：同次任務的來源證據＝subject/儀器/任務/產品/capture key、1.Motion ledger（存在時）與 staging 指向同一 C3D。
20秒依研究者任務時長與既有正式起點，不宣稱 Score 有逐時戳或獨立硬體同步證明；缺乏實驗任務日誌是方法限制。
若 ledger 有列，Task/Mouse/Trial/start 與 Motion_File_C3D 必須全部核對；Vicon 沒有 ledger 列時保存其來源缺口及既有直接錄製 key 依據，不偽造 ledger。
任何重複 key、漏配、跨儀器／同號錯配或 staging 與 capture 衝突均失敗；逐列保存成功／失敗，不裁短、補零、插值、dropna 或補手指。
來源預檢後、角度計算前補明：有key但無表現值的列保留配對及可算角度，score_status=MISSING/INVALID；不以KeyError混成來源漏配。正式彙整只用同一有效角度/表現配對集合，詳統計SPEC。

## 已知答案及 gate

同向0、正交90、反向180；僅改第四點必改角；共同旋轉/平移/正尺度不變；SciPy cosine distance 與 atan2 scalar oracle。
拒絕角色交換、跨來源、索引錯配、shape廣播、零向量、缺值／負residual、短窗、重複／漏配／錯配。
獨立 BA/filtfilt 濾座標＋逐樣本 atan2(norm(cross),dot) 比對 SOS/acos，角度 atol=1e−6°、座標 atol=1e−8（rtol=1e−9）。
先按 motion 相對路徑字典序，各儀器選第一個來源配對完整試次；不得先看角度或分數挑樣；失敗不改選其他試次。
代表試次通過獨立核對才全批；代表與 batch NPZ 及摘要逐位一致；每試次四標記有效性與原失敗索引都封存。

## 方法項、impact 與判定

| 項 | 決策 | 替代 | impact | 概念／judge | 判定 |
|---|---|---|---|---|---|
| M1 ⏰ | 四點3D、20秒mean | 忽略第四點、最大角、平面角 | 合成 impact.py | marker-segment-angle／未建立 | 研究者明示研究量；生理解釋暫定 |
| M2 ⏰ | 既有截窗後濾波 | 先濾整段／不濾 | 合成 impact.py | residual-analysis-cutoff／null | 依使用者沿用；適切性暫定 |
| M3 ⏰ | strict key/同一有效集合等權 | 列位置、全分數不同試次 | 合成 checks／impact | repeated-measures-association／未建立 | 工程規則固定；方法暫定 |

學習需求留本單元 KB-NEEDS.md，不修改只收 NTSU 的 KB queue。不得把實作通過提升為貼點、生理或因果核可。

## EMG、統計與封存

統計事前規格另見 ../finger_angle_statistics/SPEC.md；heading 僅接封存 primary、相同試次/hash/窗。
EMG 先做來源／通道／時間／MVC gate 清單；未證實貼點、同步、前處理或分母時不輸出 %MVC；介面不得自動提升 formal_usable。
所有來源、參數操作、真實數值／例外／圖表只到研究根目錄新階段；成功與 INCOMPLETE 留存，重試引用前次檔案hash。
SPEC先存，checks 在暫存解析參考及其錯誤副本先跑；實作後新 trace/impact/M0/mutation/VERIFY；不宣稱獨立 agent 盲實作。
