# 四點角度／來源配對 · VERIFY

基線 eb0f80e；研究者本輪定義與限制見 SPEC；KB origin/main 本輪fetch，judge未提升。

## 1. 結論

實作層：新合成判準與獨立函式庫核對通過；真實代表、全批、來源及模型核對見研究目錄新封存。方法層維持暫定，沒有代填研究者理解或judge。

## 2. 符號

`u=I2−I1, v=M2−M1, theta=3D degrees; theta_W=條件角度−個人平均; theta_B=個人平均−總平均; beta_W=Score/degree`。

## 3. 合成執行追蹤（工具原文）

#### case `invented_orthogonal_recording`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [window_four:45](../../tools/finger_angle_score.py#L45)<br>`raw, residual = points[lo:hi].copy(), residuals[lo:hi].copy()` | `raw` | `(2000×4×3)` range [0, 6] |
| 2 | window_four:51<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`raw`: `(2000×4×3)` range [0, 6]<br>`residuals`: `(2000×4)` range [0, 0]<br>`raw_indices`: [0, 2000]<br>`fs`: 100<br>`seconds`: 20<br>`times`: `(2000)` range [0, 19.99]<br>`source_sha256`: `invented`<br>`roles`: [R.I.Finger1, R.I.Finger2, R.M.Finger1, R.M.Finger2]</details> |
| 3 | [analyse_four:58](../../tools/finger_angle_score.py#L58)<br>`raw = np.array(window['raw'], dtype=float, copy=True)` | `raw` | `(2000×4×3)` range [0, 6] |
| 4 | [analyse_four:60](../../tools/finger_angle_score.py#L60)<br>`filtered = np.empty_like(raw)` | `filtered` | `(2000×4×3)` range [0, 6] |
| 5 | [analyse_four:63](../../tools/finger_angle_score.py#L63)<br>`filtered[:,marker,coordinate] = zero_phase(raw[:,marker,coordinate], sos, filter_config['padtype'], filter_config['padlen'])` | `filtered` | `(2000×4×3)` range [0, 6] |
| 6 | [analyse_four:64](../../tools/finger_angle_score.py#L64)<br>`u = filtered[:,1]-filtered[:,0]` | `u` | <details><summary>先預測，再展開</summary>`(2000×3)` range [0, 2]</details> |
| 7 | [analyse_four:65](../../tools/finger_angle_score.py#L65)<br>`v = filtered[:,3]-filtered[:,2]` | `v` | <details><summary>先預測，再展開</summary>`(2000×3)` range [0, 3]</details> |
| 8 | [analyse_four:66](../../tools/finger_angle_score.py#L66)<br>`angles = angle_between(u, v)` | `angles` | <details><summary>先預測，再展開</summary>`(2000)` range [90, 90]</details> |
| 9 | analyse_four:69<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`raw`: `(2000×4×3)` range [0, 6]<br>`filtered`: `(2000×4×3)` range [0, 6]<br>`u`: `(2000×3)` range [0, 2]<br>`v`: `(2000×3)` range [0, 3]<br>`angles`: `(2000)` range [90, 90]<br>`sos`: `(1×6)`<br>[0.09723, 0.1945, 0.09723, 1, -0.9453, 0.3342]<br>`mean_angle`: 90<br>`sd_angle`: 0</details> |



## 4. 執行檢查

| 欄位 | tests | assertion | errors | exit |
|---|---:|---:|---:|---:|
| M0 repo | 13 | 0 | 0 | 0 |
| M0 checks | 7 | 0 | 0 | 0 |
| 全回歸 | 149 | 0 | 0 | 0 |



| mutation | repo新assertions | checks新assertions | repo/checks errors | repo/checks exit |
|---|---:|---:|---|---|
| fourth_ignored | 2 | 2 | 0 / 0 | 1 / 1 |
| reverse_one_vector | 2 | 2 | 0 / 0 | 1 / 1 |
| unfiltered | 1 | 1 | 0 / 0 | 1 / 1 |
| max_instead_mean | 1 | 2 | 0 / 0 | 1 / 1 |
| sample_instead_time_sd | 1 | 2 | 0 / 0 | 1 / 1 |
| allow_role_swap | 1 | 1 | 0 / 0 | 1 / 1 |
| allow_cross_source | 1 | 1 | 0 / 0 | 1 / 1 |
| allow_index_mismatch | 2 | 2 | 0 / 0 | 1 / 1 |
| pair_by_position | 1 | 1 | 0 / 0 | 1 / 1 |
| ignore_instrument | 1 | 1 | 0 / 0 | 1 / 1 |
| ignore_stage_conflict | 1 | 1 | 0 / 0 | 1 / 1 |

M0 reds按test ID扣除；crash/error不是成功揭露。前版pair_by_position有error而非assertion，未當通過；初版與中間ACCEPTANCE原樣保留。

另有IO_INCREMENT：通道decoder-surrogate造成UTF-8序列化失敗；可逆JSON escape、metadata結構及拒絕覆寫三類mutation各由assertion揭露。AST證明角度/模型數值步驟未改，原研究INCOMPLETE保留，recovery逐bytes接續，不重算角度/模型。

統計彙整的主要完整性欄僅angle/Score，次要缺值只阻擋自身endpoint；此規則在真實角度前固定，trace_accepted與原trace差異見TRACE_DIFF/TRACE_INCREMENT，合成平均與集合不變。

角度採SciPy cosine distance/BA filtfilt/scalar atan2；統計採手算人內斜率/獨立block GLS與一維REML profile，Wald CI與多重比較另驗。[執行驗證 checks.py、ACCEPTANCE_ACCEPTED.json]

SPEC先寫，repo判準先於實作；暫存解析參考數值子集鑑別及獨立check module在實作後、真實角度前完成；同agent，不宣稱盲實作。SPEC_REFERENCE只驗數值子集，不等同完整來源契約。

## 5. 方法與impact

| 決策 | 替代 | impact | 概念／judge | 判定 |
|---|---|---|---|---|
| 四點3D時間mean、既有截窗後濾波 | 最大角/忽略第四點/先濾整段 | 下方IMPACT | marker-segment-angle未建立；residual-analysis-cutoff=null | 研究量按使用者，生理與方法暫定 |
| 人內/間分解、REML/Wald、條件調整分列 | pooled/小樣本校正/只挑顯著 | 下方IMPACT | repeated-measures-association等未建立 | 暫定；非因果 |

```json

{
  "assumption": "Invented coordinates, sample rate, oscillation and outside-window discontinuity; not study magnitudes.",
  "primary_mean": 29.86749032506402,
  "primary_time_sd": 3.526538803808888,
  "maximum": 34.803919647928,
  "no_filter_mean": 29.030886357004988,
  "filter_full_before_crop_mean": 29.88901720867588,
  "fourth_ignored_mean": 57.688466762576134,
  "fourth_ignored_mean_difference": 27.820976437512115
}

```

## 6. 學習與缺件

見 ../finger_angle_score_execution/KB-NEEDS.md；不改只收NTSU的KB queue，不代寫理解。貼點、計分時間戳、Score算法、歷史runtime及EMG/MVC具體缺件留研究報告。

來源預檢缺表現值/手指無效後、未看角度結果前，依使用者有效配對指示明列缺失規則；不宣稱規則在未知缺值時已預註冊。

## 7. 導航

[SPEC](SPEC.md) · [checks](checks.py) · [impact](impact.py)；真實值/CI/例外/圖只在研究目錄。

## 8. 研究者判定

| 項 | 判定與依據 |
|---|---|
| 方法judge／生理解讀 | 待研究者填寫，未代填 |
