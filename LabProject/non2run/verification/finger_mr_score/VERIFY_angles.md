# M–R四標記角度 · VERIFY

基線0b106ae；研究者更正M–R，舊I–M完整保留；SPEC先於本輪新實作/真實角度。KB judge維持null/未建立，不代填理解。

實作層：已知答案、M0/mutation與獨立函式庫通過。方法層：按研究者明示定義與原設定執行，生理解讀與小樣本適切性暫定。

研究者已看過舊I–M結果，本輪是同資料的定義更正再分析，不稱獨立重複驗證。真實資料/值/圖只在研究root。

## 符號與契約

u=M2−M1、v=R2−R1，各N×3；angle N，degree[0,180]；mean/timeSD依SPEC。

## 合成trace（工具原文）

#### case `invented_orthogonal_recording`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [window_four:42](../../tools/finger_mr_angle.py#L42)<br>`raw, residual = points[lo:hi].copy(), residuals[lo:hi].copy()` | `raw` | `(2000×4×3)` range [0, 6] |
| 2 | window_four:48<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`raw`: `(2000×4×3)` range [0, 6]<br>`residuals`: `(2000×4)` range [0, 0]<br>`raw_indices`: [0, 2000]<br>`fs`: 100<br>`seconds`: 20<br>`times`: `(2000)` range [0, 19.99]<br>`source_sha256`: `invented`<br>`roles`: [R.M.Finger1, R.M.Finger2, R.R.Finger1, R.R.Finger2]</details> |
| 3 | [analyse_four:55](../../tools/finger_mr_angle.py#L55)<br>`raw = np.array(window['raw'], dtype=float, copy=True)` | `raw` | `(2000×4×3)` range [0, 6] |
| 4 | [analyse_four:61](../../tools/finger_mr_angle.py#L61)<br>`u = filtered[:,1]-filtered[:,0]` | `u` | <details><summary>先預測，再展開</summary>`(2000×3)` range [0, 2]</details> |
| 5 | [analyse_four:62](../../tools/finger_mr_angle.py#L62)<br>`v = filtered[:,3]-filtered[:,2]` | `v` | <details><summary>先預測，再展開</summary>`(2000×3)` range [0, 3]</details> |
| 6 | [analyse_four:63](../../tools/finger_mr_angle.py#L63)<br>`angles = angle_between(u, v)` | `angles` | <details><summary>先預測，再展開</summary>`(2000)` range [90, 90]</details> |
| 7 | analyse_four:66<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`raw`: `(2000×4×3)` range [0, 6]<br>`filtered`: `(2000×4×3)` range [0, 6]<br>`u`: `(2000×3)` range [0, 2]<br>`v`: `(2000×3)` range [0, 3]<br>`angles`: `(2000)` range [90, 90]<br>`sos`: `(1×6)`<br>[0.09723, 0.1945, 0.09723, 1, -0.9453, 0.3342]<br>`mean_angle`: 90<br>`sd_angle`: 0</details> |

#### case `invented_signed_slope_band`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | effect_band:15<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`estimate`: `(3)`<br>[-6, 0, 6]<br>`lower`: `(3)`<br>[-8.394, 0, 3.606]<br>`upper`: `(3)`<br>[-3.606, 0, 8.394]<br>`interval`: `centered slope confidence band`<br>`family`: 3</details> |



## M0與回歸（執行產物）

| scope | run | assertions | errors | exit |
|---|---:|---:|---:|---:|
| M0 repo | 12 | 0 | 0 | 0 |
| M0 checks | 13 | 0 | 0 | 0 |
| 全回歸 | 161 | 0 | 0 | 0 |

## 本單元mutation

| injection | repo新assertions | checks新assertions | repo/checks新errors | repo/checks exit |
|---|---:|---:|---|---|
| fourth_ignored | 3 | 3 | 0 / 0 | 1 / 1 |
| wrong_native_ring | 1 | 1 | 0 / 0 | 1 / 1 |
| old_IM_definition | 2 | 2 | 0 / 0 | 1 / 1 |
| reverse_segment | 3 | 3 | 0 / 0 | 1 / 1 |
| maximum | 1 | 2 | 0 / 0 | 1 / 1 |
| no_filter | 1 | 1 | 0 / 0 | 1 / 1 |
| allow_role_swap | 1 | 1 | 0 / 0 | 1 / 1 |

按test ID扣M0 reds，errors/退出碼分欄，crash不算kill；checks另有SciPy cosine distance oracle。

## 方法與impact

| 決策 | 替代 | impact | 概念／judge | 判定 |
|---|---|---|---|---|
| M–R與同一有效配對集合 | 舊I–M/漏列整人缺值 | IMPACT.json | marker-segment-angle、repeated-measures／未建立 | 定義按研究者；方法暫定 |
| mean/timeSD、截窗後濾波與模型CI | max/先濾整段/預測帶 | SPEC與既有證據、新band checks | residual-analysis-cutoff=null；其他未建立 | 暫定，不依結果改設定 |

```json

{
  "assumptions": "All points, scores and people below are invented; not study magnitudes.",
  "IM_degrees": 24.99999999999999,
  "corrected_MR_degrees": 80.00000000000001,
  "definition_difference_degrees": 55.00000000000003,
  "selected_synthetic_people": 3,
  "included_synthetic_people": 2,
  "all_missing_people_now_listed": 1,
  "x": [
    -2.0,
    0.0,
    2.0
  ],
  "marginal_lower": [
    -7.959963984540054,
    0.0,
    4.040036015459946
  ],
  "family3_lower": [
    -8.39397979981851,
    0.0,
    3.6060202001814896
  ],
  "centered_band_not_individual_prediction": true
}

```

## 限制與導航

原angle_between/filtering/統計/CM/REML oracle單元未修改，不重跑舊證據產生器。代表與全批原C3D/BA/scalar核對、Decimal/REML/GLS另封存研究區。

[SPEC](SPEC.md) · [checks](checks.py) · [trace diff](TRACE_DIFF.md) · [KB需求](KB-NEEDS.md)

## 研究者判定

| 方法項 | 判定與依據 |
|---|---|
| 生理意義/模型適切性 | 待研究者填寫，未代填 |
