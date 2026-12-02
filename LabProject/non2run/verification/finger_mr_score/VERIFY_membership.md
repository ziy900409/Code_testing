# 完整來源受試者與有效配對集合 · VERIFY

基線0b106ae；研究者更正M–R，舊I–M完整保留；SPEC先於本輪新實作/真實角度。KB judge維持null/未建立，不代填理解。

實作層：已知答案、M0/mutation與獨立函式庫通過。方法層：按研究者明示定義與原設定執行，生理解讀與小樣本適切性暫定。

研究者已看過舊I–M結果，本輪是同資料的定義更正再分析，不稱獨立重複驗證。真實資料/值/圖只在研究root。

## 符號與契約

selected=全部原選定來源，metrics=成功角度；每人四條件完整才納入，整人無Score亦列EXCLUDED。

## 合成trace（工具原文）

#### case `invented_full_source_membership`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [cohort_sets:23](../../tools/finger_mr_cohort.py#L23)<br>`people=sorted({r['subject'] for r in selected})` | `people` | [inventedA, inventedB, inventedC] |
| 2 | [cohort_sets:24](../../tools/finger_mr_cohort.py#L24)<br>`included={s for s in people if present[s]==set(CONDITIONS)}` | `included` | <details><summary>先預測，再展開</summary>`{'inventedB', 'inventedA'}`</details> |
| 3 | [cohort_sets:25](../../tools/finger_mr_cohort.py#L25)<br>`excluded=[];audit=[]` | `excluded` | <details><summary>先預測，再展開</summary>[]</details> |
| 4 | [cohort_sets:28](../../tools/finger_mr_cohort.py#L28)<br>`missing=[c for c in CONDITIONS if c not in present[s]]` | `missing` | [] |
| 5 | [cohort_sets:28](../../tools/finger_mr_cohort.py#L28)<br>`missing=[c for c in CONDITIONS if c not in present[s]]` | `missing` | [I, B, HS, DA] |
| 6 | [cohort_sets:36](../../tools/finger_mr_cohort.py#L36)<br>`if s not in included:excluded.append(item)` | `excluded` | <details><summary>先預測，再展開</summary>[0] `subject`: `inventedC`<br>`status`: `EXCLUDED`<br>`reasons`: [ALL_SCORES_MISSING_OR_INVALID, MISSING_VALID_PAIRED_CONDITION]<br>`missing_conditions`: [I, B, HS, DA]<br>`selected_trials`: [inventedCI, inventedCB, inventedCHS, inventedCDA]<br>`paired_trials`: []</details> |
| 7 | cohort_sets:37<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`table`: [0] `subject`: `inventedA`<br>`condition`: `B`<br>`n_trials`: 1<br>`trials`: `['inventedAB']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[1] `subject`: `inventedA`<br>`condition`: `DA`<br>`n_trials`: 1<br>`trials`: `['inventedADA']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[2] `subject`: `inventedA`<br>`condition`: `HS`<br>`n_trials`: 1<br>`trials`: `['inventedAHS']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[3] `subject`: `inventedA`<br>`condition`: `I`<br>`n_trials`: 1<br>`trials`: `['inventedAI']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[4] `subject`: `inventedB`<br>`condition`: `B`<br>`n_trials`: 1<br>`trials`: `['inventedBB']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[5] `subject`: `inventedB`<br>`condition`: `DA`<br>`n_trials`: 1<br>`trials`: `['inventedBDA']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[6] `subject`: `inventedB`<br>`condition`: `HS`<br>`n_trials`: 1<br>`trials`: `['inventedBHS']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[7] `subject`: `inventedB`<br>`condition`: `I`<br>`n_trials`: 1<br>`trials`: `['inventedBI']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>`all_available_cells`: [0] `subject`: `inventedA`<br>`condition`: `B`<br>`n_trials`: 1<br>`trials`: `['inventedAB']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[1] `subject`: `inventedA`<br>`condition`: `DA`<br>`n_trials`: 1<br>`trials`: `['inventedADA']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[2] `subject`: `inventedA`<br>`condition`: `HS`<br>`n_trials`: 1<br>`trials`: `['inventedAHS']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[3] `subject`: `inventedA`<br>`condition`: `I`<br>`n_trials`: 1<br>`trials`: `['inventedAI']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[4] `subject`: `inventedB`<br>`condition`: `B`<br>`n_trials`: 1<br>`trials`: `['inventedBB']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[5] `subject`: `inventedB`<br>`condition`: `DA`<br>`n_trials`: 1<br>`trials`: `['inventedBDA']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[6] `subject`: `inventedB`<br>`condition`: `HS`<br>`n_trials`: 1<br>`trials`: `['inventedBHS']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>[7] `subject`: `inventedB`<br>`condition`: `I`<br>`n_trials`: 1<br>`trials`: `['inventedBI']`<br>`mean_angle`: 20<br>`sd_angle`: 1<br>`Score`: 10<br>`accuracy`: 0.5<br>`hitcount`: 3<br>`heading_area`: 4<br>`included_subjects`: [inventedA, inventedB]<br>`included_trials`: [inventedAB, inventedADA, inventedAHS, inventedAI, inventedBB, inventedBDA, inventedBHS, inventedBI]<br>`excluded_subjects`: [0] `subject`: `inventedC`<br>`status`: `EXCLUDED`<br>`reasons`: `['ALL_SCORES_MISSING_OR_INVALID', 'MISSING_VALID_PAIRED_CONDITION']`<br>`missing_conditions`: `['I', 'B', 'HS', 'DA']`<br>`selected_trials`: `['inventedCI', 'inventedCB', 'inventedCHS', 'inventedCDA']`<br>`paired_trials`: `[]`<br>`subject_audit`: [0] `subject`: `inventedA`<br>`status`: `INCLUDED`<br>`reasons`: `[]`<br>`missing_conditions`: `[]`<br>`selected_trials`: `['inventedAI', 'inventedAB', 'inventedAHS', 'inventedADA']`<br>`paired_trials`: `['inventedAI', 'inventedAB', 'inventedAHS', 'inventedADA']`<br>[1] `subject`: `inventedB`<br>`status`: `INCLUDED`<br>`reasons`: `[]`<br>`missing_conditions`: `[]`<br>`selected_trials`: `['inventedBI', 'inventedBB', 'inventedBHS', 'inventedBDA']`<br>`paired_trials`: `['inventedBI', 'inventedBB', 'inventedBHS', 'inventedBDA']`<br>[2] `subject`: `inventedC`<br>`status`: `EXCLUDED`<br>`reasons`: `['ALL_SCORES_MISSING_OR_INVALID', 'MISSING_VALID_PAIRED_CONDITION']`<br>`missing_conditions`: `['I', 'B', 'HS', 'DA']`<br>`selected_trials`: `['inventedCI', 'inventedCB', 'inventedCHS', 'inventedCDA']`<br>`paired_trials`: `[]`<br>`score_rejections`: [0] `trial`: `inventedCI`<br>`subject`: `inventedC`<br>`condition`: `I`<br>`reason`: `SCORE_MISSING_OR_INVALID`<br>[1] `trial`: `inventedCB`<br>`subject`: `inventedC`<br>`condition`: `B`<br>`reason`: `SCORE_MISSING_OR_INVALID`<br>[2] `trial`: `inventedCHS`<br>`subject`: `inventedC`<br>`condition`: `HS`<br>`reason`: `SCORE_MISSING_OR_INVALID`<br>[3] `trial`: `inventedCDA`<br>`subject`: `inventedC`<br>`condition`: `DA`<br>`reason`: `SCORE_MISSING_OR_INVALID`</details> |



## M0與回歸（執行產物）

| scope | run | assertions | errors | exit |
|---|---:|---:|---:|---:|
| M0 repo | 12 | 0 | 0 | 0 |
| M0 checks | 13 | 0 | 0 | 0 |
| 全回歸 | 161 | 0 | 0 | 0 |

## 本單元mutation

| injection | repo新assertions | checks新assertions | repo/checks新errors | repo/checks exit |
|---|---:|---:|---|---|
| omit_all_missing_people | 1 | 1 | 0 / 0 | 1 / 1 |
| allow_missing_condition | 1 | 1 | 0 / 0 | 1 / 1 |
| include_missing_score | 2 | 2 | 0 / 0 | 1 / 1 |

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
