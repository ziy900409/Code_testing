# 高面積來源診斷 · VERIFY

基線 b2baac34446cdd4b203c9a5019a52ae12d8288cf；函式 tools/dispersion_diagnostics.py；未修改任何原科學單元。

## 1. 結論

實作層：新known-answer／invariance、M0、mutation及全回歸通過，原始數字見下列執行輸出。
方法層：PROVISIONAL_DIAGNOSTIC_ONLY；研究者授權診斷不等於接受替代座標／指標或填寫KB judge。
PRECHECK保留初次SciPy Euler測試輸入shape錯誤，修正測試oracle介面後的M0與mutation另存，errors不算揭露成功。

## 2. 符號

| 符號 | 變數 | shape | 單位／意義 |
|---|---|---|---|
| C | total | D×D | 輸入單位平方；sample covariance |
| W／B | within／between | D×D | 段內／加權段中心scatter，皆除N−1 |
| d | step_lengths／pair_distances | N−1／N×P | 輸入長度單位，非速度 |
| r_body | output | N×3 | 三點frame下的同一mouse2−finger向量 |

## 3. 合成line trace（原樣render）

只有虛構幾何。原trace保留；表排除np.empty尚未賦值的儲存內容，不把其隨機內容作已知答案。
#### case `invented_two_groups`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [covariance_partition:15](../../tools/dispersion_diagnostics.py#L15)<br>`total = centered.T @ centered / (len(data) - 1)` | `total` | `(2×2)`<br>[1.333, 0]<br>[0, 5.333] |
| 2 | [covariance_partition:16](../../tools/dispersion_diagnostics.py#L16)<br>`within = np.zeros_like(total)` | `within` | `(2×2)`<br>[0, 0]<br>[0, 0] |
| 3 | [covariance_partition:17](../../tools/dispersion_diagnostics.py#L17)<br>`between = np.zeros_like(total)` | `between` | <details><summary>先預測，再展開</summary>`(2×2)`<br>[0, 0]<br>[0, 0]</details> |
| 4 | [covariance_partition:22](../../tools/dispersion_diagnostics.py#L22)<br>`within += residual.T @ residual` | `within` | `(2×2)`<br>[2, 0]<br>[0, 0] |
| 5 | [covariance_partition:23](../../tools/dispersion_diagnostics.py#L23)<br>`delta = local_center - center` | `delta` | `(2)`<br>[0, -2] |
| 6 | [covariance_partition:24](../../tools/dispersion_diagnostics.py#L24)<br>`between += len(members) * np.outer(delta, delta)` | `between` | <details><summary>先預測，再展開</summary>`(2×2)`<br>[0, 0]<br>[0, 8]</details> |
| 7 | [covariance_partition:22](../../tools/dispersion_diagnostics.py#L22)<br>`within += residual.T @ residual` | `within` | `(2×2)`<br>[4, 0]<br>[0, 0] |
| 8 | [covariance_partition:23](../../tools/dispersion_diagnostics.py#L23)<br>`delta = local_center - center` | `delta` | `(2)`<br>[0, 2] |
| 9 | [covariance_partition:24](../../tools/dispersion_diagnostics.py#L24)<br>`between += len(members) * np.outer(delta, delta)` | `between` | <details><summary>先預測，再展開</summary>`(2×2)`<br>[0, 0]<br>[0, 16]</details> |
| 10 | [covariance_partition:25](../../tools/dispersion_diagnostics.py#L25)<br>`within /= len(data) - 1` | `within` | `(2×2)`<br>[1.333, 0]<br>[0, 0] |
| 11 | [covariance_partition:26](../../tools/dispersion_diagnostics.py#L26)<br>`between /= len(data) - 1` | `between` | <details><summary>先預測，再展開</summary>`(2×2)`<br>[0, 0]<br>[0, 5.333]</details> |
| 12 | covariance_partition:28<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`total`: `(2×2)`<br>[1.333, 0]<br>[0, 5.333]<br>`within`: `(2×2)`<br>[1.333, 0]<br>[0, 0]<br>`between`: `(2×2)`<br>[0, 0]<br>[0, 5.333]<br>`between_trace_share`: 0.8<br>`groups`: [0, 1]<br>`counts`: [2, 2]</details> |


#### case `invented_rotation`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | body_relative:58<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`(4×3)` range [-1, 1.5]</details> |


## 4. 執行檢查及mutation（自動生成）

| 欄 | run | assertions | errors | exit |
|---|---:|---:|---:|---:|
| M0 repo | 3 | 0 | 0 | 0 |
| M0 checks | 3 | 0 | 0 | 0 |
| 全回歸（skip=1） | 120 | 0 | 0 | 0 |

| mutant | repo assertions（扣M0） | repo errors | exit | checks assertions（扣M0） | checks errors | exit |
|---|---:|---:|---:|---:|---:|---:|
| population_denominator | 1 | 0 | 1 | 1 | 0 | 1 |
| missing_centroid_weight | 1 | 0 | 1 | 1 | 0 | 1 |
| wrong_variance_share | 1 | 0 | 1 | 1 | 0 | 1 |
| steps_l1_not_euclidean | 1 | 0 | 1 | 1 | 0 | 1 |
| squared_pair_distance | 1 | 0 | 1 | 1 | 0 | 1 |
| inverse_frame_transform | 1 | 0 | 1 | 1 | 0 | 1 |
| wrong_mouse_anchor | 1 | 0 | 1 | 1 | 0 | 1 |
| omit_frame_transform | 1 | 0 | 1 | 1 | 0 | 1 |

### 已知答案實測

```json
{
  "checks.Checks.test_covariance_known_answer": {
    "total": [
      [
        1.3333333333333333,
        0.0
      ],
      [
        0.0,
        5.333333333333333
      ]
    ],
    "within": [
      [
        1.3333333333333333,
        0.0
      ],
      [
        0.0,
        0.0
      ]
    ],
    "between": [
      [
        0.0,
        0.0
      ],
      [
        0.0,
        5.333333333333333
      ]
    ],
    "between_trace_share": 0.8,
    "groups": [
      0,
      1
    ],
    "counts": [
      2,
      2
    ]
  },
  "checks.Checks.test_distances_known_answer": {
    "step_lengths": [
      5,
      5
    ],
    "rigid_length": 5
  },
  "checks.Checks.test_known_local_vector_under_rotation": {
    "local": [
      [
        1.5,
        0.0,
        -1.0
      ],
      [
        1.5,
        0.0,
        -1.0
      ],
      [
        1.5,
        0.0,
        -1.0000000000000002
      ],
      [
        1.5,
        0.0,
        -0.9999999999999999
      ]
    ],
    "global_trace": 1.3010420521836201,
    "body_trace": 2.0543252740130514e-32
  }
}
```

## 5. 方法項

| # | 決策 | 替代 | impact | 概念 | status.judge | 判定 |
|---|---|---|---|---|---|---|
| D1 | sample covariance以同一N−1作within+between分解 | population分母／未加權中心 | CHECKS已知答案與IMPACT下表 | ellipse-covariance-definition | 未建立 | 暫定診斷，不替代正式面積 |
| D2 | 固定1／2／5秒block | 單一整段group | IMPACT下表 | ellipse-covariance-definition | 未建立 | 只量測分段敏感度，trace share不是area share |
| D3 | Euclidean逐幀位移／點間距離 | L1／距離平方 | CHECKS手算及mutation | rigid-body-cluster-tracking | null | 不設自動排除或故障門檻 |
| D4 | 固定M1／M2／M3、同一向量轉入三點frame | 原global frame | CHECKS旋轉已知向量及IMPACT | rigid-body-cluster-tracking | null | 只作探針；不可直接核可生物力學解釋 |

以上代數關係來自執行驗證checks.py:14–33，不為研究者代寫概念理解。

## 6. 學習需求

ellipse-covariance-definition：全域向量分散與橢圓摘要代表的研究量，阻擋D1／D2正式方法升格；待建立，見KB-WRITES。
rigid-body-cluster-tracking：共同旋轉、三點幾何及追蹤誤差對探針的影響，阻擋D3／D4故障／動作因果判定；現有KB judge=null。

## 7. 真實獨立核對

研究區兩個新階段各自封存，第二階段獨立scalar area／block trace及向量化basis核對；無實際數字／身分進repo。
指定組均非單次試次拉高，座標表達是重要量測貢獻；不證明具體動作／握持／錯標／硬體成因。未改正式窗、納入與統計。
原始sources、每步訊號、圖與結果只存研究區。參見PROGRESS及guards；未重跑舊證據產生器。

## 8. 研究者判定

| 項目 | 研究者判定 |
|---|---|
| 診斷的生物力學意義與後續正式指標 | |

### 合成impact原樣輸出

```json
{
  "input_type": "SYNTHETIC_ASSUMPTIONS_NOT_LAB_DATA",
  "grouping_fine_between_trace_share": 0.8,
  "grouping_whole_between_trace_share": 0.0,
  "same_total_covariance": true,
  "body_known_vector_max_error": 2.220446049250313e-16,
  "role": "Sensitivity of grouping and coordinate probe only; neither replaces formal global XY ellipse."
}
```
