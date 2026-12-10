# 整合工程閘門 · 檢核

工程已執行合成驗收；研究方法PROVISIONAL，無實驗真值，researcher_status_judge留白。正式整合PASS另由engineering run及外部smoke共同判定。

## 執行追蹤

#### case `eleven_intervals_offset13`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [packed_masks:170](../../../tools/motion_time_robustness_io.py#L170)<br>`def packed_masks(path, masks, fs, offset):` | `fs` | 180 |
| 2 | [packed_masks:170](../../../tools/motion_time_robustness_io.py#L170)<br>`def packed_masks(path, masks, fs, offset):` | `offset` | 13 |
| 3 | [packed_masks:171](../../../tools/motion_time_robustness_io.py#L171)<br>`names=list(masks);lengths=[len(masks[n]) for n in names]` | `n` | <details><summary>先預測，再展開</summary>`one`</details> |
| 4 | [packed_masks:173](../../../tools/motion_time_robustness_io.py#L173)<br>`n=lengths[0]` | `n` | <details><summary>先預測，再展開</summary>11</details> |
| 5 | [packed_masks:174](../../../tools/motion_time_robustness_io.py#L174)<br>`packed=np.stack([np.packbits(np.asarray(masks[nm],bool),bitorder='little') for nm in names])` | `packed` | <details><summary>先預測，再展開</summary>`(1×2)`<br>[77, 5]</details> |
| 6 | packed_masks:176<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`None`</details> |


## rootIO scratch M0與突變

checks為4個已知答案，repository另含原test_io及同案例wrapper；非兩套獨立數值oracle。

| 案例 | checks assertions | errors | exit | repository assertions | errors | exit | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| M0 | 0 | 0 | 0 | 0 | 0 | 0 | baseline |
| seal_gate | 1 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| cached_offset | 1 | 0 | 1 | 3 | 0 | 1 | assertion_killed |
| pack_length | 1 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| score_gate | 1 | 0 | 1 | 2 | 0 | 1 | assertion_killed |
| freeze_tests_omitted | 1 | 0 | 1 | 1 | 0 | 1 | assertion_killed |

## 三單元目前版本

| 單元 | fresh checks | fresh repository | errors | 重用舊突變 |
|---|---:|---:|---:|---:|
| masks | 16 | 16 | 0 | 16 |
| summaries | 11 | 11 | 0 | 19 |
| signals | 12 | 12 | 0 | 17 |

聚合閘門fresh 3 tests、assertions/errors/exit均0；明列崩潰拒絕、sources及舊bytes guard、smoke真偽與完整性。
整合入口更新後另fresh執行rootIO direct=4、repository=8，assertions/errors/exit均0，來源hash保存在post_root_update_checks_02.json。初輪mutations的repository仍為更新前6項，正式engineering需以目前來源重跑五類突變；不可把初輪數目改寫成8項。

上述突變明確重用各單元evidence_02，production SHA逐一相符；本輪fresh重新執行direct/repository案例。分母、SD集合沿masks/summaries已執行的特定突變核對，不偽稱rootIO重注入。
source閘門驗證seal且整合後sources逐SHA保存；BASELINE逐檔bytes guard屬工程保存，不證明研究量測有效。
rootIO為既有實作的retro驗證；新增聚合器SPEC固定拒絕條件，沒有宣稱使用獨立實驗參考或完成研究者判定。

## 方法層及限制

| 決策 | 判定 |
|---|---|
| 移動／低速操作定義及六門檻 | PROVISIONAL；本單元不選門檻 |
| 既有錄製研究適用性 | 獨立參考不足結論保留 |
| Score | 本輪不估計 |

研究者 status.judge：留白。
