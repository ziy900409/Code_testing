# masks 公開介面與輸出欄位

本檔描述實作介面；所有比較僅適用同錄製、同一速度區間軸。recording ID及來源hash由呼叫端檢查；本純計算模組不讀取任何來源檔案。

## stage_masks

`stage_masks(speed,fs,threshold,minimum=.1,gap=.05,offset=0,*,include_segments=True)`。
`speed`長度是速度區間數n；原始速度區間為[offset,offset+n)，曝光n/fs。輸入不修改；raw、after_gap、final彼此獨立。

| 欄位 | 內容 |
|---|---|
| masks | raw／after_gap／final之numpy bool arrays |
| change_masks | added_by_gap、removed_after_minimum、added_then_removed之bool arrays |
| stages | RAW_THRESHOLD、AFTER_GAP_MERGE、FINAL_AFTER_MINIMUM三列 |
| stages每列 | stage、low_speed_fraction、moving_speed_median、兩指標status、exposure_s、moving_intervals、low_speed_intervals、segments |
| segments | state、raw_interval、time_interval_s、duration_s、censored；沿既有summary契約 |
| counts | added_by_gap、removed_after_minimum、added_then_removed、net_low_count_delta（整數） |
| 其他 | fs、offset、interval_count、raw_interval、threshold_mm_s、minimum_move_s、merge_low_gap_s、method_status |

`include_segments=False`只省略建立segments（該欄null），不改mask、數值或規則；適用96格規則網格串流與呼叫端packbits。

## compare_masks

`compare_masks(a,b,fs,offset=0)`；bool或0/1一維非空等長陣列。JSON化輸出不包含numpy arrays。

- interval_count、raw_interval、exposure_s。
- disagreement_intervals、disagreement_s、disagreement_fraction。
- states.moving及states.low_speed，各含a_intervals、b_intervals、intersection_intervals、union_intervals、intersection_s、union_s、jaccard、status。
- 空聯集status=ABSENT_IN_BOTH，jaccard=null。
- degeneracy.a／b為ALL_MOVING、ALL_LOW_SPEED或MIXED。
- low_speed_fraction_a／b、low_speed_fraction_delta（B−A）、comparison_direction、comparison_kind。

## segment_overlap_graph

`segment_overlap_graph(a,b,fs,offset=0)`回components、counts（六類皆保留0）、interval_count、raw_interval、exposure_s、comparison_direction與matching_policy。

| component欄位 | 內容 |
|---|---|
| component_id、state、type | 穩定排序ID、moving／low_speed、ONE_TO_ONE／SPLIT_IN_B／MERGED_IN_B／COMPLEX_REPARTITION／ONLY_A／ONLY_B |
| a_segments／b_segments | index為該state完整A／B片段列表的索引；另含id、raw_interval、duration_s、censored_start/end |
| edges | a_index、b_index、正長度raw_interval、overlap_intervals、overlap_s；索引不是component內重新編號 |
| start_delta_s／end_delta_s | 只有ONE_TO_ONE且相應兩邊皆未被窗截斷時回B−A；其他null |
| duration_delta_s | ONE_TO_ONE的窗內可見長度B−A；其他null |
| 其他 | censored_start／end、duration_delta_kind=OBSERVED_WITHIN_WINDOW、boundary_status |

掃描全部正重疊邊，使用node adjacency及edge索引，再單次遍歷固定排序nodes；不反覆全掃edges或在unseen反覆取min。

## rule_grid

`rule_grid(speed,fs,thresholds,minima,gaps,baseline_minimum=.1,baseline_gap=.05,offset=0)`。
summaries每格含threshold_mm_s、minimum_move_s、merge_low_gap_s、is_baseline及FINAL_AFTER_MINIMUM摘要（不含segments）。
comparisons每格是同T的基準A對替代B；含設定、compare_masks全部欄位、baseline_minimum_move_s、baseline_merge_low_gap_s、low_speed_fraction_difference、moving_speed_median_difference。中位數一邊null則difference=null。
另含summary_count、comparison_count、兩基準秒數、method_status及grid_status。軸不得重複或為空，基準必須在網格內。
本函式不保存所有密集masks。呼叫端若需保存96格mask，應自行逐格呼叫stage_masks(include_segments=False)，同一次計算取得摘要與mask，避免rule_grid後重算。
