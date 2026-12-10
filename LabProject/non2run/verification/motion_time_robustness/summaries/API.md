# 純計算彙整 API

入口為 `tools/motion_time_robustness_summaries.py`，無檔案、網路、成績或模型IO。所有回傳值均可JSON化；無研究通過判定。

| 函式 | 回傳 |
|---|---|
| near_threshold(speed, fs, thresholds, relative_half_widths) | list；threshold_mm_s、relative_half_width、lower_mm_s、upper_mm_s、intervals、near_intervals、equal_threshold_intervals、near_fraction、near_time_s、equal_threshold_time_s、exposure_s、status |
| repeatability(rows, thresholds, metrics=METRICS) | dict：available、common、pairs、missing四個list |
| compare_recordings(rows, thresholds, metrics=METRICS) | list；同組job對×T配對×metric，每列有兩T下兩job數值、difference_a/b、sign_a/b、status、coverage_status、in_common_all_thresholds |
| time_bins(speed, mask, fs, offset=0, num_bins=3) | list；bin_index、raw_interval、time_interval_s、intervals、exposure_s、low_time_s、moving_time_s、兩candidate、status及局部censored／continuation欄位 |

`rows`是一個job×T一列的dict序列。必需job_id、subject、task、condition、system、fs、threshold_mm_s；兩個candidate可為None，理由從metric_status／status及reason保留。其他欄位不讀。
同組是subject×task×condition×system。同組fs不一致、同job跨T身分/fs不一致、job×T重複、未知T及非法值均ValueError；此單元不負責修復來源衝突。
`metrics`只接受low_speed_fraction及moving_speed_median的子集。不同metric可估集合各自計算，不能因一個缺失裁減另一個。

repeatability統計列包含group keys、fs、metric、threshold_mm_s、set_kind、n_expected、n_present、n、n_unique_recordings、n_pairs、recording_ids、excluded_recording_ids、common_recording_ids、mean、sample_sd、minimum、maximum、status、reason。
AVAILABLE為該T全部有限值；COMMON_ALL_THRESHOLDS要求job在全部設定T均可估。n_expected始終是該組所有job數；n_present是該T有來源列數，n為該metric／集合可估數。兩者不能誤當同一分母。
統計status沿SD可估性：COMPUTED_PROVISIONAL（n≥2）、NOT_ESTIMABLE_NO_REPEATS（n=1）、NOT_ESTIMABLE_NO_VALUES（n=0）；單次mean/min/max仍可描述，sample_sd必null。
pairs列包含job_a/b、value_a/b、signed_difference（B−A）、absolute_difference及pairs_are_independent_samples=false；不把配對數或影格數當樣本數。
missing列對完整母集合×T×metric列出缺來源列或None原因；missing threshold列不會偷偷補數值。

compare_recordings以job_id與T排序固定輸出順序；difference_a/b是各T的job_b−job_a。sign保持精確正負／相等，numerical_near_zero只提供工程精度訊息，不改sign或研究重要性。
status為ORDER_PRESERVED、ORDER_REVERSED、TIE_BOTH、TIE_CHANGED、NOT_ESTIMABLE；coverage_status另分COMMON_ALL_THRESHOLDS與PAIRWISE_ONLY。不表示capture先後，不作跨錄製事件對齊。

time_bins使用floor整數邊界及傳入global mask，包含被上游規則併入移動的低速區間，不重新推斷狀態；bin兩候選不能再平均回全錄製中位數。
局部非空窗left_censored/right_censored保守標true；continues_from_previous_bin／continues_into_next_bin另指出全窗mask是否跨越該切點。空窗候選null、EMPTY_TIME_BIN、counts及曝光0。

## 合成重跑

從版本庫根，使用既有`.venv-analysis`：

```powershell
LabProject/non2run/.venv-analysis/Scripts/python.exe -B LabProject/non2run/verification/motion_time_robustness/summaries/checks.py
LabProject/non2run/.venv-analysis/Scripts/python.exe -B LabProject/non2run/verification/motion_time_robustness/summaries/evidence.py --output LabProject/non2run/verification/motion_time_robustness/summaries/evidence_NEW
LabProject/non2run/.venv-analysis/Scripts/python.exe -B LabProject/non2run/verification/motion_time_robustness/summaries/impact.py --output LabProject/non2run/verification/motion_time_robustness/summaries/IMPACT_NEW.json
```

所有證據產生器拒絕覆寫；evidence_02為最新實作檢核。SPEC_REFERENCE_02只證限制範圍的暫存參考鑑別，舊artifact原bytes保留。
