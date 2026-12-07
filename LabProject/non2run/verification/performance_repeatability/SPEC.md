# 重複試次成績 · 事前規格

介面 repeatability(frame,endpoint,expected_trials)、sd_contrast(summary,comparator,complete_only=True)。

- 每人×任務×條件×端點保留有效逐次值、capture 標籤、n、mean、sample SD ddof=1。
- n<2→NOT_ESTIMABLE_SINGLE_TRIAL 或 NOT_ESTIMABLE_NO_VALID_TRIALS，SD=null；GridShot→NOT_ESTIMABLE_NO_REPEATS，缺擊殺數另列 NOT_AVAILABLE_COLUMN。
- 預期試次數由 P0 核實後明示；完整集合兩條件都達預期且數相等。另列所有至少兩次者、標記不等次數。
- SD 差 B−C 只描述；不輸出優越性 p 或穩定標籤；capture 僅配對順序。
- 合成 10/20/30→mean20、SD10；單次20→null；GridShot 多列仍拒絕跨試次一致性；獨立 statistics.stdev 與手列集合 rtol=atol=1e−9。

方法 PROVISIONAL；三試次 SD 含趨勢與波動，不能當可靠的個人變異常數。
