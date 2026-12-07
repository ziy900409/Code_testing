# B 配對對比 · 事前規格

介面 condition_cells(frame,metric)、paired_contrast(cells,comparator,family,min_people=6)。每次單任務、單指標。

- 每人×條件先等權平均有效試次；每對比各取 B/C 皆有效的人，d=B−C，受試者等權。
- 輸出個人值、試次數、群體平均差／median、sample SD、SE、df=n−1、paired t 原始及固定 Bonferroni 同時 95%CI／p。
- 六對以下 DESCRIPTIVE_ONLY；空集合不可估。零 SE 明確記 DEGENERATE_DIFFERENCES，不假裝有效 paired t。
- Score 家族9、其他成績12、主要動作18；不可估者不縮小。margin=null 一律 NOT_ASSESSED_NO_MARGIN。
- 已知答案 B=30/C=20→10；增加某人試次不改群體權重；缺 HS 不影響 B/I；scipy.ttest_rel 與手算區間 rtol=atol=1e−9。
- 完整預期試次敏感度另列；成績、動作全集各自形成，不以其他欄位缺失刪除。

方法 PROVISIONAL；動作差正號只表示數值較大。
