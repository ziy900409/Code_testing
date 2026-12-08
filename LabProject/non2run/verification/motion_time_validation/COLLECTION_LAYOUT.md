# 補錄排程附錄 · 待研究者確認設備能力

依 experimental-design 整理；這是方法可行性的機械參考錄製，不是受試者效果比較。原COLLECTION_PLAN.md的設備、五種情境、誤差預算及新舊配置外推界線全部保留。
獨立單位為一次重新開始的C3D錄製；setting及acceptance必須不同檔案、不同hash。影格、片段及同錄製的多個門檻不能當作獨立重複。
依instrument／configuration／原生fs分組；設定系列先完成並封存政策，才開啟驗收系列。組內操作順序以seed=618731固定排列，避免把所有慢速或靜止固定排在同一時間位置；不作儀器因果效果比較。
COLLECTION_LAYOUT.csv為32個「計畫中的錄製位置」，兩儀器各有setting／acceptance的8種操作；不是已收集參考，不包含真值、實際速度或已核可精度。
每一位置至少一個獨立檔案只足以檢查流程可行性，不能建立通用準確率或可靠性CI；需要精確度估計時須另依誤差預算規劃獨立重複數。
命令速度不是實際速度。短片段與T附近軌跡須以編碼器確認實際達成的速度及切換時間；設備無法達成就記不可行，不得用理想指令替代。
同時記day、operator、camera_config、calibration_id、fs、processing_version、order、rawfile hash；每個原生fs／配置均保留完整情境，不能靠重採樣補齊。
若無法恢復舊配置，此排程只驗證新配置。所有方法容差、參考精度與研究者status.judge仍待判定。

重建CSV（純規劃資料；既有檔案不覆寫）：

```python
import csv, random
from pathlib import Path
scenarios = ['stationary', 'slow_0.5', 'slow_2', 'fast_10', 'fast_60', 'switch', 'short', 'near_all_six_T']
rng = random.Random(618731)
rows = []
for instrument in ['Vicon', 'Cortex']:
    for split in ['setting', 'acceptance']:
        order = scenarios.copy(); rng.shuffle(order)
        for i, scenario in enumerate(order, 1):
            rows.append(dict(planned_id=f'planned_{instrument}_{split}_{i:02}', instrument=instrument,
                configuration_id='TO_BE_RECORDED', native_fs='TO_BE_RECORDED', split=split,
                order=i, scenario=scenario, achieved_motion='NOT_YET_MEASURED', c3d_sha256=''))
with Path('COLLECTION_LAYOUT_NEW.csv').open('x', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
```
