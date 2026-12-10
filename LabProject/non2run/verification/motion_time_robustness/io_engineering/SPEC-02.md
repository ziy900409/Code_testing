# 來源角色閘門增量 · 事前規格

2026-12-09；承接SPEC.md，舊工程證據及來源快照不改寫。
本輪只修正來源角色適用範圍，不更改三個純計算kernel、操作門檻或方法判定。

| 已知輸入 | 預期 |
|---|---|
| 已封存、未消費的validation角色出現重複 | 不影響本輪所需角色解析；固定五seal仍逐一驗證 |
| 被消費的motion_only_feasibility出現相同值兩筆 | ValueError MISSING_OR_DUPLICATE_CONSUMED_REFERENCE_ROLE |
| 只移除consumed唯一性長度條件 | 新增direct/repository案例須有assertion失敗；errors不得算kill |
| CLI指定新smoke_02.json | 只讀指定路徑；run.json及RUN.ps1保存該選擇，不猜latest |
| 相對smoke路徑 | 依執行工作目錄resolve後驗證及保存 |

已知答案來自固定集合基數及明確路徑語義；不使用研究成績或實驗真值。
正式v2重跑rootIO M0及原五類加consumed_unique共六類突變；三kernel SHA不變時明列重用52項。
assertion_failures、errors、exit_code保持分欄。方法PROVISIONAL，researcher_status_judge留白。
