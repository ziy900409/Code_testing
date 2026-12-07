# 成績—動作來源規格

依 [執行計畫](../../PERFORMANCE_MOTION_EXECUTION_PLAN.md) P0–P1；來源目錄與 seal 只記研究區。

- 入口明示已驗次要端點交付及其獨立驗證；查驗 PASS、report 相對路徑、固定 seal 及 checks，再沿 source_chain 的角度／配對來源查驗，不按日期挑版本。
- jobs 為動作母集合；重讀原 workbook cell/value/type/cache/location，沿 capture 政策重新配對並核對既驗 pairs。EMG 不參與納入。
- 保留所有原成績列及配對失敗；有效成績描述不要求有效動作。重複鍵全部隔離，不任選一列。
- 主鍵 subject×task×condition×capture_trial；全域身分不可跨系統合併。Cortex GridShot 用唯一正式分期／補錄政策。
- 每一來源重驗 bytes hash；只有指定成績工作簿容許全部原 cell 完全相同的例外，保存新舊 hash。其餘 hash 不符停止受影響運算。
- 每錄製保存 fs、原標籤、唯一白名單映射、單位比例、start−1 半開窗、來源／staging／score 試次。Vicon 從首樣本起，不再扣 first_frame。
- heading 所需 M1/M2/M3/中指近端整窗有效；不要求 M4 或 plane 幾何，不補值。M–R 獨立有效。
- 先以 P0 核實每條件原成績試次與動作數；預期三次以既驗母集合及原成績標籤一致為依據。不把 capture 當執行時間順序。
- 真實來源／值／例外只寫資料根下新 6.Reproducibility 階段；失敗保留 INCOMPLETE。輸入、舊封存前後 hash 不變才 seal。
