"""Synthetic-only incremental verification document from captured check outputs."""
from pathlib import Path
import json

here=Path(__file__).resolve().parent
c=json.loads((here/'CORTEX_CHECKS.json').read_text(encoding='utf-8'))
lines=['# Cortex分期對照 · 增量驗收','',
       '研究者已確認分頁身分與capture試次政策；原staging值不改。科學方法judge維持暫定。','',
       '## 合成實作檢查','',
       '| 執行 | 退出碼 | assertions | errors |','|---|---:|---:|---:|']
for k,v in c.items():
    if isinstance(v,dict):lines.append(f"| {k} | {v['exit_code']} | {v['assertion_failures']} | {v['errors']} |")
lines+=['','M0與突變均執行同一合成測試套件，只有暫存tools副本改動；原始輸出見CORTEX_CHECKS。',
        '涵蓋分頁與檔名前綴不同、capture/staging兩政策、GridShot補錄、打亂列、缺來源、重複key與來源／start拒絕。','',
        '## 真實執行驗收範圍','',
        '來源angle階段與成績配對政策分離；舊angle只在來源SHA、身分、task/product、窗長與原索引相同時重用。',
        '重用訊號array另核對mean、SD及原索引；新來源重讀C3D，以BA/scalar atan2獨立核對。',
        '分期／成績原cells與原值、來源映射、兩套trial、score_link_trial、例外與缺件均在研究區。',
        '新模型用同一既有REML規格與固定多重比較；EMG是否重用由同試次集合與全部cell數值檢查判定。',
        '研究區的inputs_before/after、reuse_checks、angle_oracle_checks、emg_reuse_checks、emg_joint_oracle_checks與seal為逐項證據。',
        '真實數字與對象不搬入repo。舊成功與INCOMPLETE保持bytes；來源缺件不補零、不猜配。','',
        '## 方法項','',
        '| 項目 | 依據 | 狀態 |','|---|---|---|',
        '| 分頁→Score身分 | 研究者明示、唯一檔案鏈 | 來源事實已確認 |',
        '| Score→capture trial | 研究者明示，原staging值保留 | 配對政策已確認 |',
        '| GridShot補錄 | 唯一分期任務與Score key | 保留檔名差異 |',
        '| 角度、filter、模型與CI | 沿用既有SPEC與驗收 | 方法judge未提升 |',
        '| EMG生理／同步／MVC與因果中介 | 舊表限制不變 | 未驗證，不作中介因果宣稱 |','',
        '初次增量預檢遇到分期表內不在目前來源清單的舊列；保留未完成stage，加入缺件列明示與合成拒絕檢查後另建新stage。']
(here/'CORTEX_VERIFY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('CORTEX_SYNTHETIC_VERIFY_COMPOSED')
