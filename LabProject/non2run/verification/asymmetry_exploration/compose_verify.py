"""Compose implementation evidence from executed synthetic outputs only."""
from pathlib import Path
import json
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
checks=json.loads((HERE/'CHECKS.json').read_text(encoding='utf-8'))
regression=json.loads((HERE/'SYNTHETIC_REGRESSION.json').read_text(encoding='utf-8'))
impact=json.loads((HERE/'IMPACT.json').read_text(encoding='utf-8'))
trace=subprocess.check_output([sys.executable,'-B',
    'C:/Users/Hsin.YH.Yang/.codex/skills/sci-code-verify/scripts/trace.py','render',
    str(HERE/'trace_synthetic.json'),'--vars','raw,filtered,u,v,angles','--predict','u,v,angles',
    '--doc-dir',str(HERE)],text=True,encoding='utf-8')
lines=['# 四任務探索 · 實作層檢核','',
       '本單元沒有替研究者核可方法或填寫理解。真實資料、實際納入與結果只在研究區。',
       '新增duration組裝與joint模型已執行合成檢查；舊角度／統計單元不重跑證據產生器。',
       '', '## 已執行回歸','', '| 範圍 | 測試數 | 退出碼 |','|---|---:|---:|']
for name,r in regression.items():
    match=re.search(r'Ran (\d+) tests?',r['output'])
    lines.append(f"| {name} | {match.group(1) if match else 'unknown'} | {r['exit_code']} |")
lines+=['','## 暫存副本突變','',
        '| 注入錯誤 | 退出碼 | assertion failures | errors |','|---|---:|---:|---:|']
for name,r in checks.items():
    if isinstance(r,dict):lines.append(f"| {name} | {r['exit_code']} | {r['assertion_failures']} | {r['errors']} |")
lines+=['','各突變只改暫存tools副本，M0沒有紅燈。Crash不算殺死突變；原始輸出見CHECKS.json。',
        '', '## 合成影響量','', '```json',json.dumps(impact,ensure_ascii=False,indent=2),'```','',
        '上述兩段姿勢與切換時間皆為假設，非真實受試者數值。','',
        '## 執行追蹤','',trace,'',
        '## 方法項','',
        '| 項目 | 決策／替代 | 影響範圍 | 狀態 |','|---|---|---|---|',
        '| 正式窗 | GridShot150秒、其餘20秒／錯用同窗 | IMPACT.json | 研究者明示窗長；來源起點限制保留 |',
        '| 角度 | MR四點3D／解剖平面角 | 已知角、第四點、旋轉、20秒逐array一致 | 幾何定義明示；生理與filter方法暫定 |',
        '| 模型 | 人內／間REML+產品／混合人內間或漏產品 | block-REML oracle、centering與產品突變 | 暫定，小群組Wald限制 |',
        '| EMG | 來源可追溯舊表／原始重算 | 同集合重算，160比較固定家族 | 探索來源獲授權；單位、同步、MVC與生理解讀暫定 |',
        '| 中介 | 係數差／因果間接效果 | 僅保留同樣本baseline與joint係數 | 不作因果中介判定 |','',
        '## 學習需求與研究者判定','',
        '[待建立概念](kb-drafts/KB-WRITES.md)；方法judge未提升。研究者判定欄保留空白。',
        '| 方法項 | 研究者判定 |','|---|---|','| 正式方法適切性 | |','',
        '## 增量缺陷修正','',
        '首次工作簿組裝遇到openpyxl EmptyCell無coordinate；改用明示列欄座標並新增缺值／公式合成測試。',
        'retry紀錄曾早於目的地初始化而拒絕啟動；已調整順序並新增保留前次bytes的合成入口測試。',
        '未完成研究目錄不覆寫；修正後使用新研究目錄。']
(HERE/'VERIFY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('SYNTHETIC_VERIFY_COMPOSED')
