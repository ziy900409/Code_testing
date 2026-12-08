"""Write new verification from executed synthetic evidence; never overwrites it."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
def load(name):return json.loads((HERE/name).read_text(encoding='utf-8'))


def main():
    evidence=load('evidence_04/CHECKS.json');regression=load('REGRESSION_FINAL.json')
    assert evidence['passed'] and regression['passed']
    tracer=Path.home()/'.codex/skills/sci-code-verify/scripts/trace.py'
    trace=subprocess.check_output([sys.executable,'-B',str(tracer),'render',str(HERE/'trace_synthetic.json'),
        '--vars','values','--predict','<return>','--doc-dir',str(HERE)],encoding='utf-8')
    lines=['# 個人條件反應 · 實作檢核','',
       '> 方法狀態 PROVISIONAL；實作驗收不提升 status.judge。',
       '## 實作結果',
       f"M0：{evidence['results'][0]['tests']} 項、{evidence['results'][0]['failures']} failures、{evidence['results'][0]['errors']} errors；突變 assertion 攔截 {sum(r['killed'] for r in evidence['results'][1:])}/{len(evidence['results'])-1}。",
       f"完整回歸：{regression['tests']} 項、{regression['failures']} failures、{regression['errors']} errors、{regression['skipped']} skip。",
       '完整證據：[CHECKS](evidence_04/CHECKS.json)、[回歸](REGRESSION_FINAL.json)、[throwaway 參考](SPEC_REFERENCE.json)、[合成報告](smoke_02/SMOKE.json)。',
       'SPEC 在實作前固定；throwaway 參考的鑑別執行在初版實作之後，未宣稱 reference-first。參考只驗聚合核心，完整來源契約由正式合成測試及獨立 oracle 核對。',
       'evidence_01 的 capture 突變造成 errors，未算成功；補 membership assertion 後 evidence_02 全通過。新增 cell 測試後 evidence_03 因 scratch 漏拷 reproduction_io 使 M0 error；evidence_04 補齊依賴，全為受控 assertion。舊證據均保留。',
       '## 符號',
       '| 符號 | 單位 | 意義 |','|---|---|---|',
       '| Δx | mm²／度 | 同一人的共同有效試次條件均值 B−C |',
       '| ΔScore | 原單位 | 與 x 完全同錄製集合的條件均值 B−C |',
       '| n_B、n_C | 次 | 實際共同有效錄製數 |',
       '## 合成追蹤（腳本輸出）',trace,
       '## 突變（腳本輸出）',
       '| 錯誤 | assertion failures | errors | exit | killed |','|---|---:|---:|---:|---|']
    lines += [f"| {r['name']} | {r['failures']} | {r['errors']} | {r['exit']} | {r['killed']} |" for r in evidence['results']]
    lines += ['## 方法項與學習需求',
       '| 決策 | 替代 | 實測影響 | status.judge／判定 |','|---|---|---|---|',
       '| 共同集合、各自缺失 | 端點分開平均／全域完整 | [合成 impact](IMPACT.json)；真實集合差只留研究階段 | 未提升／PROVISIONAL |',
       '| 試次及受試者等權 | 按人錄製數加權 | [合成 impact](IMPACT.json) | 未提升／PROVISIONAL |',
       '| 可用試次＋完整敏感度 | 只用完整者 | [合成 impact](IMPACT.json)；真實各圖 n | 未提升／PROVISIONAL |',
       '| sample SD 至少兩次；無個人 CI | 單次填0／自動CI | 已知答案及突變 | 未提升／PROVISIONAL |',
       '學習需求留本專案：共同集合缺失偏差、少試次量測誤差、個人條件差與人內斜率的差別；未寫其他 KB。',
       '## 來源、核對與界線',
       '真實來源及結果只寫研究階段。新增 oracle 不呼叫正式聚合，獨立枚舉來源與集合、statistics 均值／sample SD、B−C、等權摘要、四象限及每圖名單；原 cells 另重讀。',
       '原始動作訊號演算法沿既有固定 seal 的外部 PASS；沒有將本輪聚合 oracle 冒稱新的全訊號獨立驗證。',
       '本輪不作相關顯著性檢定、回歸、跨條件逐試次時間配對、穩定受益者分類、因果或中介解釋。',
       '## 研究者判定',
       '| 項目 | 研究者填寫 |','|---|---|','| 方法判定／學習狀態 | |','']
    with (HERE/'VERIFY.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))


if __name__=='__main__':main()
