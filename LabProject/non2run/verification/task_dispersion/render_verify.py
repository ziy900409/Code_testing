"""Render new unit verification from executed artifacts; no user judge is fabricated."""
import hashlib
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,sha


def main():
    original=load(HERE/'CHECKS.json');increment=load(HERE/'label_mapping_01/CHECKS.json')
    regression=load(HERE/'label_mapping_01/REGRESSION.json')
    assert original['all_discriminated'] and increment['all_discriminated']
    assert regression['exit_code']==0 and not regression['assertions'] and not regression['errors']
    candidate='2ec841e6373529f807b6a1c1b56a57ead5189eef'
    rows=[]
    for path in ('LabProject/function/gen_function_001.py','LabProject/non2run/non2run_LargeFlick_main.py',
                 'LabProject/non2run/non2run_SmallFlick_main.py','LabProject/non2run/Statistic_table.py'):
        raw=subprocess.check_output(['git','show',candidate+':'+path],stderr=subprocess.PIPE)
        rows.append(dict(path=path,sha256=hashlib.sha256(raw).hexdigest(),
                         blob=subprocess.check_output(['git','rev-parse',candidate+':'+path]).decode().strip()))
    dump(HERE/'CANDIDATE_SOURCES.json',dict(candidate=candidate,sources=rows,historical_driver_executed=False))
    definitions=[('task_dispersion',HERE,'IMPLEMENTATION_SPEC.md',list(range(7))),
                 ('dispersion_statistics',UNIT/'verification/dispersion_statistics','SPEC.md',list(range(7,13)))]
    for name,folder,spec,indices in definitions:
        assert not (folder/'VERIFY.md').exists()
        lines=[f'# {name} · 實作驗證','',
            f'基線 89a4afa；事前規格 [{spec}]({spec})；候選 2ec841e；實際執行數字由本文件產生器擷取。',
            'SPEC 先於程式；executable checks／oracles 在程式後首次正式驗收前建立，同一agent，非獨立agent盲實作。',
            '研究者已明確選歷史定義重現；方法judge仍暫定，這是允許附限制重現數值的範圍選擇，不代填KB理解。','',
            '## 1. 結論','',
            '實作層：合成已知答案、line trace、M0／mutation與回歸通過。檔案層：真實來源／oracle結果另存研究根目錄，方法與因果限制分列。[執行驗證 CHECKS／label_mapping_01/CHECKS／REGRESSION]','',
            '## 2. 符號','',
            '`raw_indices`＝原始半開樣本界限；fs＝來源Hz；xy＝M2−finger原XY；area＝長度²；matrix＝人×I/B/HS/DA的試次均值；F／p／效果量依明示方法。','',
            '## 3. 合成line trace（工具原文）','',(folder/'TRACE.md').read_text(encoding='utf-8').rstrip(),'',
            '## 4. 執行驗證','',
            '| run | tests | assertions | errors | skips | exit |','|---|---:|---:|---:|---:|---:|']
        for label,r in [('M0 repo importers',original['baseline']['repo']),('M0 independent checks',original['baseline']['checks']),('current full regression',regression)]:
            lines.append(f'| {label} | {r["run"]} | {len(r["assertions"])} | {len(r["errors"])} | {r["skipped"]} | {r["exit_code"]} |')
        lines+=['','| mutation | repo new assertion | checks new assertion | repo/checks new errors | repo/checks exit |','|---|---:|---:|---|---|']
        for i in indices:
            m=original['mutants'][i];a,b=m['repo'],m['checks']
            lines.append(f'| {m["name"]} | {len(a["new_assertions"])} | {len(b["new_assertions"])} | {len(a["new_errors"])} / {len(b["new_errors"])} | {a["exit_code"]} / {b["exit_code"]} |')
        lines+=['','M0 reds按test ID扣除；errors／crash不算kill。repo欄為所有import新模組的test_task_dispersion；完整repo另列。',
            '初版浮點atol=0及未關NPZ的harness失敗留 IMPLEMENTATION_PRECHECK；按既定1e-10及context manager修正，不計為科學缺陷或mutation kill。',
            '原reader只認nominal欄名的真實preflight失敗另留舊研究階段，固定候選Vicon映射增量驗收見label_mapping_01；舊CHECKS／trace保持。','',
            '```json',__import__('json').dumps(original['baseline']['checks']['measurements'],indent=2),'```','',
            '## 5. 方法／impact','',
            '| 決策 | 替代 | impact | judge／判定 |','|---|---|---|---|',
            '| 原濾波與5.99報告／2.45畫圖 | 新係數／新前處理 | 下方IMPACT | 使用者選歷史重現；方法judge暫定 |',
            '| 人內試次等權／每任務Bonferroni family6 | leaf加權／跨任務family12 | 下方IMPACT | 使用者選歷史重現；群組等同性限制保留 |',
            '','```json',(folder/'IMPACT.json').read_text(encoding='utf-8').rstrip(),'```','',
            '## 6. 限制與研究者判定','',
            '原統計runtime未證實；不同儀器的原XY物理可比性／模型適用性不由軟體驗收證明；20秒／Vicon data起點是新確認，故不宣稱與舊15秒／其他起點數值完全相同。',
            '數值可解讀為本次明示歷史定義與新確認窗／起點下的重現，不能以面積較小直接判表現較好。',
            'KB需求見 verification/kb-drafts；沒有替研究者寫理解或更新status.judge。',
            '| 項目 | 研究者判定 |','|---|---|','| 方法judge | 待研究者；範圍選擇不代填整體核可 |','']
        (folder/'VERIFY.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    folder=HERE/'label_mapping_01'
    lines=['# Vicon label mapping 增量VERIFY','',
       '來源與因果範圍見 SPEC；原runner／tests bytes留baseline，只有reader欄名白名單與retry metadata變更，數學單元與舊trace逐bytes保持。','',
       (folder/'TRACE.md').read_text(encoding='utf-8').rstrip(),'','| mutation | repo assertion | checks assertion | errors repo/checks | exit repo/checks |','|---|---:|---:|---|---|']
    for m in increment['mutants']:
        a,b=m['repo'],m['checks'];lines.append(f'| {m["name"]} | {len(a["new_assertions"])} | {len(b["new_assertions"])} | {len(a["new_errors"])} / {len(b["new_errors"])} | {a["exit_code"]} / {b["exit_code"]} |')
    lines+=['','M0兩欄與完整回歸詳CHECKS／REGRESSION；reds已扣除，errors不算kill。這只證明欄位解析，不能認證當年版本／實際貼點或所有研究方法。','']
    (folder/'VERIFY.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    dump(HERE/'SUMMARY.json',dict(repo_tests=regression['run'],repo_skipped=regression['skipped'],
        assertions=0,errors=0,new_tests=8,independent_checks=5,original_mutants=len(original['mutants']),
        incremental_mutants=len(increment['mutants']),all_discriminated=True,method_judge='PROVISIONAL',
        real_results_location='Research root only; no real metrics or statistics copied here.'))
    print('PASS_VERIFY_RENDERED_FROM_EXECUTED_EVIDENCE')


if __name__=='__main__':main()
