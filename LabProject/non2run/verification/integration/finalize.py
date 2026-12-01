"""Render new VERIFY documents from executed synthetic evidence, never method approvals."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_io import dump, load, sha


def main():
    checks, regression = load(HERE / 'CHECKS.json'), load(HERE / 'REGRESSION.json')
    assert checks['all_discriminated'] and checks['sources_unchanged']
    assert regression['exit_code'] == 0 and not regression['assertions'] and not regression['errors']
    assert all(sha(UNIT / p) == h for p, h in checks['sources'].items())
    units = {
        'integration': ('可追溯驅動與合成整合', list(range(8)), ('composed_filter', 'raw_peak', 'spatial', 'cross_person')),
        'aggregation': ('彙整與統計介面', [8, 9], ('hierarchy',)),
        'comparison': ('可追溯比對介面', [10, 11, 12], ('comparison_hand',)),
    }
    for name, (title, indices, measured_names) in units.items():
        folder = UNIT / 'verification' / name
        if (folder / 'VERIFY.md').exists(): raise ValueError('VERIFY already exists; preserve baseline.')
        lines = [f'# {title} · 檢核', '',
            '2026-12-01；起始 HEAD ce558a8；候選 2ec841e；先寫 [SPEC](SPEC.md)，再實作／執行；同一 agent，不宣稱獨立 agent 盲實作。',
            'KB origin/main a5cb69a；judge=null／未建立，方法核可 NONE。既有科學單元未修改，未重跑舊證據產生器。', '',
            '## 1. 結論', '',
            '實作層：下列新合成／整合判準通過；檔案層：新證據 hash 另由 integration/guards.py 核對；方法層：未核可。[執行驗證 ../integration/CHECKS.json、REGRESSION.json]',
            '真實 task adapter 尚未實作／驗收；本輪不能宣稱完整單試次、十二人、正式統計或舊結果數值重現。', '',
            '## 2. 符號與來源', '',
            '`window`：秒與原始半開 indices；`dindex`：精確名稱的分母原序索引；`mean`：明示層級 mean；`difference/limit`：同單位差與事前容差。',
            '實際 API、shape、單位、定義及未決方法以本 SPEC 為準；固定候選來源見 ../computation_inventory/SOURCES.json。', '',
            '## 3. 執行 trace（工具原文）', '', (folder / 'TRACE.md').read_text(encoding='utf-8').rstrip(), '',
            'trace 只顯示新組裝／hierarchy／comparison 的選定行，舊函式原 trace 保留；合成 recipe 不是完整 task adapter。', '',
            '## 4. 執行判準', '', '| 欄位 | run | assertion | errors | skipped | exit |', '|---|---:|---:|---:|---:|---:|']
        for label, r in [('完整 repo', regression), ('M0 repo 新模組 importers', checks['baseline']['repo']),
                         ('M0 獨立 checks', checks['baseline']['checks'])]:
            lines.append(f'| {label} | {r["run"]} | {len(r["assertions"])} | {len(r["errors"])} | {r["skipped"]} | {r["exit_code"]} |')
        lines += ['', '| mutation | repo 新 assertion | checks 新 assertion | repo/checks 新 errors | repo/checks exit |',
                  '|---|---:|---:|---|---|']
        for i in indices:
            m = checks['mutants'][i]
            a, b = m['repo'], m['checks']
            lines.append(f'| {m["name"]} | {len(a["new_assertions"])} | {len(b["new_assertions"])} | {len(a["new_errors"])} / {len(b["new_errors"])} | {a["exit_code"]} / {b["exit_code"]} |')
        lines += ['', 'M0 reds 按 test ID 扣除；errors／crash 不算 kill。repo 欄為所有匯入新模組的 test_reproduction.py；完整 repo 另列，沒有重跑舊 mutation 產生器。',
            'cutoff 傳遞 mutation 只有獨立 BA oracle 揭露，repo 欄缺口如實保留；其餘兩欄覆蓋詳 CHECKS。', '', '```json']
        measurements = {k: v for k, v in checks['baseline']['checks']['measurements'].items()
                        if any(s in k for s in measured_names)}
        lines += [json.dumps(measurements, indent=2), '```', '', '## 5. 方法與 impact', '',
            '| 項 | 決策／替代方案 | 量測 | 概念／judge | 方法判定 |', '|---|---|---|---|---|',
            '| M1 ⏰ | 合成 recipe、等權層級、exact-key／容差只作診斷；正式來源／窗／MVC／統計與配對仍缺 | 下方 IMPACT | READINESS／KB-WRITES：未取得 | 暫定，未代填研究者核可 |',
            '| M2 | 嚴格來源／缺失／重複拒絕，替代靜默排除／補值不獲授權 | 拒絕分支及 mutation | 輸入完整性／未取得 | 工程保守拒絕非科學方法核可 |', '',
            '```json', (folder / 'IMPACT.json').read_text(encoding='utf-8').rstrip(), '```', '',
            '## 6. 具體未決與限制', '',
            '[READINESS](../../READINESS.md) 列來源名冊、正式窗／missing／延遲／重取樣、MVC／通道／校正、峰／頻譜／ellipse 與方法判定缺件。',
            'aggregation：沒有正式統計方法與納入集合，未實作檢定，因此沒有統計量／效果量／CI 可驗；後續先補獨立 SPEC 與 oracle，不能將此介面通過稱正式統計已驗。',
            'comparison：沒有認證真實 pairs／容差，舊公式與 cache 只引用既有檔案診斷；不推論任一版本正確或差異因果。',
            'integration：合成空間圖與逐步值已存；實際 raw C3D／CSV task adapters、角微分與全部正式輸出／圖的端到端驗收仍未完成。', '',
            '## 7. 導航與研究者判定', '',
            '[新 tests](../../tests/test_reproduction.py) · [獨立 checks](../integration/checks.py) · [執行數字](../integration/CHECKS.json) · [學習需求](../kb-drafts/KB-WRITES.md)', '',
            '| 判定 | 研究者填寫 |', '|---|---|', '| M1／M2 | 待研究者，不代填 |', '']
        (folder / 'VERIFY.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    dump(HERE / 'SUMMARY.json', dict(repo_tests=regression['run'], repo_passed=regression['run'] - regression['skipped'],
         repo_skipped=regression['skipped'], new_repo_tests=checks['baseline']['repo']['run'],
         independent_checks=checks['baseline']['checks']['run'], mutants=len(checks['mutants']),
         mutation_assertion_discrimination=checks['all_discriminated'], new_mutation_errors=0,
         full_trial_reproduced=False, formal_cohort_passed=False, statistics_executed=False,
         real_numerical_comparison=False, method_approval='NONE'))
    with (UNIT / 'PROGRESS.md').open('a', encoding='utf-8', newline='\n') as f:
        f.write('\n本階段最終合成驗收（由 integration/finalize.py 產生）：repo '
                f'{regression["run"]} 項、通過 {regression["run"] - regression["skipped"]}、既有跳過 {regression["skipped"]}；'
                f'新整合 {checks["baseline"]["repo"]["run"]} 項，獨立 checks {checks["baseline"]["checks"]["run"]} 項，'
                f'{len(checks["mutants"])} 類 mutation 全由 assertion 揭露、無新增 errors。正式研究方法核可 NONE。\n')
    print('PASS_VERIFY_DOCUMENTS_RENDERED_FROM_EXECUTED_EVIDENCE')


if __name__ == '__main__':
    main()
