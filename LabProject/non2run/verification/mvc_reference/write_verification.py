"""Paste executed checks/trace/impact verbatim into VERIFY; no study inputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace-tool', type=Path, required=True)
    args = parser.parse_args()
    checks = json.loads((HERE / 'CHECKS.json').read_text(encoding='utf-8'))
    regression = json.loads((HERE / 'REGRESSION.json').read_text(encoding='utf-8'))
    render = []
    for case in ['reordered_request', 'formula_rejected', 'unresolved_request']:
        process = subprocess.run([sys.executable, '-B', str(args.trace_tool), 'render', str(HERE / 'trace_synthetic.json'),
                                  '--case', case, '--vars', 'summary_index,denominator,maximum,denominators,missing',
                                  '--predict', 'denominator,denominators', '--doc-dir', str(HERE)],
                                 capture_output=True, text=True, encoding='utf-8', check=True)
        render.append(process.stdout.strip())
    base = checks['baseline']
    lines = ['# MVC 參考表 · 實作與方法分層檢核', '',
             '基線 `3e86dd6cc0dce62d72a11921422858e485000097`；函式：[audit_reference](../../tools/mvc_reference.py#L9)、[align_reference](../../tools/mvc_reference.py#L53)。',
             '事前判準：[SPEC.md](SPEC.md)；KB `origin/main a5cb69ab9edaba5d951831fd12896ad221bfeb51`，兩項 MVC 概念未建立／judge 未取得。', '',
             '## 1. 結論',
             '實作判準由下方執行證據通過；方法維持暫定，未將 cache 診斷提升為正式 reference。[執行驗證 CHECKS.json、REGRESSION.json]', '',
             '## 2. 符號表', '| 符號 | 變數 | shape／單位 | 意義 |', '|---|---|---|---|',
             '| c | channel | scalar／label | 原始精確通道名稱 |',
             '| d_c | denominator | scalar／原表單位 | 唯一摘要列原 cell |',
             '| m_c | maximum | scalar／原表單位 | 同通道所有來源列最大值 |',
             '| D | denominators | requested 長度／原表單位 | 依要求名稱順序的分母 |', '',
             '## 3. 合成追蹤',
             '輸入為 a/b 合成表、摘要列置中、要求重排、公式摘要與不存在名稱；沒有真實數值。',
             '\n\n'.join(render), '', '## 4. 實作驗收（腳本產生）',
             f"實際工作樹回歸：{regression['run']} 項、通過 {regression['passed']}、跳過 {len(regression['skipped'])}、assertion {len(regression['failures'])}、errors {len(regression['errors'])}、退出碼 {regression['exit_code']}。",
             f"暫存 M0 全體 repo：{base['repo']['run']} 項、跳過 {base['repo']['skipped']}、assertion {len(base['repo']['failures'])}、errors {len(base['repo']['errors'])}、退出碼 {base['repo']['exit_code']}。",
             f"獨立已知答案：{base['known_answers']['run']} 項、assertion {len(base['known_answers']['failures'])}、errors {len(base['known_answers']['errors'])}、退出碼 {base['known_answers']['exit_code']}。", '',
             '| 正式模組注入 | repo 新 assertion | checks 新 assertion | 新 errors（repo／checks） | 退出碼（repo／checks） |',
             '|---|---:|---:|---|---|']
    for mutant in checks['mutants']:
        repo, known = mutant['repo'], mutant['known_answers']
        lines.append(f"| {mutant['name']} | {len(repo['new_failures'])} | {len(known['new_failures'])} | {len(repo['new_errors'])} / {len(known['new_errors'])} | {repo['exit_code']} / {known['exit_code']} |")
    lines += ['', f"全部由 assertion 揭露：{checks['all_discriminated']}；來源穩定：{checks['sources_stable']}；M0 reds 已扣除：{checks['m0_reds_subtracted']}。",
              '參考實作 SPEC_CHECKS 保留；上表獨立針對正式模組。errors／crash 不算 kill；既有 symlink 權限跳過保留。',
              '已知答案手算見 [checks.py](checks.py)；公式／cache／shared XML 與缺值拒絕見 [合成測試](../../tests/test_mvc_reference_xml.py)。', '',
              '## 5. 方法與影響', '| 項 | 決策 | 替代方案 | 實測影響 | 依賴概念／status.judge | 判定 |', '|---|---|---|---|---|---|',
              '| M1 | 精確唯一通道名及要求順序 | 按位置或套候選字典 | 下方 IMPACT | mvc-reference-channel-identity／未取得 | 暫定；實際通道／肌群未核可 |',
              '| M2 | 逐通道所有來源列最大值／唯一摘要 | 採最後列或跨通道共用最大值 | 下方 IMPACT | mvc-denominator-provenance／未取得 | 暫定；原試次、濾波／包絡／最大窗另待證據 |',
              '| M3 | 嚴格拒絕公式與缺值 | 接受 cache 或略過缺值 | 下方 IMPACT | mvc-denominator-provenance／未取得 | 暫定；診斷一致仍不升格 |',
              '```json', (HERE / 'IMPACT.json').read_text(encoding='utf-8').strip(), '```', '',
              '## 6. 學習與檔案證據',
              '概念／必要來源／卡住項目見 [KB-WRITES](../kb-drafts/KB-WRITES.md)；未擴寫限定其他研究專案的 KB 佇列。',
              '真實 cell、數值與完整報告只在研究根目錄：現行 `6.Reproducibility/mvc_reference_20261201_04/`；`_01` 原封存、`_02` 失敗 INCOMPLETE、`_03` 前版成功封存均保留。',
              '檔案層：獨立 XML／Decimal／pandas、逐格 raw/cache、候選 AST 與前後 hash 核對；公式拒絕保持，未推論通道錯配。',
              '因果層：本次拒絕由原 cell 公式型態解釋；不證明當年使用、cache 重算時間、原 MVC 計算或硬體完整性。',
              '研究者官方轉換來源確認已接受；當年版本／選項未決，舊五項 NOT_RUN 不變。', '',
              '## 7. 未追蹤分支導航',
              '[結構／缺值／非正分母測試](../../tests/test_mvc_reference.py) · [全部拒絕分支來源](../../tools/mvc_reference.py) · [獨立檔案 reader](verify_report.py)', '',
              '## 8. 研究者判定', '| 項目 | 判定與依據 |', '|---|---|', '| M1／M2／M3 方法核可 | 待研究者，未代填 |']
    import re
    text = re.sub(r'(?m)(^#{1,6} .*)\n(?!\n)', r'\1\n\n', '\n'.join(lines) + '\n')
    (HERE / 'VERIFY.md').write_text(text, encoding='utf-8')
    print('PASS VERIFY rendered from executed synthetic evidence; no method approval.')


if __name__ == '__main__': main()
