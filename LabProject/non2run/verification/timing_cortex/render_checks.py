"""Repair generated presentation from the unchanged historical CHECKS.json."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    checks = json.loads((HERE/'CHECKS.json').read_text(encoding='utf-8'))
    b = checks['baseline']
    path = HERE/'VERIFY.md'
    original = path.read_text(encoding='utf-8')
    start = original.index('## 自動產生的合成與錯誤注入結果')
    stop = original.index('## 自動產生的新定義追蹤')
    lines = ['## 自動產生的合成與錯誤注入結果', '',
        f"M0：執行 {b['run']} 項；assertion 失敗 {len(b['failures'])}；errors {len(b['errors'])}；跳過 {b['skipped']}。", '',
        '| 錯誤副本 | assertion 失敗 | errors | 結果 |', '|---|---:|---:|---|']
    for r in checks['mutants']:
        lines.append(f"| {r['name']} | {len(r['failures'])} | {len(r['errors'])} | {r['status']} |")
    lines += ['', f"錯誤類型：{len(checks['mutants'])}；全部被 assertion 揭露：{checks['all_discriminated']}。",
        f"驗證期間來源穩定：{checks['sources_stable_during_checks']}；原 timing 驗證與共用 timing.py 保持 {checks['legacy_verification_and_shared_timing_unchanged_from']}。",
        '詳細 test ID 與來源 SHA-256：CHECKS.json；方法敏感度：IMPACT.json。',
        '本次僅修復呈現編碼；不重寫原始 CHECKS、trace 或驗收結果。', '']
    path.write_text(original[:start]+'\n'.join(lines)+'\n'+original[stop:], encoding='utf-8')
    print('PASS UTF-8 presentation regenerated from unchanged historical evidence.')


if __name__ == '__main__':
    main()
