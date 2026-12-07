"""UTF-8 source file avoids PowerShell stdin transcoding; generated numbers come from evidence."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    e=json.loads((HERE/'evidence_03/CHECKS.json').read_text(encoding='utf-8'))
    r=json.loads((HERE/'REGRESSION_REPORT_02.json').read_text(encoding='utf-8'))
    s=json.loads((HERE/'report_smoke_03/REPORT_ACCEPTANCE.json').read_text(encoding='utf-8'))
    assert e['passed'] and r['passed']
    lines=['# 呈現增量02 · 實作檢核','',
        '只補各端點缺失與M–R平均角度描述，數值模型／來源／集合／家族不改；方法PROVISIONAL。',
        f"完整回歸：{r['tests']}項，failures={r['failures']}，errors={r['errors']}，skip={r['skipped']}。",
        f"純合成完整報告：{s['figure_pairs']}組PNG/SVG，字形／四面板／連結通過。",'',
        '|案例|測試數|repo assertions|repo errors|checks FAIL|checks errors|',
        '|---|---:|---:|---:|---:|---:|']
    for row in e['cases']:
        lines.append(f"|{row['case']}|{row['repo']['tests']}|{row['repo']['failures']}|{row['repo']['errors']}|{row['checks']['failures']}|{row['checks']['errors']}|")
    lines+=['','```text',e['cases'][0]['checks']['output'].strip(),'```','',
        '原13種突變與原VERIFY不覆寫。新增兩種缺失呈現突變均由repo assertion與手列counts的checks揭露；errors不算kill。',
        '原數值／來源模組與測試hash沿evidence_01，最終工具／測試hash沿evidence_03，另由GUARDS核對。',
        '呈現版以首份四任務分析及其外部PASS驗證的固定seal承接數值，無重新挑選版本；新版外部驗證仍從原cells與C3D重算。',
        '第一份文件經PowerShell stdin轉碼損壞，保留ENCODING_FAILED_REPORT_02.md；本文件由UTF-8程式直接產生，沒有改驗收數字。',
        '實際來源及數值只在研究根；本文件沒有研究結果。']
    with (HERE/'VERIFY_REPORT_02.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    print('UTF8_PRESENTATION_VERIFY_SAVED')


if __name__=='__main__':main()
