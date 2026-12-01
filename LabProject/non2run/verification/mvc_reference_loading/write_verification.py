"""Render executed synthetic evidence verbatim; no hand-entered result counts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace-tool', required=True)
    args = parser.parse_args()
    trace = subprocess.check_output([sys.executable, '-B', args.trace_tool, 'render',
        str(HERE / 'trace_synthetic.json'), '--vars', 'actual,values,name,column,summary,blockers,names',
        '--predict', 'name,column,summary', '--doc-dir', str(HERE)], text=True, encoding='utf-8')
    checks, regression, impact = load('CHECKS.json'), load('REGRESSION.json'), load('IMPACT.json')
    lines = ['# MVC 歷史讀取／通道來源鏈 · 檢核', '',
        '基線 e5ed1807872a3646436b3f1b133f33e598a034b9；事前判準 [SPEC](SPEC.md)。',
        '函式：[load_reference](../../tools/mvc_reference_loading.py#L11)、[resolve_chain](../../tools/mvc_reference_loading.py#L79)。',
        'KB origin/main a5cb69a；MVC 概念未建立／judge 未取得，學習需求沿用 [KB-WRITES](../kb-drafts/KB-WRITES.md)。',
        '', '## 1. 結論', '',
        '實作層由下列執行證據驗收；方法層保持暫定。候選、diagnostic_only 與正式 reference 分開；formal_usable 永遠 False。[執行驗證 CHECKS／REGRESSION／IMPACT]',
        '', '## 2. 符號表', '', '| 符號 | 變數 | shape／單位 | 意義 |', '|---|---|---|---|',
        '| H | actual | scalar／SHA-256 | 本次 immutable 檔案快照 |',
        '| c | name | scalar／label | 明確唯一的轉換後名稱 |',
        '| j | column | scalar／Excel 1-based | 精確 MVC 欄 |',
        '| r | summary | scalar／0-based source row index | audit 定位的摘要 |',
        '', '## 3. 合成 trace', '',
        '輸入是虛構 u/v、a/b、置中摘要、重排、缺對應、未證明來源與公式拒絕；loader 另覆蓋明示 sheet／hash。',
        trace, '', '## 4. 實作驗收（腳本產生）', '',
        f"實際回歸：{regression['run']} 項、通過 {regression['passed']}、跳過 {len(regression['skipped'])}、assertion {len(regression['failures'])}、errors {len(regression['errors'])}、退出碼 {regression['exit_code']}。",
        '', '| 執行 | repo 項數／assertion／errors／exit | checks 項數／assertion／errors／exit |', '|---|---|---|']
    for row in [checks['baseline'], *checks['mutants']]:
        columns = []
        for key in ['repo', 'known_answers']:
            r = row[key]
            columns.append(f"{r['run']} / {len(r['failures'])} / {len(r['errors'])} / {r['exit_code']}")
        lines.append('| ' + row['name'] + ' | ' + ' | '.join(columns) + ' |')
    lines += ['', f"全部由 assertion 揭露：{checks['all_discriminated']}；來源穩定：{checks['sources_stable']}；M0 reds 已扣除：{checks['m0_reds_subtracted']}。",
        'repo 與 checks 使用不同數值 fixture；期待值由手列來源／座標／規則給定，不由正式 helper 產生。errors／crash 不算 kill。',
        '舊 XML／cache 診斷原函式重用；正常／無／過期 cache、錯誤範圍、缺值覆蓋，不建立新的診斷算法。',
        '', '## 5. 方法與影響', '',
        '| 項 | 決策 | 替代方案 | 實測影響 | 依賴概念／status.judge | 判定 |', '|---|---|---|---|---|---|',
        '| M1 | 同一來源的處理順序需證據 | 把條件式分支當實際產出 | 下方 IMPACT | mvc-reference-channel-identity／未取得 | 暫定 |',
        '| M2 | 精確命名與實際貼點分層 | 按位置或猜 identity | 下方 IMPACT | mvc-reference-channel-identity／未取得 | 暫定 |',
        '| M3 | 公式嚴格拒絕、cache 只診斷 | cache 自動提升 | 下方 IMPACT | mvc-denominator-provenance／未取得 | 暫定 |',
        '```json', json.dumps(impact, indent=2), '```',
        '', '## 6. 檔案、因果與未決', '',
        '研究目錄現行 mvc_reference_loading_20261201_03 保存完整歷史來源、原通道／cell、claims、來源前後 hash／size／mtime、獨立核對與 FINAL_HASHES；所有舊階段含 INCOMPLETE 與前版成功 _02 保留。',
        '本輪 _01 因獨立 verifier 誤認有效檔案候選也應是 invalid_reference 而停止，原 assertion／INCOMPLETE 保留；修正為按原 audit 分別判斷 mapping_unresolved／invalid_reference。trace 首 target 路由錯誤亦留 PRECHECK，兩者不算 mutation kill。',
        '新 guard 初始的舊程式 raw bytes／Git bytes 判準被 CRLF 換行轉換揭露；原 Git filter hash 相同，未重寫舊檔。舊證據與新增 index／commit bytes 仍分別逐 bytes 驗證，詳 PRECHECK。',
        '固定候選讀取端的最後列／位置除法已定位；入口覆蓋路徑使同一 selection 的當年 processing_data 順序未決。這不證明真實錯配，也不證明候選是當年產出版本。',
        '目前 pandas 的預設 sheet/cache 來源與當年 engine／版本／使用 bytes 分列；公式解釋 strict 拒絕，不把 invalid_reference 解讀成錯配。',
        '同試次通道到電極紀錄、實際產出版本、MVC 試次／濾波／包絡／最大窗與公式更新／接受依據仍缺；外部文件提供不等於研究者 judge。',
        'Delsys 官方轉換來源接受；舊五項 NOT_RUN、同步、正式窗、EMG 重取樣與頻率保持，沒有真實 iMVC、完整十二人或統計。',
        '', '## 7. 分支導航', '', '[讀取與對應拒絕測試](../../tests/test_mvc_reference_loading.py) · [獨立已知答案](checks.py) · [來源報告工具](probe.py) · [獨立檔案核對](independent.py) · [新 guards](guards.py)',
        '', '## 8. 研究者判定', '', '| 項目 | 判定與依據 |', '|---|---|', '| M1／M2／M3 方法核可 | 待研究者，未代填 |', '']
    (HERE / 'VERIFY.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    print('PASS VERIFY generated from trace/checks/regression/impact bytes.')


if __name__ == '__main__':
    main()
