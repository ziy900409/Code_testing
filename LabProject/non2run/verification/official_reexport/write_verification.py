"""Render measured synthetic results; never write old verification units."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('--trace-tool',required=True,type=Path);a=p.parse_args()
    checks=json.loads((HERE/'CHECKS.json').read_text(encoding='utf-8'));b=checks['baseline'];r=b['repo'];k=b['known_answers']
    trace=subprocess.check_output([sys.executable,'-B',str(a.trace_tool),'render',str(HERE/'trace_synthetic.json'),
        '--vars','code','--predict','code','--doc-dir',str(HERE)],text=True,encoding='utf-8')
    lines=['# 官方入口證據 · 分層驗證','',
        '事前規格：[SPEC.md](SPEC.md)；來源：[SOURCES.md](SOURCES.md)。本單元沒有科學訊號轉換。','',
        '## 實作層（腳本產生）',
        f"M0 repo：{r['run']} 項；通過 {r['run']-r['skipped']-len(r['failures'])-len(r['errors'])}；跳過 {r['skipped']}；assertion {len(r['failures'])}；errors {len(r['errors'])}。",
        f"獨立已知答案：{k['run']} 項；assertion {len(k['failures'])}；errors {len(k['errors'])}；退出碼 {k['exit_code']}。",
        '| 注入 | repo assertion | 已知答案 assertion | errors（repo／checks） | 退出碼（repo／checks） |',
        '|---|---:|---:|---|---|']
    for m in checks['mutants']:
        x,y=m['repo'],m['known_answers'];lines.append(f"| {m['name']} | {len(x['failures'])} | {len(y['failures'])} | {len(x['errors'])} / {len(y['errors'])} | {x['exit_code']} / {y['exit_code']} |")
    lines += ['',f"assertion 全部揭露：{checks['all_discriminated']}；來源穩定：{checks['sources_stable']}；舊證據不變：{checks['old_units_unchanged']}。",
        'errors 與崩潰不算通過；完整計數與來源 hash 見 CHECKS.json。symlink guard 以 mock 測試，不額外要求 Windows 建立連結權限。','',
        '## 合成 trace','`code`：純量／程序退出碼；不是採集事件或匯出狀態。',trace.strip(),'',
        '## 檔案、因果與方法層','檔案：GUARDS 驗收新舊封存、原來源前後 hash、同一副本及工具來源；真實明細只存研究目錄。',
        '因果：本次成功進入主視窗與 Review；歷史啟動失敗未重現，沒有根因修復結論。正常 UI 關閉退出碼不是歷史啟動退出碼。',
        '官方匯出：實際格式清單與官方文件均限 DELSYS／SHPF；未驗證 legacy HPF 入口，五項比較全部 NOT_RUN。',
        '設定：CAP 引用原文與備份差異、writer／檔案時間及相關方法頁已保存；尚非同試次不可變設定或接線證據。','',
        '舊完整 native verifier 曾在外部簡報 hash assertion 失敗。真實報告保留舊／新 hash；核心重驗 view 明示排除補充文件 guard，不宣稱完整舊文件來源通過。',
        '新階段重新擷取的文件 bytes 前後核對另列；文件來源差異不以科學資料核對通過消除。','',
        '| 決策 | 替代方案 | 影響範圍 | 概念／status.judge | 判定 |','|---|---|---|---|---|',
        '| 啟動觀測與匯出分列 | 啟動／零退出當匯出成功 | 下方合成 IMPACT | exporter-version-provenance／未取得 | 僅狀態契約通過 |',
        '| 現存設定與錄製設定分列 | writer／mtime 當凍結證明 | 真實報告原文／備份差異；無科學計算改動 | trigger-electrical-provenance／未取得 | 暫定，待外部證據 |',
        '| 保留 zero／blank 因果未決 | 由儲存零推定硬體掉點 | 未改任何時間／訊號；真實 scalar 重讀 | native-zero-and-missing-time／未取得 | 暫定 |',
        '```json',(HERE/'IMPACT.json').read_text(encoding='utf-8').strip(),'```','',
        '## 學習與必要證據','上述三個概念於本機 KB 待建立；需求為同 HPF 官方匯出完整操作鏈、採集 log／counter、凍結設定與接線紀錄。',
        '真實結果：研究資料根目錄 `6.Reproducibility/official_reexport_20261201_01/REPORT.md`、ATTEMPT_RESULT、visual_review、acquisition_chain 及 FINAL_HASHES。',
        '保留 start-1、analog 相對 index/fs、t_EMG=t_C3D-T；不改正式窗／EMG 重取樣／目標頻率。',
        '未取得一手格式及已知答案前不解碼 event/index/ANB；沒有新增研究者方法核可。','',
        '## 研究者判定','| 項目 | 判定與依據 |','|---|---|','| 新方法 | 待研究者；本次未代填 |','']
    (HERE/'VERIFY.md').write_text('\n'.join(lines),encoding='utf-8')
    print('PASS measured verification rendered.')


if __name__=='__main__':main()
