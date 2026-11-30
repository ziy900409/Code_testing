"""Render UTF-8 software evidence; no study inputs, paths, or values."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-tool', required=True, type=Path)
    args = parser.parse_args()
    checks = json.loads((HERE/'CHECKS.json').read_text(encoding='utf-8'))
    assert checks['all_discriminated']
    b = checks['baseline']
    trace = subprocess.run([sys.executable, '-B', str(args.trace_tool), 'render', str(HERE/'trace_synthetic.json'),
        '--vars', 'n,nominal,compatible,signal_match', '--predict', 'nominal,compatible', '--lines', '136-162',
        '--doc-dir', str(HERE)], capture_output=True, text=True, encoding='utf-8', check=True).stdout
    lines = ['# HPF／CSV 匯出診斷 · 實作與方法分層驗證', '',
        '基線 dbb7ba8；規格先於本次實作：[SPEC.md](SPEC.md)。公開格式依據與限制：[SOURCES.md](SOURCES.md)。',
        '研究者不確定匯出版本及 trigger 設定；既有時間／同步定義保持確認，沒有新增方法簽核或外部 KB 寫入。', '',
        '## 執行檢核', '',
        f"M0：執行 {b['run']} 項；通過 {b['run']-b['skipped']-len(b['failures'])-len(b['errors'])}；跳過 {b['skipped']}；assertion 失敗 {len(b['failures'])}；errors {len(b['errors'])}。", '',
        '| 錯誤注入 | assertion 失敗 | errors | 結果 |', '|---|---:|---:|---|']
    for r in checks['mutants']:
        lines.append(f"| {r['name']} | {len(r['failures'])} | {len(r['errors'])} | {r['status']} |")
    lines += ['', f"全部 {len(checks['mutants'])} 類被 assertion 揭露：{checks['all_discriminated']}；errors 另列，非純崩潰驗收。",
        f"驗證期間 source 穩定：{checks['sources_stable_during_checks']}；原 timing 實作未改：{checks['timing_implementations_unchanged_from_dbb7ba8']}。",
        '獨立判準：struct 合成 HPF、明列原始列的布林 oracle、已知 float32 計算來源、原始字串與半末位捨入界。',
        '原 timing、timing_cortex 的 CHECKS 與 trace 保留；本次不重跑／改寫未修改單元的舊 mutation 證據。', '',
        '## 方法層', '',
        '| 項目 | 決策／替代 | 影響證據 | judge／狀態 |', '|---|---|---|---|',
        '| native fs | 讀 HPF 字段，不以 CSV 擬合或手冊近似替代 | 不同 fs 合成與真實字段對照 | 檔案事實；不證明實際硬體 clock |',
        '| nominal time | 比較原始 row/fs，不重建時間 | IMPACT.json；非零首時間 check | 未取得 judge；只為假設對照 |',
        '| 浮點順序 | float64、末端 cast、float32 乘法與除法全部保留 | IMPACT.json／已知 float32 source check | 同批資料探索後假設；非獨立方法驗證 |',
        '| 捨入界限 | 原 token quantum/2 加機器 roundoff；不擴大至通過 | 合成 signal mismatch／邊界 check | 與末位捨入相容，不證明實際 exporter |',
        '| 時間空白與零值 | 保存 native 與 CSV 原值，不填、不刪、不判斷為結束 | 原始列區塊與 native 對照 | 成因與處理策略未決 |',
        '| trigger | 保留 HPF 名稱、C3D 單位與 CAP 來源，不改偵測參數 | 新真實報告 trigger_evidence.json | 接線、極性、門檻、持續／多事件規則仍未決 |',
        '| HPF scope | 單 group、RandomDataChannel Float，其他拒絕 | 格式錯誤合成 checks | limited reader；event/index payload 語意未驗證 |', '',
        '## 真實證據位置與界線', '',
        '同一 selection 的新報告：研究資料根目錄 `6.Reproducibility/export_clock_20261130_01/REPORT.md`。',
        '原始 HPF／CSV 訊號逐列相容；有效時間字串與 float32 除法假設相容。具名通道、範圍、數值僅在研究資料根目錄。',
        '空白時間欄與其 native 原值另存；沒有產生修復時間欄，也沒有宣告硬體等間隔、完整同步或科學分析已通過。',
        '獨立 scalar 重讀入口為 verify_report.py：直接拆原始 payload、以 struct 的 binary32 與 Decimal 原 token 比對，並重新核對來源、XML 與輸出 hash。',
        'ANB payload 沒有解碼；設定搜尋只涵蓋報告所列的試次資料夾與 patterns。找不到設定紀錄不代表紀錄不存在。',
        '正式窗、缺失處理、延遲／漂移、MVC、校正、濾波、角微分、峰值與統計的待驗證狀態不變。', '',
        '## 學習／證據需求', '',
        '| 概念／項目 | 卡住的問題 | 下一份必要證據 |', '|---|---|---|',
        '| emg-export-representation | 運算重現不等於當年軟體實作已知 | 當年 exporter 版本／選項或官方精度說明 |',
        '| native-zero-and-missing-time | 儲存零值與空白時間是何時產生 | 原採集軟體紀錄／可信重新匯出；不可只用訊號零值推定 |',
        '| trigger-electrical-provenance | 名稱不確定接線、極性或延遲 | 接線圖、型號與設定；廠商手冊不能替代試次紀錄 |', '',
        '## 執行追蹤（合成工具原文）', '', trace.strip()]
    (HERE/'VERIFY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    evidence = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.iterdir()
                if p.is_file() and p.name not in ['EVIDENCE_HASHES.json','VERIFY.md']}
    (HERE/'EVIDENCE_HASHES.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8')
    print('PASS UTF-8 verification rendered from synthetic checks/trace; evidence hashes saved.')


if __name__ == '__main__':
    main()
