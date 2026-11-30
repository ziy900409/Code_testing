"""Render measured synthetic results verbatim into the new verification unit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--trace-tool',type=Path,required=True); a = p.parse_args()
    c = json.loads((HERE/'CHECKS.json').read_text(encoding='utf-8'))
    b = c['baseline']; repo,known = b['repo'],b['known_answers']
    rendered = subprocess.run([sys.executable,'-B',str(a.trace_tool),'render',str(HERE/'trace_synthetic.json'),
        '--vars','local,offset','--predict','local,offset','--doc-dir',str(HERE)],capture_output=True,text=True,encoding='utf-8',check=True).stdout
    lines = ['# Native 儲存來源 · 實作與方法分層驗證', '',
        '基線 `766e22c`；事前規格：[SPEC.md](SPEC.md)；格式與 KB 限制：[SOURCES.md](SOURCES.md)。',
        '實作層僅驗證 bytes/address/index 與報告可重讀；方法層沒有新增研究者簽核。', '',
        '## 實作驗證（腳本產生）',
        f"M0 repo：{repo['run']} 項；通過 {repo['run']-repo['skipped']-len(repo['failures'])-len(repo['errors'])}；跳過 {repo['skipped']}；assertion {len(repo['failures'])}；errors {len(repo['errors'])}。",
        f"獨立已知答案：{known['run']} 項；assertion {len(known['failures'])}；errors {len(known['errors'])}；退出碼 {known['exit_code']}。", '',
        '| 注入 | repo assertion | checks 已知答案 assertion | errors（repo／checks） | 退出碼（repo／checks） |',
        '|---|---:|---:|---|---|']
    for r in c['mutants']:
        x,y = r['repo'],r['known_answers']
        lines.append(f"| {r['name']} | {len(x['failures'])} | {len(y['failures'])} | {len(x['errors'])} / {len(y['errors'])} | {x['exit_code']} / {y['exit_code']} |")
    lines += ['',f"全部由 assertion 揭露：{c['all_discriminated']}；來源穩定：{c['sources_stable']}；舊單元／舊 CHECKS／trace 未改：{c['old_units_unchanged']}。",
        'errors 不作通過依據；先修正了壓縮缺失列只造成 IndexError 的驗收缺口，最終每類均有 assertion。',
        '原有錯誤注入證據保留；本表只代表本次新單元，未改寫先前方法的驗證範圍。', '',
        '## 符號與 trace',
        '| 符號 | 變數 | shape／單位 | 意義 |', '|---|---|---|---|',
        '| r | row | scalar／sample | 原始 sample index |',
        '| i | local | scalar／sample | r 減明列 block start |',
        '| o | offset | scalar／byte | payload byte offset + 4i |',
        rendered.strip(), '', '## 方法層與影響',
        '| 決策 | 替代方案 | 實測影響 | 概念 | status.judge | 判定 |',
        '|---|---|---|---|---|---|',
        '| 保留 zero 與 blank 分層 | 用 zero 直接分類 missing | 下方合成 IMPACT | native-zero-and-missing-time | 未取得 | 成因／處理方法未決 |',
        '| 保留原 index | dropna 後壓縮索引 | 下方 IMPACT；已知 byte address | sample-identity | 未取得 | 僅儲存座標契約通過 |',
        '| opaque payload | 猜 index/event 語意 | 原 bytes/hash 保存；不產生事件 | binary-format-provenance | 未取得 | 取得一手格式及合成驗收前不解碼 |',
        '| 目前官方工具證據 | 將安裝版當歷史版 | 真實補充報告分列版本及嘗試 | exporter-version-provenance | 未取得 | 歷史版本仍未決 |',
        '| 原同步定義 | 改窗／改 fs／重建時間 | 未改同步計算或正式流程 | 既有研究者定義 | 本次不重判 | 保留先前適用範圍 |',
        '```json',(HERE/'IMPACT.json').read_text(encoding='utf-8').strip(),'```', '',
        '## 真實核對與限制',
        '現行研究資料報告：`6.Reproducibility/native_origin_20261130_02/REPORT.md`、`SUPPLEMENT.md`、`FINAL_HASHES.json`。',
        '`_01` 保留為重複時間欄名檢查的 INCOMPLETE；修正為依唯一訊號欄位置配對，不依訊號品質換試次。',
        '新入口沿用同一 selection。真實 bytes／原 token／設定及所有數值僅在資料根目錄，不在此列出。',
        '獨立重讀核對原 byte offsets、bits、raw lines、全部分類／missing runs、前後 hash 與支撐列；另重跑舊完整 scalar 核對。',
        'CAP 引用的校正設定原文已保存；是檔案來源鏈，尚非當年實際採集設定或接線的確認。',
        '官方工具僅顯示啟動畫面，後續程序已不存在，原因未知；未取得官方重新匯出，所有新舊匯出比較 NOT_RUN。',
        '沒有將工作副本、reader 產生值或自製 CSV 稱為官方重新匯出。', '',
        '## 學習／外部證據需求',
        '| 概念 | 卡住項目 | 必要來源 |', '|---|---|---|',
        '| native-zero-and-missing-time | 採集佔位／真實零／硬體問題的區分 | 封包／裝置計數器／採集狀態 log 或受控對照 |',
        '| exporter-version-provenance | 新舊匯出判讀 | 可操作官方 HPF 匯出入口或既有重新匯出，附全選項與來源 hash |',
        '| binary-format-provenance | index/event 語意 | 一手格式、對應版本、合成已知答案 |',
        '| trigger-electrical-provenance | 接線／極性／延遲 | 當年凍結設定、接線圖或同步量測紀錄 |', '',
        '## 研究者判定', '| 項目 | 判定與依據 |', '|---|---|', '| 新方法核可 | 待研究者；本次未代填 |']
    (HERE/'VERIFY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    paths = [p for p in HERE.iterdir() if p.is_file() and p.name != 'EVIDENCE_HASHES.json']
    (HERE/'EVIDENCE_HASHES.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2)+'\n',encoding='utf-8')
    print('PASS synthetic verification rendered with source hashes.')


if __name__ == '__main__': main()
