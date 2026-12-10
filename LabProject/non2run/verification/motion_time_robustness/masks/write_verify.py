"""Render masks verification numbers from executed artifacts, not hand transcription."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[2]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();d=json.loads((a.evidence/'MUTATIONS.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((UNIT/'tools/motion_time_robustness_masks.py').read_bytes()).hexdigest()==d['source_sha256']
    assert hashlib.sha256((HERE/'checks.py').read_bytes()).hexdigest()==d['checks_sha256']
    rows=d['rows'];m0=rows[0];assert m0['checks']['exit_code']==m0['repository']['exit_code']==0
    assert all(r['classification']=='assertion_killed' for r in rows[1:])
    impact=json.loads((HERE/'impact.json').read_text(encoding='utf-8'));ref=json.loads((HERE/'SPEC_REFERENCE.json').read_text(encoding='utf-8'))
    text='# 分段與規則診斷 · 工程檢核\n\n'
    text+=f'> 證據：{a.evidence.name}/MUTATIONS.json；source SHA256 `{d["source_sha256"]}`。全部資料純合成。\n\n'
    text+='## 1. 三層判定\n\n'
    text+=f'工程層PASS：checks {m0["checks"]["tests"]} tests、repo wrapper {m0["repository"]["tests"]} tests，兩者failures/errors/exit均0；{len(rows)-1}種突變全被assertion攔截且errors=0。\n'
    text+='wrapper引用同一checks，不是第二套獨立oracle。真實參考未在本單元評估，方法PROVISIONAL，status.judge留白。\n'
    text+=f'事前scratch參考只涵蓋stage／compare手算契約：M0 {ref["rows"][0]["tests"]} tests；{len(ref["rows"])-1}種突變被assertion攔截。\n\n'
    text+='## 2. 訊號與單位\n\n| 量 | 單位／範圍 |\n|---|---|\n| speed | mm/s，有限非負 |\n| fs／offset | 原生Hz／零起原始速度區間索引 |\n| exposure | len(speed)/fs秒 |\n| delta | 同錄製設定B−A，不是物理誤差 |\n'
    text+='\n## 3. 執行追蹤\n\n'+(HERE/'TRACE.md').read_text(encoding='utf-8')+'\n'
    text+='## 4. 突變與獨立核對\n\n'
    text+='oracle為Python逐元素兩步掃描、statistics中位數及朴素全區間配對圖；舊production僅作額外回歸。錯誤包含順序、等號、分母、offset、空集合、split及邊界delta。\n\n'
    text+='| 突變 | checks assertions | errors | exit | repo assertions | errors | exit | 判定 |\n|---|---:|---:|---:|---:|---:|---:|---|\n'
    for r in rows:
        c,p=r['checks'],r['repository'];text+=f'| {r["mutant"]} | {c["assertion_failures"]} | {c["errors"]} | {c["exit_code"]} | {p["assertion_failures"]} | {p["errors"]} | {p["exit_code"]} | {r["classification"]} |\n'
    text+='\n## 5. 方法項及影響（未核可）\n\n| 決策 | 替代方案 | 影響實測 | 概念／judge | 判定 |\n|---|---|---|---|---|\n'
    text+='| 固定六T／兩步規則 | 完整固定秒數網格 | impact.json | 操作門檻可識別性／未取得 | PROVISIONAL |\n'
    text+='| 正重疊圖保留split／merge | 強配唯一邊界 | graph checks／mutations | 內部一致性與外部有效性／待建立 | PROVISIONAL |\n'
    text+='| 空聯集null及censored | 填1／忽略窗截斷 | checks／mutations | 時間分母與邊界／null | PROVISIONAL |\n'
    text+='\n學習需求留本單元：操作定義、空狀態、窗截斷及設定差異的解讀；本證據不提供研究有效性容忍度，不讀Score或提升研究者學習狀態。\n'
    text+='\n## 6. 合成成本檢查\n\n'
    text+='下列是任意交替mask，僅檢查計算成本，不是研究門檻：\n\n| intervals | components | edges | elapsed_s |\n|---:|---:|---:|---:|\n'
    for r in impact['performance']:text+=f'| {r["intervals"]} | {r["components"]} | {r["edges"]} | {r["elapsed_s"]} |\n'
    text+='\n## 7. 研究者判定\n\n| 方法項 | 判定 | 日期 |\n|---|---|---|\n| 全部暫定方法 | | |\n'
    with a.output.open('x',encoding='utf-8',newline='\n') as f:f.write(text)
    print('MASK_VERIFY_GENERATED')


if __name__=='__main__':main()
