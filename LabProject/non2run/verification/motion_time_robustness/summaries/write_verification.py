"""Generate synthetic verification evidence without retyping measured numbers."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[2]


def main():
    load=lambda p:json.loads(p.read_text(encoding='utf-8'))
    evidence=HERE/'evidence_02';run=load(evidence/'run.json');mutations=load(evidence/'MUTATIONS.json')
    current=hashlib.sha256((UNIT/'tools/motion_time_robustness_summaries.py').read_bytes()).hexdigest()
    assert current==run['source_sha256']==mutations['source_sha256']
    reference=load(HERE/'SPEC_REFERENCE_02.json');impact=load(HERE/'IMPACT.json')
    assert reference['checks_sha256']==hashlib.sha256((HERE/'checks.py').read_bytes()).hexdigest()
    m0=mutations['rows'][0]
    text='# 錄製層級穩健性彙整 · 工程檢核\n\n'
    text+=f'> evidence_02；source SHA256 `{current}`。原證據保留；最新trace為TRACE_02.md，valid-input trace差異見TRACE_DIFF.md。\n\n'
    text+='## 1. 判定\n\n'
    text+=f'工程PASS：checks={run["checks"]}、相關repo測試={m0["repository"]["tests"]}；兩欄共享驗收案例，不是兩套獨立測試。\n'
    text+=f'突變{run["mutants"]}項全部由assertion攔截；errors分列於下表。方法PROVISIONAL，status.judge留白，不讀Score或計p／ICC。\n'
    text+=f'事前參考僅驗近門檻、原生時間／offset及簡單SD等{len(reference["rows"])-1}種錯誤，M0為3個契約tests；不宣稱整條管線的獨立參考實作。\n\n'
    text+='## 2. 實作層\n\n'
    text+='比例／時間、分組／集合、單次／無值、排序翻轉／ties／None、global mask切片、空bin、原生fs及非零offset均由checks.py執行。statistics SD／mean及手列集合為獨立判準。\n'
    text+='source field採allowlist，不迭代Score；case有Score存取陷阱。Complex／bool速度及不合法fs拒絕，避免靜默投影為實數。\n\n'
    text+='| 突變 | checks assertions | checks errors | checks exit | repo assertions | repo errors | repo exit | 判定 |\n|---|---:|---:|---:|---:|---:|---:|---|\n'
    for row in mutations['rows']:
        c,r=row['checks'],row['repository']
        text+=f'| {row["mutant"]} | {c["assertion_failures"]} | {c["errors"]} | {c["exit_code"]} | {r["assertion_failures"]} | {r["errors"]} | {r["exit_code"]} | {row["classification"]} |\n'
    text+='\n## 3. 執行追蹤（render原文）\n\n'+(HERE/'TRACE_02.md').read_text(encoding='utf-8')+'\n'
    text+='## 4. 方法項及影響（純合成）\n\n'
    text+='| 決策 | 替代方案 | 影響實測 | 依賴概念 | judge | 判定 |\n|---|---|---|---|---|---|\n'
    text+='| 固定閉帶 | 其他固定帶寬 | IMPACT.json的near_band_sweep | 內部穩健性與有效性 | 未取得 | 暫定 |\n'
    text+='| all-T common集合 | 當T available | IMPACT.json的available_vs_common | 可估集合與選擇 | 未取得 | 暫定 |\n'
    text+='| 等權sample SD | 以配對當n或ddof0 | MUTATIONS及statistics oracle | 重複性與變異 | 未取得 | 暫定 |\n'
    text+='| global mask切窗 | 小窗重新分類 | IMPACT.json兩組bin | 時間分母與片段規則 | 未取得 | 暫定 |\n'
    text+='\n上述影響是人工速度／缺值控制，不是真實追蹤誤差或缺失率。研究誤差容忍度未定，不能由工程PASS提升方法。\n'
    text+='\n## 5. 學習需求與研究者判定\n\n'
    text+='可估集合、重複錄製變異與外部有效性、固定global mask切窗的用途需要研究者判斷；需求留本單元，KB閱讀狀態不更新。\n\n'
    text+='| 方法項 | 研究者判定 | 日期 |\n|---|---|---|\n| 全部暫定方法 | | |\n'
    with (HERE/'VERIFY.md').open('x',encoding='utf-8',newline='\n') as f:f.write(text)
    print('GENERATED_SUMMARIES_VERIFY_FROM_ARTIFACTS')


if __name__=='__main__':main()
