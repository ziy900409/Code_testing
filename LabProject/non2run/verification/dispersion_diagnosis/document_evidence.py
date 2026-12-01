"""Render executed synthetic evidence verbatim. Existing artifacts are never replaced."""
import json,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,sha


def main():
    trace=Path.home()/'.codex/skills/sci-code-verify/scripts/trace.py'
    base=[sys.executable,'-B',str(trace),'render',str(HERE/'trace_synthetic.json'),'--doc-dir',str(HERE)]
    rendered=subprocess.check_output(base+['--case','invented_two_groups','--vars','total,within,between,delta','--predict','between'],encoding='utf-8')
    # Exclude uninitialised np.empty storage and partially assigned output from the teaching table.
    rendered+='\n'+subprocess.check_output(base+['--case','invented_rotation','--vars','output','--lines','58-58','--predict','output'],encoding='utf-8')
    checks=load(HERE/'CHECKS.json');reg=load(HERE/'REGRESSION.json')
    summary=['| 欄 | run | assertions | errors | exit |','|---|---:|---:|---:|---:|']
    for column,r in checks['baseline'].items():summary.append(f"| M0 {column} | {r['run']} | {len(r['assertions'])} | {len(r['errors'])} | {r['exit_code']} |")
    summary.append(f"| 全回歸（skip={reg['skipped']}） | {reg['run']} | {len(reg['assertions'])} | {len(reg['errors'])} | {reg['exit_code']} |")
    summary+=['','| mutant | repo assertions（扣M0） | repo errors | exit | checks assertions（扣M0） | checks errors | exit |','|---|---:|---:|---:|---:|---:|---:|']
    for m in checks['mutants']:
        a,b=m['repo'],m['checks']
        summary.append(f"| {m['name']} | {len(a['new_assertions'])} | {len(a['new_errors'])} | {a['exit_code']} | {len(b['new_assertions'])} | {len(b['new_errors'])} | {b['exit_code']} |")
    prose='''# 高面積來源診斷 · VERIFY

基線 b2baac34446cdd4b203c9a5019a52ae12d8288cf；函式 tools/dispersion_diagnostics.py；未修改任何原科學單元。

## 1. 結論

實作層：新known-answer／invariance、M0、mutation及全回歸通過，原始數字見下列執行輸出。
方法層：PROVISIONAL_DIAGNOSTIC_ONLY；研究者授權診斷不等於接受替代座標／指標或填寫KB judge。
PRECHECK保留初次SciPy Euler測試輸入shape錯誤，修正測試oracle介面後的M0與mutation另存，errors不算揭露成功。

## 2. 符號

| 符號 | 變數 | shape | 單位／意義 |
|---|---|---|---|
| C | total | D×D | 輸入單位平方；sample covariance |
| W／B | within／between | D×D | 段內／加權段中心scatter，皆除N−1 |
| d | step_lengths／pair_distances | N−1／N×P | 輸入長度單位，非速度 |
| r_body | output | N×3 | 三點frame下的同一mouse2−finger向量 |

## 3. 合成line trace（原樣render）

只有虛構幾何。原trace保留；表排除np.empty尚未賦值的儲存內容，不把其隨機內容作已知答案。
'''
    end='''
## 5. 方法項

| # | 決策 | 替代 | impact | 概念 | status.judge | 判定 |
|---|---|---|---|---|---|---|
| D1 | sample covariance以同一N−1作within+between分解 | population分母／未加權中心 | CHECKS已知答案與IMPACT下表 | ellipse-covariance-definition | 未建立 | 暫定診斷，不替代正式面積 |
| D2 | 固定1／2／5秒block | 單一整段group | IMPACT下表 | ellipse-covariance-definition | 未建立 | 只量測分段敏感度，trace share不是area share |
| D3 | Euclidean逐幀位移／點間距離 | L1／距離平方 | CHECKS手算及mutation | rigid-body-cluster-tracking | null | 不設自動排除或故障門檻 |
| D4 | 固定M1／M2／M3、同一向量轉入三點frame | 原global frame | CHECKS旋轉已知向量及IMPACT | rigid-body-cluster-tracking | null | 只作探針；不可直接核可生物力學解釋 |

以上代數關係來自執行驗證checks.py:14–33，不為研究者代寫概念理解。

## 6. 學習需求

ellipse-covariance-definition：全域向量分散與橢圓摘要代表的研究量，阻擋D1／D2正式方法升格；待建立，見KB-WRITES。
rigid-body-cluster-tracking：共同旋轉、三點幾何及追蹤誤差對探針的影響，阻擋D3／D4故障／動作因果判定；現有KB judge=null。

## 7. 真實獨立核對

研究區兩個新階段各自封存，第二階段獨立scalar area／block trace及向量化basis核對；無實際數字／身分進repo。
指定組均非單次試次拉高，座標表達是重要量測貢獻；不證明具體動作／握持／錯標／硬體成因。未改正式窗、納入與統計。
原始sources、每步訊號、圖與結果只存研究區。參見PROGRESS及guards；未重跑舊證據產生器。

## 8. 研究者判定

| 項目 | 研究者判定 |
|---|---|
| 診斷的生物力學意義與後續正式指標 | |
'''
    content=prose+rendered+'\n## 4. 執行檢查及mutation（自動生成）\n\n'+'\n'.join(summary)+'\n\n### 已知答案實測\n\n```json\n'+json.dumps(checks['baseline']['checks']['measurements'],ensure_ascii=False,indent=2)+'\n```\n'+end+'\n### 合成impact原樣輸出\n\n```json\n'+(HERE/'IMPACT.json').read_text(encoding='utf-8')+'```\n'
    with (HERE/'VERIFY.md').open('x',encoding='utf-8',newline='\n') as f:f.write(content)
    dump(HERE/'TRACE_META.json',dict(real_inputs=False,source_sha256=sha(UNIT/'tools/dispersion_diagnostics.py'),
        tracer_sha256=sha(trace),raw_trace_sha256=sha(HERE/'trace_synthetic.json'),
        omitted_from_render='Uninitialised/partial np.empty output; raw trace retained.'))
    print('SYNTHETIC_VERIFY_DOCUMENT_CREATED')


if __name__=='__main__':main()
