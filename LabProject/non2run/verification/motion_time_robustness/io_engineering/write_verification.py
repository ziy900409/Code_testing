"""Generate engineering verification from executed pure-synthetic artifacts."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent


def main():
    m=json.loads((HERE/'evidence_01/mutations.json').read_text(encoding='utf-8'))
    units=json.loads((HERE/'unit_checks_01.json').read_text(encoding='utf-8'))
    assert m['passed']
    text='# 整合工程閘門 · 檢核\n\n'
    text+='工程已執行合成驗收；研究方法PROVISIONAL，無實驗真值，researcher_status_judge留白。正式整合PASS另由engineering run及外部smoke共同判定。\n\n'
    text+='## 執行追蹤\n\n'+(HERE/'TRACE.md').read_text(encoding='utf-8')+'\n'
    text+='## rootIO scratch M0與突變\n\n'
    text+='checks為4個已知答案，repository另含原test_io及同案例wrapper；非兩套獨立數值oracle。\n\n'
    text+='| 案例 | checks assertions | errors | exit | repository assertions | errors | exit | 判定 |\n|---|---:|---:|---:|---:|---:|---:|---|\n'
    for r in m['rows']:
        a,b=r['checks'],r['repository']
        text+=f'| {r["mutant"]} | {a["assertion_failures"]} | {a["errors"]} | {a["exit_code"]} | {b["assertion_failures"]} | {b["errors"]} | {b["exit_code"]} | {r["classification"]} |\n'
    text+='\n## 三單元目前版本\n\n| 單元 | fresh checks | fresh repository | errors | 重用舊突變 |\n|---|---:|---:|---:|---:|\n'
    for n,r in units.items():
        a,b=r['fresh']['checks'],r['fresh']['repository']
        assert a['exit_code']==b['exit_code']==a['errors']==b['errors']==0
        text+=f'| {n} | {a["tests"]} | {b["tests"]} | {a["errors"]+b["errors"]} | {r["reused_mutants"]} |\n'
    gate=json.loads((HERE/'gate_checks_01.json').read_text(encoding='utf-8'))['result']
    updated=json.loads((HERE/'post_root_update_checks_02.json').read_text(encoding='utf-8'))
    assert gate['errors']==gate['assertion_failures']==gate['exit_code']==0
    assert all(updated[k]['errors']==updated[k]['assertion_failures']==updated[k]['exit_code']==0 for k in ('checks','repository'))
    text+=f'\n聚合閘門fresh {gate["tests"]} tests、assertions/errors/exit均0；明列崩潰拒絕、sources及舊bytes guard、smoke真偽與完整性。\n'
    text+=f'整合入口更新後另fresh執行rootIO direct={updated["checks"]["tests"]}、repository={updated["repository"]["tests"]}，assertions/errors/exit均0，來源hash保存在post_root_update_checks_02.json。初輪mutations的repository仍為更新前6項，正式engineering需以目前來源重跑五類突變；不可把初輪數目改寫成8項。\n'
    text+='\n上述突變明確重用各單元evidence_02，production SHA逐一相符；本輪fresh重新執行direct/repository案例。分母、SD集合沿masks/summaries已執行的特定突變核對，不偽稱rootIO重注入。\n'
    text+='source閘門驗證seal且整合後sources逐SHA保存；BASELINE逐檔bytes guard屬工程保存，不證明研究量測有效。\n'
    text+='rootIO為既有實作的retro驗證；新增聚合器SPEC固定拒絕條件，沒有宣稱使用獨立實驗參考或完成研究者判定。\n'
    text+='\n## 方法層及限制\n\n| 決策 | 判定 |\n|---|---|\n| 移動／低速操作定義及六門檻 | PROVISIONAL；本單元不選門檻 |\n| 既有錄製研究適用性 | 獨立參考不足結論保留 |\n| Score | 本輪不估計 |\n\n研究者 status.judge：留白。\n'
    (HERE/'VERIFY.md').write_text(text,encoding='utf-8',newline='\n')


if __name__=='__main__':main()
