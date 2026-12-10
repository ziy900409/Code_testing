"""Generate numerical verification prose only from executed synthetic artifacts."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[2]


def load(name):return json.loads((HERE/name).read_text(encoding='utf-8'))


def main():
    result=load('evidence_02/mutations.json');prior=load('SPEC_REFERENCE.json')
    oracle=load('native_oracle_01.json');impact=load('impact_01.json')
    digest=hashlib.sha256((UNIT/'tools/motion_time_robustness_signals.py').read_bytes()).hexdigest()
    assert digest==result['source_sha256']==oracle['source_sha256']
    m0=result['rows'][0]
    assert m0['checks']['exit_code']==m0['repository']['exit_code']==0
    count=len(result['rows'])-1
    assert all(r['classification']=='assertion_killed' and r['checks']['errors']==r['repository']['errors']==0 for r in result['rows'][1:])
    text='# 標記與濾波診斷 · 工程檢核\n\n'
    text+=f'> production SHA256 `{digest}`；函式subset_speed／filter_branches；依賴概念judge均null。\n\n'
    text+='## 1. 三層判定\n\n工程PASS；本單元沒有實驗參考資料；方法PROVISIONAL。status.judge不由代理填寫。\n'
    text+=f'當前M0：checks={m0["checks"]["tests"]}、repository={m0["repository"]["tests"]}、failures=0、errors=0、exit=0。突變{count}種皆有兩欄assertion攔截、errors=0。\n'
    text+=f'事前鑑別僅SpecAnswers：{len(prior["rows"])-1}種scratch突變，原參考實作未保存；不聲稱整條管線的獨立參考。\n'
    text+='repository包裝引用同一驗收案例；數值獨立性來自BA濾波、解析平移／旋轉及純量索引／曝光。\n\n'
    text+='## 2. 符號\n\n| 符號 | 變數 | shape | 單位 | 意義 |\n|---|---|---|---|---|\n'
    text+='| P | points | N×3×3 | 來源長度 | 三主標記XYZ |\n| C | centroid_xy_mm | W×2 | mm | 指定subset的等權XY質心 |\n| v | speed | W−1 | mm/s | 原生前向速度區間 |\n| D | exposure_s | scalar | s | (W−1)/fs |\n'
    text+='\n## 3. 執行追蹤\n\n'+(HERE/'TRACE.md').read_text(encoding='utf-8')+'\n'
    text+='## 4. 獨立核對與突變\n\n'
    text+=f'五個合成原生fs、六branch的BA oracle共{len(oracle["rows"])}列，最大速度差={max(r["speed_max_abs_difference_mm_s"] for r in oracle["rows"]):.16g} mm/s。\n'
    text+='三點原20／150秒窗與既有marker_speed的speed、centroid、filtered及SOS逐值相同；兩點分支仍要求三主標記整窗有效。\n'
    text+='首輪branch_identity突變的另一測試發生KeyError，保留evidence_01且不算kill；新測試先assert id集合再取值，重新執行M0及該突變。其餘結果在相同production bytes、未刪除原斷言的條件下明示重用，詳evidence_02。\n\n'
    text+='| 突變 | checks assertions | checks errors | checks exit | repo assertions | repo errors | repo exit | 來源 |\n|---|---:|---:|---:|---:|---:|---:|---|\n'
    for r in result['rows']:
        c,p=r['checks'],r['repository']
        text+=f'| {r["mutant"]} | {c["assertion_failures"]} | {c["errors"]} | {c["exit_code"]} | {p["assertion_failures"]} | {p["errors"]} | {p["exit_code"]} | {r["execution_context"]} |\n'
    text+='\n## 5. 方法項及影響\n\n'
    text+='| 決策 | 替代方案 | 影響實測 | 依賴概念 | status.judge | 判定 |\n|---|---|---|---|---|---|\n'
    text+='| 三點等權XY質心 | 固定三個兩點對照 | impact_01.json | rigid-body-cluster-tracking | null | 暫定 |\n'
    text+='| 二階原濾波 | 六個固定壓力分支 | impact_01.json／native_oracle_01.json | residual-analysis-cutoff | null | 暫定 |\n'
    text+='| 前向速度與D | 其他微分／分母須新規格 | checks.py／trace | numerical-differentiation-noise | null | 暫定 |\n'
    geom=[r for r in impact if r['case']=='center_rotation']
    full=[r['speed_maximum_mm_s'] for r in geom if r['subset']==[0,1,2]]
    pair=[r['speed_median_mm_s'] for r in geom if r['subset']==[0,1]]
    text+=f'\n純合成impact共{len(impact)}列。中心旋轉的三點質心最大速度上界={max(full):.16g} mm/s；M1/M2兩點中位速度範圍=[{min(pair):.16g},{max(pair):.16g}] mm/s。此差異是已知幾何構造，不能全當追蹤噪聲。\n'
    text+='雜訊σ與正弦振幅／頻率均為假設，不是實測誤差界；不依impact選最穩定標記或濾波分支。\n'
    text+='\n## 6. 學習需求與研究者判定\n\n標記幾何／旋轉、濾波端點與速度曝光單位之需求留本單元，閱讀入口見SPEC；不更新KB，不替使用者撰寫理解。\n\n| 方法項 | 研究者判定 | 日期 |\n|---|---|---|\n| 全部暫定方法 | | |\n'
    with (HERE/'VERIFY.md').open('x',encoding='utf-8',newline='\n') as f:f.write(text)
    print('GENERATED_SIGNALS_VERIFY')


if __name__=='__main__':main()
