"""Generate every verification number from executed synthetic artifacts."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import load, sha


def main():
    ap = argparse.ArgumentParser();ap.add_argument('--evidence', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True);a = ap.parse_args()
    e = a.evidence.resolve();run = load(e/'run.json');reg = load(e/'regression.json')
    mutations = load(e/'mutations.json');oracle = load(e/'independent_checks.json')
    assert run['status'] == 'PASS_SYNTHETIC_ENGINEERING'
    for path,digest in run['sources'].items():assert sha(UNIT/path) == digest, path
    for name,digest in mutations['baseline_sources_sha256'].items():assert sha(UNIT/'tools'/name) == digest
    spec = load(HERE/'SPEC_REFERENCE.json');m0 = mutations['rows'][0]
    skipped = re.search(r'skipped=(\d+)', reg['log'])
    text = '# 動作時間結構獨立分段驗證 · 工程檢核\n\n'
    text += f'> 執行證據 {e.name}；數值由本產生器擷取；程式版本與SHA256見 {e.name}/run.json。\n\n'
    text += '## 1. 三層判定\n\n工程PASS；現有獨立參考不足；方法PROVISIONAL。status.judge不由本程式填寫，不建立新Score關聯。\n\n'
    text += f'合成checks={run["checks"]}；全庫tests={reg["tests"]}、assertion failures={reg["assertion_failures"]}、errors={reg["errors"]}、exit={reg["exit_code"]}、skip={skipped[1] if skipped else 0}。\n'
    text += f'合成錄製={run["recordings"]}、六T比較={run["comparisons"]}、獨立核對={len(oracle)}、PNG/SVG組={run["figures"]}。\n'
    text += f'M0 checks={m0["checks"]["tests"]}、repository={m0["repository"]["tests"]}；突變={run["mutants"]}。兩欄共享驗收案例，並非獨立兩套測試。\n\n'
    text += '## 2. 已知答案及獨立核對\n\n'
    text += '手算靜止／等速／短島／短隙／等號；獨立BA濾波；逐元素掃描；純量曝光、原始索引、片段分割及合併所有移動區間後的中位數。\n'
    text += f'BA速度最大差={max(x["ba_speed_max_difference"] for x in oracle):.16g} mm/s；BA與SOS分類差異共{sum(x["ba_mask_disagreement_intervals"] for x in oracle)}格；精確等門檻另保留浮點警示，不掩飾差異。\n'
    text += '不同fs、非零起點、20/150秒舊窗等價、任意參考窗、缺失內外、單位、共模／獨立雜訊、原始來源一次濾波、參考身分／精度／時鐘／分割均覆蓋。\n\n'
    text += '## 3. 執行追蹤\n\n'+(HERE/'TRACE.md').read_text(encoding='utf-8')+'\n'
    if (HERE/'TRACE_DIFF.md').exists():
        text += '\n新增200 Hz合成設定的追蹤差異（reference_quality不使用此fs清單）：\n\n'+(HERE/'TRACE_DIFF.md').read_text(encoding='utf-8')+'\n'
    text += '## 4. 事前鑑別及實作突變\n\n'
    text += f'事前暫存參考只驗彙整契約：M0 {spec["rows"][0]["tests"]} tests；{len(spec["rows"])-1}種突變；不聲稱整條管線的獨立參考實作。\n'
    text += '首輪evidence_01的minimum突變含TypeError，不算成功攔截；修正測試斷言後保留evidence_02，最終以本輪凍結來源前後hash一致及突變副本hash為準。\n\n'
    text += '| 突變 | checks assertions | checks errors | checks exit | repo assertions | repo errors | repo exit | 判定 |\n|---|---:|---:|---:|---:|---:|---:|---|\n'
    for r in mutations['rows']:
        c,p = r['checks'],r['repository']
        text += f'| {r["mutant"]} | {c["assertion_failures"]} | {c["errors"]} | {c["exit_code"]} | {p["assertion_failures"]} | {p["errors"]} | {p["exit_code"]} | {r["classification"]} |\n'
    text += '\n## 5. 方法項及學習需求\n\n'
    text += '| 決策 | 替代方案 | 影響實測 | 依賴概念 | status.judge | 判定 |\n|---|---|---|---|---|---|\n'
    text += '| 固定六T、去島／合併 | 外部精度支持的固定範圍 | impact.json、synthetic_results.json | speed-threshold-identifiability待建立 | 未取得 | 暫定 |\n'
    text += '| 一次濾波與邊界 | 各裁0.25秒 | boundary_trim_summary | residual-analysis-cutoff | null | 暫定 |\n'
    text += '| 前向速度／曝光分母 | 改微分須新規格 | checks.json、independent_checks.json | numerical-differentiation-noise | null | 暫定 |\n'
    text += '| 參考精度／同步／配置 | 獨立證書與分配置驗收 | 研究區reference_inventory、合成reference gate | independent-reference-metrology待建立、rigid-body-cluster-tracking | 未取得／null | 暫定 |\n'
    text += '\n學習需求留本單元：門檻物理意義、誤差預算、時間映射與共模盲點；閱讀入口見SPEC §5及既有METHOD_INVENTORY。不新增KB主張或提升學習狀態。\n'
    text += '\n## 6. 研究者判定\n\n| 方法項 | 判定 | 日期 |\n|---|---|---|\n| 全部暫定方法 | | |\n'
    with a.output.open('x', encoding='utf-8', newline='\n') as f:f.write(text)
    print('GENERATED_VERIFY_FROM_EXECUTED_ARTIFACTS')


if __name__ == '__main__':main()
