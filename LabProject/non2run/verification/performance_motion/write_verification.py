"""Write new synthetic VERIFY records verbatim from executed outputs; never overwrite."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import sha


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence', default='evidence_02')
    parser.add_argument('--suffix', default='')
    args = parser.parse_args()
    evidence = json.loads((HERE/args.evidence/'CHECKS.json').read_text(encoding='utf-8'))
    assert evidence['passed']
    for module in ('heading_duration', 'performance_motion', 'performance_repeatability', 'angle_emg_score'):
        path = 'tools/'+module+'.py'
        assert sha(UNIT/path) == evidence['source_hashes'][path]
    m0 = evidence['cases'][0]
    for unit in ('heading_duration','performance_contrasts','performance_repeatability','performance_motion'):
        destination = UNIT/'verification'/unit
        output = next(r['output'] for r in m0['checks'] if r['unit'] == unit)
        rows = ['| 突變 | repo assertion | repo errors | checks FAIL | checks errors | assertion揭露 |',
                '|---|---:|---:|---:|---:|---|']
        for r in evidence['cases'][1:]:
            rows.append('| '+r['case']+' | '+str(r['new_repo_failures'])+' | '+str(r['new_repo_errors'])+' | '+
                str(r['independent_failures'])+' | '+str(r['independent_errors'])+' | '+str(r['killed_by_assertion'])+' |')
        trace = destination/'TRACE.md'
        trace_text = trace.read_text(encoding='utf-8') if trace.exists() else '見 [共用純合成追蹤](../performance_motion/TRACE.md)。'
        header = f'''# {unit} · 實作檢核

## 1. 結論

實作層：合成已知答案與獨立 oracle 通過；方法層：PROVISIONAL，沒有代研究者核可。
依據為 [M0／突變原始紀錄](../performance_motion/{args.evidence}/CHECKS.json)；失敗的第一輪驗收保留在 evidence_01，不改寫。
M0 repo={m0['repo']['tests']}項、assertion={m0['repo']['failures']}、errors={m0['repo']['errors']}；每種突變都由 repo assertion 及受控 checks FAIL 揭露。
omit_centering 另有舊／新測試的 errors，分欄記錄，不把例外當 kill；獨立 checks 先驗模型狀態，沒有以 crash 冒充成功。

## 2. 單元與規格

heading：四點原生座標→mm²；對比：每人條件平均→B−C原單位；一致性：逐試次成績→sample SD；模型：同一有效集合→FE／CR1。
定義、單位、界限、容差及方法項見本單元規格，總入口見 [ANALYSIS_SPEC](../performance_motion/ANALYSIS_SPEC.md)。
本輪 OLS 數值路徑及其獨立合成追蹤另見 [數值增量](../performance_motion/numerics_01/VERIFY.md)；原追蹤及舊 VERIFY 保留。

## 3. 執行追蹤

'''
        text = header+trace_text+'\n\n## 4. 已執行 checks\n\n```text\n'+output+'```\n\n'+'\n'.join(rows)+'''

## 5. 方法項與影響

| 決策 | 替代方案 | 合成影響實測 | 依賴概念 | status.judge | 判定 |
|---|---|---|---|---|---|
| 移除水平yaw | 全域XY | IMPACT.json heading_area / global_xy_area | 座標與估計對象 | 未建立 | 暫定 |
| 面積係數5.99 | 6 | IMPACT.json area_factor_5_99 / area_factor_6 | covariance橢圓 | 未建立 | 暫定 |
| 跨試次ddof=1 | ddof=0 | IMPACT.json score_repeat_sd_ddof1 / mistaken_ddof0 | 樣本SD | 未建立 | 暫定 |
| 受試者等權 | 按錄製加權 | IMPACT.json subject_equal_mean_difference / mistaken_recording_weighted_difference | 配對估計對象 | 未建立 | 暫定 |

影響數值只在 [IMPACT.json](../performance_motion/IMPACT.json)，由 impact.py 執行；為假設的合成軌跡，不是實測人體合理範圍。[執行驗證 checks.py]

## 6. 學習需求與研究者判定

yaw不代表完整3D姿態、時間SD與跨試次SD不同、群聚CR1的小樣本近似、不劣性margin須有獨立依據。只留本專案，不寫其他KB、不提升judge。

| 項目 | 研究者判定 |
|---|---|
| 方法適用性 | |
| 研究假設 | |
'''
        with (destination/('VERIFY'+args.suffix+'.md')).open('x',encoding='utf-8') as f:f.write(text)
        print('SYNTHETIC_VERIFY_WRITTEN',unit)
    meta = dict(real_inputs=False, traces={
        'performance_motion':sha(HERE/'trace_synthetic.json'),
        'heading_duration':sha(UNIT/'verification/heading_duration/trace_synthetic.json')},
        numeric_sources={name:sha(UNIT/'tools'/(name+'.py')) for name in
            ('heading_duration','performance_motion','performance_repeatability','angle_emg_score')})
    if not args.suffix:
        with (HERE/'TRACE_META.json').open('x',encoding='utf-8') as f:json.dump(meta,f,indent=2)


if __name__ == '__main__':main()
