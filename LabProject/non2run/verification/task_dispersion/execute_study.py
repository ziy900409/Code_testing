"""Authorized stages: source-based singles, independent acceptance, batch, report."""
import argparse
from collections import Counter
import html
from pathlib import Path
import sys
import traceback

import pandas as pd

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,new_archive,provenance,seal,sha,verify_archive
from task_dispersion_run import main as run_stage,TASKS
from independent_real import verify_trials,verify_statistics,replay_equal


def report_html(batch,out,manifest):
    outcomes=load(batch/'jobs.json');results=load(batch/'statistics.json')
    sections=['<h1>LargeFlick／SmallFlick：20秒相對位置分散</h1>',
      '<p>歷史定義重現：M2−中指標記，原始XY，二階低通10/.802 Hz，報告面積係數5.99，畫圖半徑係數2.45；不稱平均位置95%信賴域。Vicon從data首樣本，Cortex由分期start−1。十二來源資料夾為研究者確認的十二位不同受試者。</p>',
      '<p>每試次計算後，每人每條件試次等權平均；兩任務分開。各任務六個兩兩比較各自Bonferroni校正；兩個omnibus檢定未宣稱跨任務校正。重建環境的結果不證明當年軟體版本或全部方法judge已通過。</p>',
      '<p>資料未補零、刪缺值、插值或自動剔除受試者。未被歷史分期表引用的Cortex錄製仍列候選清單，未當成新試次。來源／方法／索引與hash見manifest、run及各trial metric。</p>',
      '<h2>工作狀態</h2>',pd.DataFrame([dict(status=k,count=v) for k,v in Counter(j['status'] for j in outcomes).items()]).to_html(index=False),
      '<p>完整科學驗收與統計能否成立，以每任務下方實際納入集合及獨立核對為準。</p>']
    for r in results:
        sections+=['<h2>'+html.escape(r['task'])+'</h2>','<p>狀態：'+html.escape(r['status'])+'</p>']
        if r['status']!='SUCCESS_HISTORICAL_DEFINITION':
            sections+=['<p>未產生完整十二人正式統計：'+html.escape(r.get('reason',''))+'</p>'];continue
        folder=batch/r['task'];table=load(folder/'subject_condition.json')
        units={m['unit'] for m in load(batch/'trial_metrics.json') if m['task']==r['task']}
        unit=next(iter(units))
        sections+=['<p>實際納入受試者：'+str(len(r['included_subjects']))+'；試次：'+str(len(r['included_trials']))+'；面積單位：'+html.escape(unit)+'</p>']
        frame=pd.DataFrame(table['matrix'],columns=table['conditions'],index=table['subjects'])
        frame.index.name='source_subject'
        sections+=['<h3>每人每條件：試次等權平均面積</h3>',frame.to_html(float_format=lambda x:format(x,'.8g')),
                   '<h3>個體代表值的描述統計</h3>',frame.agg(['mean','std','median','min','max']).to_html(float_format=lambda x:format(x,'.8g')),
                   '<h3>重複量數ANOVA</h3>',pd.DataFrame(r['anova']['table']).to_html(index=False,float_format=lambda x:format(x,'.8g')),
                   '<p>主要報告p欄位：'+html.escape(r['anova']['selected_p'])+'；correction=auto是鎖定Pingouin歷史呼叫預設。ng2為廣義eta平方，未自行改成partial eta平方。</p>',
                   '<h3>配對差與Bonferroni比較</h3>',pd.DataFrame(r['contrasts']).to_html(index=False,float_format=lambda x:format(x,'.8g')),
                   '<p>差值方向為A−B；marginal_ci為各比較95%CI，simultaneous_ci為該任務六對比家族的Bonferroni同時CI。paired_dz為診斷值、未提供其CI；歷史預設Hedges效果量另存 historical_pairwise.csv。</p>',
                   '<h3>歷史pairwise呼叫結果</h3>',pd.read_csv(folder/'historical_pairwise.csv').to_html(index=False,float_format=lambda x:format(x,'.8g')),
                   '<h3>假設診斷</h3>',pd.DataFrame(load(folder/'assumption_checks.json')['paired_difference_shapiro']).to_html(index=False,float_format=lambda x:format(x,'.8g')),
                   '<p>Shapiro僅診斷各配對差值分布；小樣本不拒絕不證明常態。球形性、epsilon與必要GG校正保留於ANOVA表；未看結果後換模型。原生XY投影的物理可比性及歷史方法限制需連同結果解讀。</p>',
                   '<img style="max-width:760px" src="batch/'+r['task']+'/paired_conditions.png" alt="paired condition means">']
    body='<!doctype html><meta charset="utf-8"><title>Asymmetry dispersion results</title><style>body{font-family:Arial,sans-serif;max-width:1400px;margin:32px auto;line-height:1.55}table{border-collapse:collapse;font-size:13px;margin:16px 0}td,th{border:1px solid #ccc;padding:5px}h2{margin-top:42px}</style>'+''.join(sections)
    (out/'RESULTS.html').write_text(body,encoding='utf-8',newline='\n')


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True,type=Path);p.add_argument('--preflight',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        # New evidence gates only; no old generators or hardcoded historical pause scope.
        original=load(HERE/'CHECKS.json');increment=load(HERE/'label_mapping_01/CHECKS.json')
        assert original['all_discriminated'] and increment['all_discriminated']
        assert all(sha(UNIT/p)==h for p,h in increment['sources'].items())
        verify_archive(a.preflight)
        manifest=load(a.preflight/'manifest.json')
        selection=[]
        prior=load(root/'6.Reproducibility/timing_20261130_02/selection.json')
        for system in ('Vicon','Cortex'):
            for task in TASKS:
                candidates=sorted([c for c in manifest['cases'] if c['system']==system and c['task']==task and c['status']=='READY'],key=lambda c:c['path'])
                if not candidates:raise ValueError('No provenance-complete representative for a system/task.')
                preserved=[c for c in candidates if any(s['sources']['motion']==c['path'] for s in prior)]
                selection.append(preserved[0] if preserved else candidates[0])
        chosen=new_archive(root,out/'selection')
        subset=dict(manifest,cases=selection,scope='Four provenance-selected trial acceptance only; cohort statistics not requested here.')
        dump(chosen/'manifest.json',subset)
        dump(chosen/'selection.json',dict(rule='Preserve prior same-task timing selection, otherwise first provenance-complete motion path. No signal-quality selection.',
            jobs=[c['job_id'] for c in selection],prior_preflight=dict(path=a.preflight.relative_to(root).as_posix(),seal_sha256=sha(a.preflight/'FINAL_HASHES.json'))))
        seal(chosen)
        code=run_stage(['run','--data-root',str(root),'--manifest',str(chosen/'manifest.json'),'--output',str(out/'single')])
        assert code==0
        check=new_archive(root,out/'single_independent')
        checked=verify_trials(root,out/'single',selection)
        assert len(checked)==4
        dump(check/'checks.json',checked);seal(check)
        print('FOUR_SINGLE_TRIALS_INDEPENDENTLY_ACCEPTED',flush=True)
        code=run_stage(['run','--data-root',str(root),'--manifest',str(a.preflight/'manifest.json'),'--output',str(out/'batch')])
        assert code==0
        verification=new_archive(root,out/'batch_independent')
        checked=verify_trials(root,out/'batch',manifest['cases'])
        statistics=verify_statistics(out/'batch',manifest['subjects'])
        replay=replay_equal(out/'single',out/'batch',selection)
        dump(verification/'trial_checks.json',checked)
        dump(verification/'statistics_checks.json',statistics)
        dump(verification/'replay_checks.json',replay)
        seal(verification)
        report_html(out/'batch',out,manifest)
        results=load(out/'batch/statistics.json')
        success=all(r['status']=='SUCCESS_HISTORICAL_DEFINITION' for r in results)
        dump(out/'run.json',dict(status='HISTORICAL_DEFINITION_RESULTS' if success else 'PARTIAL_STATISTICS_BLOCKED',
             provenance=provenance(),orchestrator_sha256=sha(Path(__file__)),independent_tool_sha256=sha(HERE/'independent_real.py'),
             selected_trials=[c['job_id'] for c in selection],single_acceptance=True,
             preflight=dict(path=a.preflight.relative_to(root).as_posix(),seal_sha256=sha(a.preflight/'FINAL_HASHES.json')),
             statistics_success=success,method_judge='PROVISIONAL',scope='Source/implementation-verified historical-definition reproduction, not blanket scientific approval.'))
        seal(out);print('STUDY_STAGE_SEALED_WITH_REPORT');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_STUDY_STAGE');return 1


if __name__=='__main__':raise SystemExit(main())
