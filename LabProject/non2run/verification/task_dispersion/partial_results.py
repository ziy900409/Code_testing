"""Verify usable sealed outputs without admitting failed trials or rewriting prior archives."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import sys
import traceback

import ezc3d
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,new_archive,provenance,seal,sha,verify_archive
from independent_real import verify_trials,verify_statistics,replay_equal
from execute_study import report_html


def archive_snapshot(root):
    return {p.relative_to(root).as_posix():sha(p) for p in root.rglob('*') if p.is_file()}


def invalid_evidence(root,cases,out):
    rows=[]
    for case in cases:
        path=root/case['path'];assert sha(path)==case['sha256']
        c=ezc3d.c3d(str(path));lo,hi=case['raw_indices'];indices=case['marker_indices']
        values=c['data']['points'][:3,indices,lo:hi].transpose(2,1,0)
        residual=c['data']['meta_points']['residuals'][0,indices,lo:hi].T
        flags=~np.isfinite(values).all(axis=2)|~np.isfinite(residual)|(residual<0)
        assert flags.any()
        np.savez_compressed(out/(case['job_id']+'_invalid_window.npz'),raw=values,residuals=residual,invalid=flags)
        for marker in range(2):
            where=np.flatnonzero(flags[:,marker])+lo
            rows.append(dict(job_id=case['job_id'],subject=case['subject'],task=case['task'],condition=case['condition'],
                capture_trial=case['capture_trial'],staging_trial=case['staging_trial'],
                raw_marker_label=case['marker_labels'][marker],raw_indices=case['raw_indices'],
                invalid_raw_indices=where.tolist(),nonfinite_coordinate_count=int(np.count_nonzero(~np.isfinite(values[:,marker]).all(axis=1))),
                negative_residual_count=int(np.count_nonzero(residual[:,marker]<0)),source_sha256=case['sha256'],
                cause='Stored marker validity/coordinates only; no hardware or occlusion cause inferred.'))
    return rows


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True,type=Path);p.add_argument('--prior',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args(argv);root=a.data_root.absolute();prior=a.prior.absolute()
    try:
        if not prior.is_relative_to(root):raise ValueError('Prior outside research root.')
        out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        before=archive_snapshot(prior);batch=prior/'batch';verify_archive(batch)
        manifest=load(root/'6.Reproducibility/dispersion_preflight_20261201_02/manifest.json')
        jobs=load(batch/'jobs.json');by_id={j['job_id']:j for j in jobs}
        successful=[c for c in manifest['cases'] if by_id[c['job_id']]['status']=='SUCCESS']
        failed=[c for c in manifest['cases'] if c['selected'] and by_id[c['job_id']]['status']!='SUCCESS']
        assert len(successful)+len(failed)==sum(c['selected'] for c in manifest['cases'])
        verification=new_archive(root,out/'independent')
        trial_checks=verify_trials(root,batch,successful)
        assert len(trial_checks)==len(successful)
        statistics=verify_statistics(batch,manifest['subjects'])
        selected_ids=load(prior/'selection/selection.json')['jobs']
        singles=[c for c in manifest['cases'] if c['job_id'] in selected_ids]
        replay=replay_equal(prior/'single',batch,singles)
        dump(verification/'trial_checks.json',trial_checks)
        dump(verification/'statistics_checks.json',statistics)
        dump(verification/'replay_checks.json',replay)
        dump(verification/'retained_failed_jobs.json',failed)
        seal(verification)
        invalid=out/'invalid_markers';invalid.mkdir()
        invalid_rows=invalid_evidence(root,failed,invalid)
        dump(invalid/'invalid_rows.json',invalid_rows)
        pd.DataFrame(invalid_rows).to_csv(invalid/'invalid_rows.csv',index=False,encoding='utf-8-sig')
        report_html(batch,out,manifest)
        html_path=out/'RESULTS.html';body=html_path.read_text(encoding='utf-8')
        relative=os.path.relpath(batch,out).replace('\\','/')
        body=body.replace('src="batch/','src="'+relative+'/')
        body+='<h2>SmallFlick 未完成的必要試次</h2><p>研究者回覆沒有核可的缺失處理／最低有效試次規則或完整重建來源，因此保留拒絕；沒有剔除後重算或補零。原執行父階段INCOMPLETE保持，此新階段只核對封存子輸出並交付部分結果。</p>'
        body+=pd.DataFrame(invalid_rows).to_html(index=False)
        body+='<p>LargeFlick：完整來源集合統計與獨立oracles通過。SmallFlick：完整集合統計未執行；已完成試次數值僅供追溯，不能稱整個任務已通過。所有數值與來源細節均僅保存在研究根目錄。</p>'
        html_path.write_text(body,encoding='utf-8',newline='\n')
        after=archive_snapshot(prior);assert before==after
        result=dict(status='PARTIAL_RESULTS_INDEPENDENTLY_VERIFIED',provenance=provenance(),
            prior=dict(path=prior.relative_to(root).as_posix(),parent_incomplete=(prior/'INCOMPLETE').exists(),
                       batch_seal_sha256=sha(batch/'FINAL_HASHES.json'),archive_snapshot=before),
            successful_trial_count=len(successful),failed_trial_count=len(failed),
            expected_selected_trial_count=len(successful)+len(failed),job_states=dict(Counter(j['status'] for j in jobs)),
            statistics_checks=statistics,failed_trials_retained=True,no_imputation_or_exclusion=True,
            prior_success_and_incomplete_bytes_unchanged=True,method_judge='PROVISIONAL_HISTORICAL_DEFINITION',
            tool_hashes={p.name:sha(p) for p in (Path(__file__),HERE/'independent_real.py',HERE/'execute_study.py')})
        dump(out/'run.json',result)
        (out/'REPORT.md').write_text('''# 分散支線部分結果交付

主報告為 RESULTS.html。LargeFlick 的完整十二人歷史定義統計已獨立核對；SmallFlick 兩筆必要來源在20秒窗含原始標記無效／缺失，研究者回覆沒有既定處理規格，故不產生其完整集合推論。
invalid_markers 保存原始樣本索引、標記名、validity／非有限flags與原窗，沒有推論硬體或缺失成因。independent 保存所有成功試次的 source／BA濾波／scalar面積核對、LargeFlick的Decimal彙整／statsmodels ANOVA／SciPy與歷史PG配對核對，以及四個代表試次重跑一致性。
原父階段INCOMPLETE與其全部成功封存子階段保留；新交付階段明示prior batch seal，不追加舊檔，不把部分成功稱兩任務全部完成。
方法為研究者明確選擇的歷史定義重現，加上新確認20秒與Vicon起點；不同儀器原XY物理可比性、模型適用性及當年runtime未被軟體驗收證明，方法judge維持暫定。
''',encoding='utf-8',newline='\n')
        seal(out);print('PARTIAL_RESULTS_REPORT_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_PARTIAL_RESULTS_STAGE');return 1


if __name__=='__main__':raise SystemExit(main())
