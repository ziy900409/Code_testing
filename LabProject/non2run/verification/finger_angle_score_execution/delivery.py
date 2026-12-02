"""Readable final delivery in a new study stage, without changing analysis archives."""
import argparse
import html
import json
from pathlib import Path
import sys
import traceback

import pandas as pd

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,new_archive,seal,sha,source,verify_archive,provenance,snapshot
from finger_angle_score_run import workbook_rows,dump_channel_metadata


def emg_appendix(root,pairs,stage,out):
    prior=root/'6.Reproducibility/mvc_reference_loading_20261201_03'
    verify_archive(prior)
    qc=load(stage/'emg_quality.json')
    sources={};books=[]
    for pair in pairs:
        for item in pair['motion']['original']['sources']:
            if item['role']=='mvc':sources[item['path']]=item
    for name,item in sorted(sources.items()):
        record=dict(source=item,formal_usable=False)
        try:
            path=source(root,name);before=snapshot(path)
            if before['sha256']!=item['sha256']:raise ValueError('MVC source hash differs from original inventory')
            cells=workbook_rows(path)
            record.update(status='FILE_READABLE_FORMAL_METHOD_UNRESOLVED',source_before=before,source_after=snapshot(path),
                sheets=cells,formula_cells=sum(c['type']=='f' for b in cells for c in b['cells']),
                gate='File values/cache are candidates only; original MVC preprocessing, formula use and muscle mapping not approved.')
            if record['source_before']!=record['source_after']:raise ValueError('MVC source changed during read')
        except Exception:
            record.update(status='MVC_FILE_QC_FAILED',detail=traceback.format_exc())
        books.append(record)
    channels=[]
    for trial in qc:
        channels.append(dict(trial=trial['trial'],system=trial['system'],storage_status=trial['storage_status'],
            raw_channel_names=[c['name'] for c in trial.get('channels',[])],electrode_placement='UNRESOLVED',
            accepted_preprocessing='UNRESOLVED',usable_MVC_denominator=False,
            sync='Integrated analog relative index/fs storage window only; hardware delay/drift not certified' if trial['system']=='Vicon' else
                 'Observed per-channel clock/trigger formal-window mapping unresolved; t_EMG=t_C3D-T unchanged',
            mean_RMS=None,percent_MVC=None))
    # Save the original cell types/formulas/cache without evaluating anything.
    def scalar(value):
        if isinstance(value,dict):return {k:scalar(v) for k,v in value.items()}
        if isinstance(value,list):return [scalar(v) for v in value]
        return value.isoformat() if hasattr(value,'isoformat') else value
    dump_channel_metadata(out/'mvc_workbooks.json',scalar(books))
    dump_channel_metadata(out/'emg_method_gates.json',dict(trials=channels,
        prior_reference_loading=dict(path=prior.relative_to(root).as_posix(),seal_sha256=sha(prior/'FINAL_HASHES.json'),
            scope='Prior representative-source file/conditional mapping audit, not this entire SmallFlick cohort.',
            claims=load(prior/'claims.json'),source_chains=load(prior/'source_chains.json')),
        formal_normalization=False,formal_mean_RMS=False,
        limits='Raw-channel identity is not muscle/electrode provenance. Hash/readability or cached formula values do not certify an MVC denominator.'))


def pairing_review(root,pairs,out):
    manifest_path=root/'6.Reproducibility/dispersion_preflight_20261201_02/manifest.json'
    manifest=load(manifest_path)
    prior=root/'6.Reproducibility/finger_angle_score_preflight_20261202_06'
    verify_archive(prior)
    if load(prior/'run.json')['manifest_sha256']!=sha(manifest_path):
        raise ValueError('Candidate manifest differs from the accepted motion manifest.')
    identities={r['canonical_id']:r for r in manifest['source_identities']}
    jobs={r['job_id']:r for r in manifest['cases'] if r['selected'] and r['task']=='SmallFlick'}
    if set(jobs)!={p['motion']['job_id'] for p in pairs}:raise ValueError('Pair/motion membership differs.')
    checks=[];seen=set()
    for pair in pairs:
        s,j=pair['score'],pair['motion'];person=identities[j['subject']]
        aliases=[person['directory_id'],*json.loads(person['file_aliases'])]
        if s['score_subject'] not in aliases:raise ValueError('Exact alias is not supported by source inventory.')
        number=int(s['score_subject'][1:]);system='Vicon' if 1<=number<=8 else 'Cortex' if 9<=number<=12 else None
        key=(j['subject'],'SmallFlick',j['condition'],int(j['capture_trial']))
        if key in seen:raise ValueError('Independent duplicate pairing key.')
        seen.add(key)
        if (s['system']!=system or j['system']!=system or s['subject']!=j['subject'] or
            s['condition']!=j['condition'] or s['raw_task']!='SamllFlick' or s['task']!='SmallFlick' or
            int(s['score_trial'])!=int(j['capture_trial'])):raise ValueError('Independent pairing key mismatch.')
        if j['path']!=jobs[j['job_id']]['path'] or j['sha256']!=jobs[j['job_id']]['sha256']:
            raise ValueError('Independent motion source mismatch.')
        if j['staging_trial'] not in (None,'') and int(j['staging_trial'])!=int(s['score_trial']):
            raise ValueError('Independent staging identity mismatch.')
        checks.append(dict(trial=j['job_id'],excel_row=s['excel_row'],exact_alias=True,instrument_policy=True,
                           task_condition_capture_key=True,original_motion_hash=True,passed=True))
    dump(out/'pairing_independent.json',dict(manifest_sha256=sha(manifest_path),checks=checks,all_passed=True,
        limits='Verifies identity/trial/file keys; does not invent score timestamps or certify electrode/marker placement.'))


def build(root,stage,independent,out):
    verify_archive(stage);verify_archive(independent)
    check=load(independent/'checks.json')
    if not check['all_passed'] or check['stage']['seal_sha256']!=sha(stage/'FINAL_HASHES.json'):
        raise ValueError('Independent verification does not refer to this analysis.')
    run=load(stage/'run.json');models=load(stage/'models.json');metrics=load(stage/'trial_metrics.json')
    preflight=source(root,run['preflight']['path']);verify_archive(preflight,run['preflight']['seal_sha256'])
    pairs=load(preflight/'pairs.json');table=load(stage/'subject_condition.json')
    pairing_review(root,pairs,out)
    emg_appendix(root,pairs,stage,out)
    p=models['primary'];c=p.get('coefficients',{}).get('theta_W')
    if p['status']=='SUCCESS':
        low,high=c['ci95']
        interpretation=('95% CI整段為正，資料支持同人角度較大時Score較高的關聯。' if low>0 else
                        '95% CI整段為負，方向與原先正向假設相反。' if high<0 else
                        '95% CI跨越零，這批資料尚未提供明確的人內正向關聯證據；不等於證明沒有關聯。')
        answer=f'主模型人內斜率為每增加1度，Score差 {c["estimate"]:.8g}，95% CI [{low:.8g}, {high:.8g}]。'+interpretation
    else:
        answer='主模型狀態為 '+p['status']+'；原因 '+p.get('reason','variance boundary')+'。不得以替代模型宣稱主要假設得到支持。'
    rows=[]
    for name,r in models.items():
        w=r.get('coefficients',{}).get('theta_W',{});b=r.get('coefficients',{}).get('theta_B',{})
        rows.append(dict(model=name,status=r['status'],within_slope=w.get('estimate'),within_CI95=w.get('ci95'),
                         between_slope=b.get('estimate'),between_CI95=b.get('ci95'),within_p=w.get('p'),
                         secondary_p_Bonferroni3=r.get('p_bonf3'),secondary_family_CI=r.get('ci_family3')))
    failures=[]
    for pair in pairs:
        j,s=pair['motion'],pair['score'];reasons=[]
        if pair['status']!='READY':reasons.append(pair.get('reason','UNKNOWN_MARKER_FAILURE'))
        if s['score_status']!='VALID':reasons.extend(s['score_failure_reasons'])
        if reasons:failures.append(dict(subject=j['subject'],condition=j['condition'],score_trial=s['score_trial'],
            capture_trial=j['capture_trial'],staging_trial=j['staging_trial'],excel_row=s['excel_row'],
            original_recording_filename=pair.get('original_recording_filename',Path(j['path']).name),reason='; '.join(reasons)))
    body=['# I–M 四點夾角與 SmallFlick 表現：交付報告',answer,
          '本輪為再分析。兩儀器代表試次通過獨立核對後才全批；所有成功、拒絕、先前INCOMPLETE與封存均保留。',
          f'原選定試次 {len(run["selected_trials"])}；成功角度 {len(metrics)}；主分析有效配對 {len(run["included_trials"])}；受試者 {len(run["included_subjects"])}；人×條件 {len(table)}。',
          '每人每條件至少一個有效角度–Score配對，雙方只平均相同試次，等權；四條件完整才進人內/間模型。缺失可能非隨機。缺失規則在來源預檢後、角度–Score結果前固定。',
          '## 主要、條件調整敏感度及次要分析',pd.DataFrame(rows).to_html(index=False),
          '人內斜率回答同人條件間的角度–Score關聯；人間斜率比較不同人平均角度，不能替代主問題。產品調整模型估計額外關聯，與未調整主模型分開。',
          'REML/BFGS、受試者隨機截距、雙側normal Wald95% CI；小群組樣本的漸近CI可能偏窄，無小樣本df校正。沒有依p值更換模型或刪高值。失敗/邊界模型照實列出。',
          'accuracy/hitcount可能構成Score，演算法未由工作簿確認，因此只能解讀為表現拆解；不能視為獨立佐證。次要三關聯Bonferroni×3，條件六比較另Bonferroni×6。',
          '## 角度條件差異','<pre>'+html.escape(json.dumps(load(stage/'condition_statistics.json'),ensure_ascii=False,indent=2))+'</pre>',
          '## 完整性與未納入清單',pd.DataFrame(failures).to_html(index=False),
          '完整四標記逐角色原index/residual無效清單、所有原始工作簿cell/公式/cache、三套試次標籤與Motion_File、原檔名及hash均可回溯下列檔案。工作簿唯讀，無巨集、重算或外部連結更新。',
          '3D四點向量為 I2−I1 與 R.M.Finger2−R.M.Finger1，按現有命名為食指–中指；保留先前口述中指–無名指差異。此為節段夾角，不能稱純外展角；手指R.M.Finger2與滑鼠M2不同。',
          '20秒及起點依研究者定義和既有staging/直接錄製key；分數檔無計分時間戳或duration，沒有獨立task log證明Score實際計分起訖。檔案鏈支持同試次任務配對，方法限制保留。',
          '## 圖表']
    for name,label in (('paired_conditions.png','角度條件配對'),('individual_angle_score.png','逐人角度與Score'),('within_subject.png','受試者內中心化關聯')):
        body.append(f'![{label}](../{stage.name}/{name})')
    body += ['## Heading與EMG',
          'Heading已按完全相同motion hash與20秒原index連接封存primary面積，保留其滑鼠M2補值狀態；手指不補值。',
          'EMG通道與儲存品質逐試次已檢查；貼點到肌群、各試次同步/延遲/漂移、正式RMS處理與可用MVC分母仍未取得。品質資料及明確輸入介面已完成，正式平均RMS與%MVC保持未決，不阻擋角度–Score分析。',
          '## 可追溯輸出']
    links=[('每試次角度與表現CSV',stage/'trial_metrics.csv'),('每人每條件CSV',stage/'subject_condition.csv'),
           ('全部逐試次完整來源JSON',stage/'trial_metrics.json'),('正式配對及儲存格來源',preflight/'pairs.json'),
           ('四標記完整性與失敗原index',preflight/'four_marker_qc.json'),('來源配對失敗',preflight/'pair_failures.json'),
           ('角度計算失敗',stage/'failures.json'),('缺分數拒絕',stage/'score_rejections.json'),('缺條件受試者',stage/'excluded_subjects.json'),
           ('完整模型及診斷',stage/'models.json'),('Heading來源連接',stage/'heading_join.json'),('EMG儲存QC',stage/'emg_quality.json'),
           ('EMG輸入介面與缺件',stage/'emg_interface.json'),('獨立統計核對',independent/'checks.json'),('完整分析報告',stage/'REPORT.html')]
    for label,path in links:
        body.append(f'[{label}](../{path.parent.name}/{path.name})')
    body += ['[本集合MVC工作簿唯讀品質與原cell/公式/cache](mvc_workbooks.json)',
             '[逐試次EMG方法門檻與既有MVC來源證據](emg_method_gates.json)',
             '[來源別名、儀器、試次與hash獨立核對](pairing_independent.json)']
    body += ['## 四層判定',
        '實作層：合成已知答案/不變性/M0/mutation/trace/impact/回歸通過，真實BA+scalar角/Decimal平均/獨立profile REML與GLS/統計核對通過。',
        '檔案層：同試次key與來源/cell/標記/原index可追溯；缺表現值及無效手指明列拒絕，來源與新舊封存hash保持。沒有獨立計分時間戳證明，不能把hash核對提升為實驗執行證明。',
        '方法層：依研究者明示定義/既有動作前處理及本輪凍結統計設定執行；KB judge未提升。貼點生理意義、歷史runtime、系統可比性、小樣本模型限制仍保留。',
        '因果層：角度、產品、heading、EMG及Score關聯皆不能直接推論因果、外展改善或中介。未確認先前產品測試與本資料的獨立性。']
    (out/'REPORT.md').write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    chunks=[]
    for line in body:
        if line.startswith('#'):chunks.append('<h2>'+html.escape(line.lstrip('# '))+'</h2>')
        elif line.startswith('!'):chunks.append('<img style="max-width:100%" src="'+line.split('](')[1][:-1]+'">')
        elif line.startswith('['):
            label,url=line[1:].split('](');chunks.append('<p><a href="'+url[:-1]+'">'+html.escape(label)+'</a></p>')
        elif line.startswith('<'):chunks.append(line)
        else:chunks.append('<p>'+html.escape(line)+'</p>')
    (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font-family:Arial;max-width:1300px;margin:32px auto;line-height:1.6}table{border-collapse:collapse;font-size:12px}th,td{border:1px solid #bbb;padding:5px}pre{white-space:pre-wrap}</style>'+''.join(chunks),encoding='utf-8')
    dump(out/'run.json',dict(analysis=dict(path=stage.relative_to(root).as_posix(),seal_sha256=sha(stage/'FINAL_HASHES.json')),
        independent=dict(path=independent.relative_to(root).as_posix(),seal_sha256=sha(independent/'FINAL_HASHES.json')),
        provenance=provenance(),script_sha256=sha(Path(__file__)),implementation='PASS',file_evidence='TRACEABLE_WITH_LIMITATIONS',
        method_judge='PROVISIONAL',causal_claim='NOT_SUPPORTED_BY_DESIGN'))


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--independent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        build(root,source(root,str(a.stage.absolute().relative_to(root))),source(root,str(a.independent.absolute().relative_to(root))),out)
        seal(out);print('FINAL_ANGLE_SCORE_REPORT_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_FINAL_ANGLE_SCORE_REPORT');return 1


if __name__=='__main__':raise SystemExit(main())
