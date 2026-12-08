"""Append-only personal condition response analysis in the study tree."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import traceback

import pandas as pd

from personal_condition_response import prepare, calculate, TASKS, METRICS, COMPARATORS
from personal_condition_oracle import verify, verify_cells
from personal_condition_audit import resolve
from personal_condition_report import write_report
from performance_motion_sources import verify_unchanged
from reproduction_io import UNIT, load, dump, sha, source, verify_archive, new_archive, seal, provenance

SPEC=UNIT/'verification/personal_condition_response'


def table(out, name, rows):
    dump(out/(name+'.json'),rows)
    flat=[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows]
    pd.DataFrame(flat).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')


def snapshot(out):
    (out/'code').mkdir()
    for p in (UNIT/'tools').glob('*.py'):shutil.copyfile(p,out/'code'/p.name)
    for p in SPEC.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        dest=out/'specifications/personal_condition_response'/p.relative_to(SPEC)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    (out/'code/tests').mkdir()
    shutil.copyfile(UNIT/'tests/test_personal_condition_response.py',out/'code/tests/test_personal_condition_response.py')
    dump(out/'code_version.json',provenance())


def guards(audit):
    initial=load(audit/'initial_repo_hashes.json');changes=[]
    for name,digest in initial.items():
        p=UNIT/name
        assert p.is_file(), 'INITIAL_REPO_FILE_REMOVED'
        if sha(p)!=digest:changes.append(name)
    own=lambda n:'personal_condition' in n
    assert all(own(n) for n in changes), 'UNRELATED_INITIAL_REPO_BYTES_CHANGED'
    paths=[*SPEC.rglob('*'),*(UNIT/'tools').glob('personal_condition*.py'),UNIT/'tests/test_personal_condition_response.py']
    for p in paths:
        if not p.is_file() or '__pycache__' in p.parts:continue
        assert p.suffix in ('.md','.py','.json','.txt'), 'ENGINEERING_EXPORT_ALLOWLIST'
        text=p.read_text(encoding='utf-8-sig')
        assert '\ufffd' not in text
        assert not any(token in text for token in ('01_'+'UR_Lab','2025_'+'02 Asymmetry','Vicon:'+'S01','Cortex:'+'S09'))
    return dict(passed=True,initial_files_preserved=True,unrelated_initial_bytes_unchanged=True,
                intended_increment_changes=changes,engineering_utf8_and_purity=True)


def quote(v):return "'"+str(v).replace("'","''")+"'"


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--source-audit',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.data_root.absolute()
    assert a.output.absolute().is_relative_to(root/'6.Reproducibility')
    out=new_archive(root,a.output)
    try:
        audit=source(root,a.source_audit);verify_archive(audit)
        ar=load(audit/'run.json');assert ar['status']=='PASS_PERSONAL_CONDITION_SOURCE_AUDIT'
        oldrefs=load(audit/'references.json')
        for ref in oldrefs:verify_archive(source(root,ref['path']),ref['seal_sha256'])
        delivery=next(r for r in oldrefs if r['role']=='delivery')
        report,manifest,refs=resolve(root,delivery['path'])
        assert report.relative_to(root).as_posix()==ar['report'] and refs==oldrefs
        snapshot(out)
        dump(out/'engineering_guards.json',guards(audit))
        references=[dict(role='source_audit',path=a.source_audit,seal_sha256=sha(audit/'FINAL_HASHES.json')),*refs]
        dump(out/'references.json',references)
        dump(out/'source_manifest.json',manifest)
        dump(out/'inputs_before.json',verify_unchanged(root,manifest))
        print('PERSONAL_RESPONSE_SOURCE_GATES_PASS',flush=True)
        records=load(report/'recordings.json')
        table(out,'recordings',records)
        dump(out/'numeric_reuse.json',dict(path=report.relative_to(root).as_posix(),
             seal_sha256=sha(report/'FINAL_HASHES.json'),recordings_sha256=sha(report/'recordings.json'),
             policy='Exact sealed primary recordings only; no M2 reconstruction; new aggregation'))
        config=dict(tasks=list(TASKS),metrics=list(METRICS),endpoint='Score',comparators=list(COMPARATORS),
             expected_trials=manifest['expected_trials'],sample_sd_ddof=1,minimum_sd_n=2,
             method_judge='PROVISIONAL',joint_recording_set=True,between_subject_equal_weight=True,
             cross_condition_trial_pairing=False,individual_CI=False,correlation_test=False,regression_line=False)
        dump(out/'analysis_config.json',config)
        prepared=prepare(records,manifest['jobs'])
        table(out,'source_audit',prepared)
        result=calculate(prepared,manifest['expected_trials'])
        for name,rows in result.items():table(out,name,rows)
        checks=verify(records,manifest['jobs'],manifest['expected_trials'],result)
        checks.append(verify_cells(root,manifest))
        dump(out/'independent_checks.json',checks)
        assert all(c['passed'] and not c['error'] for c in checks), 'INDEPENDENT_ORACLE_FAILED'
        methods='''# 個人條件反應：來源、方法與限制

本輪新增的估計對象是每人 B−C 的動作與 Score 條件平均差；每任務、指標與 C 獨立。此為描述，不是原有人內斜率。
先取同錄製且 Score 與指定指標共同有效、來源匹配的試次，再條件內等權平均；群體摘要受試者等權。
共同集合、來源衝突、重複鍵全部隔離；原值、來源、排除理由、實際次數、每圖名單均保留。capture 不表示跨條件時間配對。
主描述用可用試次；兩條件共同有效試次數均等於來源已確認預期次數者列完整敏感度。
逐試次 sample SD 為 ddof=1，至少兩次；單次留空；GridShot 單次無跨試次 SD。未產生個人差值 CI、相關檢定或回歸線。
動作數值方向不代表優劣；正負差不標記穩定受益者。不作因果或中介解釋；同一受試者三個對比不能視為三位獨立受試者。
試次少、變異、量測誤差及缺失選擇限制個人差值的穩定性；完整敏感度亦可能有選擇偏差。
Score 計分公式及實際計分時長未確認；沿原單位，不計每秒率。
數值沿唯一 PASS_FOUR_TASK_DELIVERY 的 references／固定 seal、外部 PASS 及 numeric_reuse 回溯；主分析不取 M2 重建值。
每次執行核對原來源 hash、上游 seal、原 Score cells/value/type/cache/location，保存 inputs_before/after。
本次獨立核對逐項枚舉有效集合，以 statistics 重算均值、sample SD、B−C、受試者等權摘要、四象限與每圖集合。
原始動作訊號演算法的獨立驗證沿既有固定 seal 的外部 PASS；本輪未重新實作完整原始訊號處理。原始來源未變的證據另存。
方法層保持 PROVISIONAL；實作驗收不表示研究者已核可方法，不提升任何 status.judge。
學習需求：條件平均差、共同集合缺失偏差、少試次量測誤差、與人內斜率的差別；留本專案。
版本見 code_version.json、code/ 與 specifications/；上游 references.json；重播 RUN.ps1 必須指定新目錄。
'''
        (out/'METHODS.md').write_text(methods,encoding='utf-8')
        command='& '+quote(sys.executable)+' -B '+quote(out/'code/personal_condition_run.py')+' --data-root '+quote(root)+' --source-audit '+quote(a.source_audit)
        command+=' --output (Join-Path '+quote(root)+" '6.Reproducibility/personal_condition_response_REPLAY_NEW_NAME')"
        # Snapshot replay uses original tools for provenance/spec discovery; exact original command is also recorded.
        original='& '+quote(sys.executable)+' -B '+quote(Path(__file__).resolve())+' --data-root '+quote(root)+' --source-audit '+quote(a.source_audit)
        original+=' --output (Join-Path '+quote(root)+" '6.Reproducibility/personal_condition_response_REPLAY_NEW_NAME')"
        (out/'RUN.ps1').write_text('# Verify code_version tools hashes before replay; use a never-existing output.\n'+original+'\n',encoding='utf-8')
        write_report(out,records,result,references)
        print('PERSONAL_RESPONSE_REPORT_AND_ORACLE_PASS',flush=True)
        dump(out/'inputs_after.json',verify_unchanged(root,manifest))
        for ref in references:verify_archive(source(root,ref['path']),ref['seal_sha256'])
        dump(out/'run.json',dict(status='PERSONAL_CONDITION_RESPONSE_DESCRIPTIVE_COMPLETE',
             method_judge='PROVISIONAL',source_invariance=True,old_archives_invariance=True,
             independent_aggregation_checks=True,independent_raw_motion_reused_fixed_seal=True,
             report_pairs=24,endpoint='Score',source_audit=a.source_audit))
        seal(out);print('PERSONAL_CONDITION_RESPONSE_SEALED',flush=True)
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_SEE_STUDY_RESPONSE_FAILURE',flush=True)
        return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
