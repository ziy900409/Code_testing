"""Final delivery gate, fixing report and post-seal oracle by their seals."""
import argparse
from pathlib import Path
import re
import shutil
import sys
import traceback

from personal_condition_run import guards
from reproduction_io import UNIT,load,dump,sha,source,verify_archive,new_archive,seal,provenance


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--report',required=True);p.add_argument('--validation',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.data_root.absolute()
    assert a.output.absolute().is_relative_to(root/'6.Reproducibility')
    out=new_archive(root,a.output)
    try:
        report=source(root,a.report);validation=source(root,a.validation)
        verify_archive(report);verify_archive(validation)
        rr=load(report/'run.json');vr=load(validation/'run.json')
        assert rr['status']=='PERSONAL_CONDITION_RESPONSE_DESCRIPTIVE_COMPLETE'
        assert vr['status']=='PASS' and vr['report']==a.report
        assert vr['report_seal_sha256']==sha(report/'FINAL_HASHES.json')
        for path,file in ((report,'independent_checks.json'),(validation,'checks.json')):
            assert all(c['passed'] and not c['error'] for c in load(path/file))
        for path in (report,validation):
            assert load(path/'inputs_before.json')==load(path/'inputs_after.json')
        refs=load(report/'references.json')
        for ref in refs:verify_archive(source(root,ref['path']),ref['seal_sha256'])
        audit=source(root,next(r['path'] for r in refs if r['role']=='source_audit'))
        dump(out/'engineering_guards.json',guards(audit))
        frozen=load(UNIT/'verification/personal_condition_response/evidence_04/CHECKS.json')
        assert frozen['passed']
        for name,digest in frozen['source_hashes'].items():
            assert sha(UNIT/name)==digest
            copied=report/'code'/('tests/'+Path(name).name if name.startswith('tests/') else Path(name).name)
            assert sha(copied)==digest
        assert load(UNIT/'verification/personal_condition_response/REGRESSION_FINAL.json')['passed']
        acceptance=load(report/'report_acceptance.json')
        assert acceptance['passed'] and acceptance['figure_pairs']==24
        figures=load(report/'figure_manifest.json');sets=load(report/'figure_sets.json')
        assert len(figures)==24
        for figure in figures:
            assert len(figure['panels'])==(6 if figure['figure'].endswith('_responses') else 3)
            for panel in figure['panels']:assert panel in sets
            for ext in ('svg','png'):assert (report/'figures'/(figure['figure']+'.'+ext)).is_file()
        text=(report/'REPORT.html').read_text(encoding='utf-8')
        for link in re.findall(r'(?:href|src)="([^"]+)"',text):assert (report/link).is_file()
        dump(out/'references.json',[dict(role='report',path=a.report,seal_sha256=sha(report/'FINAL_HASHES.json')),
             dict(role='validation',path=a.validation,seal_sha256=sha(validation/'FINAL_HASHES.json')),*refs])
        dump(out/'code_version.json',provenance())
        shutil.copyfile(Path(__file__),out/'personal_condition_delivery.py')
        spec=out/'specifications';shutil.copytree(UNIT/'verification/personal_condition_response',spec,
                 ignore=shutil.ignore_patterns('__pycache__'))
        def q(v):return "'"+str(v).replace("'","''")+"'"
        replay='& '+q(sys.executable)+' -B '+q(Path(__file__).resolve())+' --data-root '+q(root)+' --report '+q(a.report)+' --validation '+q(a.validation)
        replay+=' --output (Join-Path '+q(root)+" '6.Reproducibility/personal_condition_delivery_REPLAY_NEW_NAME')\n"
        (out/'RUN.ps1').write_text(replay,encoding='utf-8')
        (out/'README.md').write_text('# 個人條件反應最終交付\n\n'
            '以 references.json 的 report／validation 固定 seal 為準，不依日期或編號選版本。\n\n'
            f'- [繁中 HTML](../{report.name}/REPORT.html)\n'
            f'- [描述性回答](../{report.name}/ANSWER.md)\n'
            f'- [來源、方法與限制](../{report.name}/METHODS.md)\n'
            f'- [計算摘要](../{report.name}/summaries.csv)\n'
            f'- [個人差值](../{report.name}/points.csv)\n'
            f'- [圖與集合](../{report.name}/figure_manifest.json)\n'
            f'- [封存後獨立核對](../{validation.name}/checks.json)\n\n'
            '分析、驗證與交付皆有 RUN.ps1；重播一律使用新目錄。原分析的工具與測試 bytes 對應 evidence_04 的 source_hashes；'
            '完整工具版本及鎖定依賴見 code_version.json。重播前核對原工作區工具 hash；如不同，從 code/ 快照於隔離位置還原同一 non2run 目錄配置，'
            '並帶入 specifications/ 與相同 lock 的既有 .venv-analysis，再指定新的來源稽核與輸出階段。\n\n'
            '原始動作訊號演算法的獨立驗證沿固定的既有外部 PASS；本次新獨立驗證的範圍為來源枚舉、原 cells 與新增條件差值聚合。方法仍 PROVISIONAL。\n',encoding='utf-8')
        dump(out/'run.json',dict(status='PASS_PERSONAL_CONDITION_DELIVERY',report=a.report,validation=a.validation,
             independent_postseal_validation=True,source_invariance=True,old_archives_invariance=True,
             engineering_preservation=True,frozen_tools_tests=True,method_judge='PROVISIONAL'))
        seal(out);print('PASS_PERSONAL_CONDITION_DELIVERY_SEALED',flush=True)
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_SEE_STUDY_DELIVERY_FAILURE',flush=True)
        return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
