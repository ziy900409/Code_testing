"""Final fixed-seal entry for the independent-reference feasibility audit."""
import argparse
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import load, dump, source, sha, verify_archive, new_archive, seal, no_links
from motion_time_validation_run import write, freeze, verify_upstream


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--report', required=True);ap.add_argument('--report-seal', required=True)
    ap.add_argument('--validation', required=True);ap.add_argument('--validation-seal', required=True)
    ap.add_argument('--guards', type=Path, required=True);ap.add_argument('--cli-smoke', type=Path, required=True)
    ap.add_argument('--researcher-reply', default=None)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args();no_links(args.output.absolute(), args.data_root.absolute())
    root = args.data_root.resolve();output = args.output.resolve()
    if not output.is_relative_to(root/'6.Reproducibility'):raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    report, validation = source(root, args.report), source(root, args.validation)
    verify_archive(report, args.report_seal);verify_archive(validation, args.validation_seal)
    vr = load(validation/'run.json')
    assert vr['status'] == 'PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL'
    assert vr['report'] == args.report and vr['report_seal_sha256'] == args.report_seal
    assert load(args.guards)['status'] == 'PASS_SCOPED_PRESERVATION_ENCODING_PURITY_GIT_BYTES'
    assert load(args.cli_smoke)['status'] == 'PASS_SYNTHETIC_C3D_CLI_SMOKE'
    config = load(HERE/'analysis_config_02.json');verify_upstream(root, config)
    out = new_archive(root, output)
    for path in (args.guards, args.cli_smoke):shutil.copyfile(path, out/('preservation_guards.json' if path == args.guards else 'synthetic_cli_smoke.json'))
    for name in ('VERIFY.md', 'VERIFY_02.md', 'TRACE.md', 'SPEC.md', 'SPEC_02.md', 'COLLECTION_PLAN.md', 'FORMAT.md', 'template.json'):
        shutil.copyfile(HERE/name, out/name)
    refs = [dict(role='reference_feasibility_audit', path=args.report, seal_sha256=args.report_seal),
        dict(role='postseal_validation', path=args.validation, seal_sha256=args.validation_seal)]
    dump(out/'references.json', refs)
    write(out/'ANSWER.md', '# 獨立分段驗證交付\n\n'+
        '工程層通過；獨立參考不足；方法PROVISIONAL。本輪沒有新的Score關聯，也沒有代填status.judge。\n\n'+
        f'[繁中報告](../{report.name}/REPORT.html) · [參考盤點](../{report.name}/reference_inventory.json) · '+
        f'[錄製層級表](../{report.name}/recording_validation.csv) · [不可估原因](../{report.name}/not_estimable_reasons.json)\n\n'+
        '1. 尚無已確認可作定量真值的參考；既有中繼資料及影像僅作配置線索。\n'+
        '2. 兩項候選指標可按定義計算；真實量測可靠性尚不能確認。\n'+
        '3. 合成工程通過；真實驗證不可估來自參考、同步、精度不足；方法尚待判定。\n'+
        '4. 六個門檻與0.10秒去島／0.05秒合併規則仍暫定，沒有新主要門檻。\n'+
        '5. 合成或新配置補錄證據不能自動驗證當年錄製。\n'+
        '6. 尚不具備另開Score關聯規格的條件；先取得獨立證據與方法判定。\n\n'+
        '研究者補充回覆見researcher_reply.json；這不將未解析檔案內容變成不存在的證明。\n\n'+
        '補錄方案、格式、工程結果與追蹤見本目錄；實驗事實清單見報告階段RESEARCHER_FACTS.md。入口及全部上游均以references.json固定seal。\n')
    dump(out/'researcher_reply.json', dict(question_scope='Additional fixed/known-speed operation records, matching video list or sync records',
        reply=args.researcher_reply, interpretation='USER_REPLY_NOT_A_METHOD_JUDGEMENT'))
    freeze(out)
    def q(v):return "'"+str(v).replace("'", "''")+"'"
    cmd = '& '+q(sys.executable)+' -B '+q(out/'code/verification/motion_time_validation/delivery.py')
    cmd += ' --data-root '+q(root)+' --report '+q(args.report)+' --report-seal '+q(args.report_seal)
    cmd += ' --validation '+q(args.validation)+' --validation-seal '+q(args.validation_seal)
    cmd += ' --guards '+q(out/'preservation_guards.json')+' --cli-smoke '+q(out/'synthetic_cli_smoke.json')
    if args.researcher_reply is not None:cmd += ' --researcher-reply '+q(args.researcher_reply)
    cmd += ' --output '+q(output.parent/(output.name+'_REPLAY_NEW_NAME'))
    write(out/'RUN.ps1', cmd+'\n')
    verify_archive(report, args.report_seal);verify_archive(validation, args.validation_seal)
    dump(out/'run.json', dict(status='PASS_INDEPENDENT_SEGMENTATION_FEASIBILITY_DELIVERY_REFERENCE_INSUFFICIENT',
        engineering_passed=True, postseal_validation_passed=True, reference_status='REFERENCE_INSUFFICIENT',
        method_status='PROVISIONAL', method_judge=None, estimated_new_score_associations=False,
        ready_for_score_specification=False, original_sources_and_archives_preserved=True))
    print('FINAL_DELIVERY_SEALED', seal(out))


if __name__ == '__main__':main()
