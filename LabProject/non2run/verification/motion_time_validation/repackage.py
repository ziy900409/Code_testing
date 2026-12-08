"""Preserve sealed numeric bytes and produce a complete frozen audit replay bundle."""
import argparse
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import load, dump, source, sha, verify_archive, new_archive, seal, no_links
from motion_time_validation_run import freeze, command, write, verify_upstream


def main():
    ap = argparse.ArgumentParser();ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--report', required=True);ap.add_argument('--report-seal', required=True)
    ap.add_argument('--validation', required=True);ap.add_argument('--validation-seal', required=True)
    ap.add_argument('--engineering', type=Path, required=True);ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args();no_links(a.output.absolute(), a.data_root.absolute())
    root = a.data_root.resolve();output = a.output.resolve()
    if not output.is_relative_to(root/'6.Reproducibility'):raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    report, validation = source(root, a.report), source(root, a.validation)
    verify_archive(report, a.report_seal);verify_archive(validation, a.validation_seal)
    vr = load(validation/'run.json')
    assert vr['status'] == 'PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL'
    assert vr['report'] == a.report and vr['report_seal_sha256'] == a.report_seal
    e = load(a.engineering/'run.json');assert e['status'] == 'PASS_SYNTHETIC_ENGINEERING'
    for name,digest in e['sources'].items():assert sha(source(UNIT, name)) == digest
    assert load(a.engineering/'packaging_increment.json')['numeric_kernels_unchanged']
    config = load(HERE/'analysis_config_02.json');verify_upstream(root, config)
    out = new_archive(root, output)
    skipped = {'code', 'engineering', 'code_version.json', 'run.json', 'RUN.ps1', 'FINAL_HASHES.json'}
    reused = {}
    for p in report.iterdir():
        if p.name in skipped:continue
        assert p.is_file()
        shutil.copyfile(p, out/p.name);reused[p.name] = sha(p)
        assert sha(out/p.name) == reused[p.name]
    shutil.copytree(a.engineering, out/'engineering')
    freeze(out)
    # Verify the exact source gate used by an audit replay, including tests.
    for name,digest in e['sources'].items():assert sha(source(out/'code', name)) == digest
    dump(out/'packaging_reuse.json', dict(numeric_report=dict(path=a.report, seal_sha256=a.report_seal),
        numeric_validation=dict(path=a.validation, seal_sha256=a.validation_seal),
        files_reused_byte_exact=reused, changed_behavior='FROZEN_BUNDLE_INCLUDES_TEST_SOURCE_HASH_INPUTS',
        numeric_reestimated=False, frozen_source_gate_layout_passed=True))
    args = argparse.Namespace(mode='audit', data_root=root, engineering=out/'engineering', manifest=None, report=None)
    command(out, args)
    write(out/'REPLAY_NOTES.md', '# 凍結重播補齊\n\n'+
        '原封存與驗證以packaging_reuse.json固定seal；盤點、錄製表、報告與全部數值bytes原樣承接。只補齊凍結套件所需測試來源，不重新估計。\n\n'+
        'RUN.ps1可從本階段凍結code執行完整audit；入口會再次檢查全部source hash（含測試）、固定上游seal與原始資料。純合成測試已直接執行凍結入口；frozen_source_gate_layout_passed核對實際audit來源清單。\n')
    run = load(report/'run.json');run.update(packaging_increment=True, numeric_reestimated=False,
        frozen_source_gate_layout_passed=True)
    dump(out/'run.json', run)
    verify_archive(report, a.report_seal);verify_archive(validation, a.validation_seal)
    print('PASS_COMPLETE_FROZEN_AUDIT_PACKAGE', seal(out))


if __name__ == '__main__':main()
