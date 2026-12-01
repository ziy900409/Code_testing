"""Build a diagnostic cohort manifest ONLY in a new authorized research stage."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_driver import GATES, research_stage
from reproduction_io import (CANDIDATE, REPO, dump, load, new_archive, provenance,
    seal, sha, snapshot, source, verify_archive)


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def inspect_old_hashes(root, archive, name, relative_base):
    records = load(archive / name)
    mapping = records if isinstance(records, dict) else {r['path']: r['sha256'] for r in records}
    result = []
    for relative, expected in mapping.items():
        path = Path(relative)
        p = path if path.is_absolute() else source(relative_base, relative)
        if not p.resolve().is_relative_to(root.resolve()):
            raise ValueError('Historical hash path outside research root.')
        old = expected['sha256'] if isinstance(expected, dict) else expected
        current = sha(p) if p.is_file() else None
        result.append(dict(path=p.relative_to(root).as_posix(), expected_sha256=old,
                           actual_sha256=current, status='PASS' if old == current else 'SOURCE_DRIFT_OR_MISSING'))
    return result


def prepare(root, out):
    audit = root / '6.Reproducibility/audit_20261130_02'
    timing = root / '6.Reproducibility/timing_20261130_02'
    current_timing = root / '6.Reproducibility/timing_20261130_04'
    previous = root / '6.Reproducibility/mvc_reference_loading_20261201_03'
    output_checks = inspect_old_hashes(root, audit, 'output_hashes.json', audit)
    if any(r['status'] != 'PASS' for r in output_checks):
        raise ValueError('Current audit archive changed.')
    source_checks = inspect_old_hashes(root, audit, 'input_hashes.json', root)
    for folder in (timing, current_timing):
        checked = inspect_old_hashes(root, folder, 'output_hashes.json', folder)
        if any(r['status'] != 'PASS' for r in checked):
            raise ValueError('Selection archive changed.')
        output_checks.extend(checked)
    verify_archive_legacy = load(previous / 'FINAL_HASHES.json')
    from official_reexport import check_manifest
    if not check_manifest(previous, verify_archive_legacy)['passed']:
        raise ValueError('Latest source-chain archive changed.')
    prior = inspect_old_hashes(root, previous, 'sources_before.json', root)
    dump(out / 'source_revalidation.json', dict(audit_inputs=source_checks,
         latest_source_snapshot=prior, output_seals=output_checks,
         note='Historical document drift and missing files are retained; no causal explanation or source restoration.'))
    identities = csv_rows(audit / 'identity_map.csv')
    raw = csv_rows(audit / 'raw_inventory.csv')
    stages = csv_rows(audit / 'staging_links.csv')
    emgs = csv_rows(audit / 'emg_inventory.csv')
    expectations = csv_rows(audit / 'trial_completeness.csv')
    conditions = csv_rows(audit / 'condition_completeness.csv')
    baseline_selection, latest_selection = load(timing / 'selection.json'), load(current_timing / 'selection.json')
    if [s['sources'] for s in baseline_selection] != [s['sources'] for s in latest_selection]:
        raise ValueError('Historical and current timing selection sources differ.')
    id_map = {r['canonical_id']: r for r in identities}
    cache, jobs = {}, []
    def item(role, relative):
        p = source(root, relative)
        if p.is_file() and relative not in cache:
            cache[relative] = snapshot(p)
        return dict(role=role, path=relative, sha256=cache.get(relative, {}).get('sha256'))
    for r in sorted(raw, key=lambda x: x['path']):
        if r['primary_export'] != 'True' or not r['task']:
            continue
        identity = id_map[r['canonical_id']]
        calibration = json.loads(identity['calibration'])
        links = [s for s in stages if s['canonical_id'] == r['canonical_id']
                 and s['motion_filename'] == r['filename'] and s['is_task'] == 'True']
        sources = [item('motion', r['path']), item('mvc', identity['mvc_path'])]
        unresolved = ['SUBJECT_IDENTITY_UNCONFIRMED', 'TASK_CONDITION_FROM_AUDIT_PENDING_DESIGN',
                      'FORMAL_METHOD_PARAMETERS_UNRESOLVED']
        for role in ('tpose_elbow', 'tpose_hand'):
            candidates = calibration.get(role, [])
            if len(candidates) == 1:
                sources.append(item(role, candidates[0]))
            else:
                unresolved.append('CALIBRATION_SOURCE_AMBIGUOUS_' + role)
        if r['system'] == 'Vicon':
            sources.append(item('emg', r['path']))
        elif len(links) == 1:
            matches = [e for e in emgs if e['canonical_id'] == r['canonical_id']
                       and e['filename'] == links[0]['emg_filename']]
            if len(matches) == 1:
                sources.append(item('emg', matches[0]['path']))
            else:
                unresolved.append('EMG_SOURCE_ABSENT_OR_AMBIGUOUS')
        else:
            unresolved.append('STAGING_LINK_ABSENT_OR_AMBIGUOUS')
        job_id = 'job_' + hashlib.sha256(r['path'].encode('utf-8')).hexdigest()[:20]
        jobs.append(dict(job_id=job_id, source_identity=r['canonical_id'], system=r['system'],
            task=r['task'], condition=r['mouse'], capture_trial=r['trial'],
            staging_trial=links[0]['staging_trial'] if len(links) == 1 else None,
            staging_links=links, raw_inventory_record=r, sources=sources, unresolved=unresolved))
    selected, selected_records, branch_candidates = [], [], []
    for old in baseline_selection:
        matches = [j for j in jobs if any(s['role'] == 'motion' and s['path'] == old['sources']['motion'] for s in j['sources'])]
        if len(matches) != 1:
            raise ValueError('Existing selection cannot be resolved uniquely.')
        selected.append(matches[0]['job_id'])
        selected_records.append(dict(job_id=matches[0]['job_id'], prior_selection=old,
                                     rule='Preserved prior explicit selection.'))
    # Coverage proposals use audit task names only, never result quality. No new identity assertions.
    for system, task in sorted({(j['system'], j['task']) for j in jobs}):
        candidates = [j for j in jobs if j['system'] == system and j['task'] == task
                      and {'motion', 'emg', 'mvc', 'tpose_elbow', 'tpose_hand'} <= {s['role'] for s in j['sources']}
                      and all(s['sha256'] for s in j['sources'])]
        existing = [j for j in candidates if j['job_id'] in selected]
        chosen = existing[0] if existing else (candidates[0] if candidates else None)
        branch_candidates.append(dict(system=system, task=task, job_id=chosen['job_id'] if chosen else None,
            status='SOURCE_COMPLETE_CANDIDATE_METHOD_UNRESOLVED' if chosen else 'NO_COMPLETE_CANDIDATE',
            rule='Preserve existing selection, otherwise first audit motion path with all five source roles; no signal QC.'))
        if chosen and chosen['job_id'] not in selected:
            selected.append(chosen['job_id'])
    manifest = dict(schema_version=1, candidate=CANDIDATE, expected_subject_count=12,
        source_identities=identities, subjects=[], jobs=jobs, selection=selected,
        baseline_selection=selected_records, branch_candidates=branch_candidates,
        expected_trials_from_audit=expectations, expected_conditions_from_audit=conditions,
        expectation_status='PROVISIONAL_AUDIT_RULES_NOT_CONFIRMED_RESEARCH_DESIGN',
        identity_status='DIRECTORY_PROVENANCE_ONLY_NO_PERSON_MAPPING',
        readiness={g: dict(implementation='SEE_UNIT_VERIFY', files='PARTIAL', method='UNRESOLVED',
                           evidence='Repository READINESS.md and referenced study archives') for g in GATES},
        method=None, metric_archives=[], comparison_pairs=[], tolerances=[],
        inclusion_rule='Enumerate every primary audit task source. No scientific inclusion/exclusion is inferred. Expected labels remain a separate provisional table.',
        retry_of=None)
    dump(out / 'cohort_manifest.json', manifest)
    dump(out / 'inputs_before.json', cache)
    dump(out / 'selection_coverage.json', branch_candidates)
    for name in ('REPORT.md', 'audit_summary.json'):
        # Preserve evidence reference/hash; do not copy participant-bearing prose into the repository.
        p = audit / name
        if p.exists(): p.read_bytes()
    return manifest, cache


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args(argv)
    root = a.data_root.absolute()
    try:
        if root.resolve().is_relative_to(REPO) or REPO.is_relative_to(root.resolve()):
            raise ValueError('Separate research root required.')
        out = new_archive(root, a.output)
    except Exception:
        print('REJECTED_BEFORE_START')
        return 2
    try:
        run = provenance()
        manifest, before = prepare(root, out)
        mp = out / 'cohort_manifest.json'
        stages, trial_results = [], []
        for action in ('preflight', 'cohort', 'summarize', 'statistics', 'compare'):
            target = out / (action + '_01')
            code = research_stage(action, root, mp, target)
            if code != 3:
                raise ValueError('Expected clean blocked diagnostic stage.')
            verify_archive(target)
            stages.append(dict(action=action, path=target.relative_to(root).as_posix(),
                               exit_code=code, seal_sha256=sha(target / 'FINAL_HASHES.json')))
        for i, job_id in enumerate(manifest['selection'], 1):
            target = out / ('trial_' + str(i).zfill(2))
            code = research_stage('trial', root, mp, target, job_id=job_id)
            if code != 3:
                raise ValueError('Selected trial did not produce expected blocked diagnostic.')
            verify_archive(target)
            trial_results.append(dict(job_id=job_id, path=target.relative_to(root).as_posix(),
                exit_code=code, seal_sha256=sha(target / 'FINAL_HASHES.json')))
        after = {name: snapshot(source(root, name)) for name in before}
        if after != before:
            raise ValueError('Source changed during diagnostic phase.')
        dump(out / 'inputs_after.json', after)
        dump(out / 'run.json', dict(provenance=run, status='DIAGNOSTIC_COMPLETE_RESEARCH_BLOCKED',
             phase_tools={p.name: sha(p) for p in (HERE / 'prepare_study.py', HERE / 'independent.py')},
             stages=stages, trials=trial_results, formal_usable=False, science_executed=False,
             actual_included_subjects=[], actual_included_trials=[], statistics_method=None,
             historical_five_comparisons='NOT_RUN_UNCHANGED', source_snapshots_equal=True))
        report = '''# 完整重現 readiness 與 cohort 診斷

這是來源與執行門檻報告，不是研究計算結果。沒有真實訊號濾波、校正、iMVC、研究指標或統計。
cohort_manifest 保留所有原始任務來源、來源身分、別名、錄製／分期兩套標籤、既有 selection 及按固定來源規則補足的 task 分支候選。
subjects 為空：十二筆資料夾來源尚無認證研究對象 mapping。expected_trials／conditions 是舊盤點的暫定規則，與實際 sources 分開，不能把缺標籤認作確認缺試次。
逐工作狀態見 cohort_01/preflight.json；來源缺件／歧義與方法未決保留，不以空檔／零值代表成功。trial_* 是門檻拒絕紀錄，不是完整單試次通過。
summarize／statistics／compare 保留沒有核可指標輸入、研究設計／方法／正式配對及容差的狀態；實際納入集合為空，不產生 p 值／效果量／CI。
舊工作簿只讀；現存 MVC formula/cache 的檔案診斷引用既有 _04 與 loading_03，不自行接受 cache。指紋／列位只作線索，沒有正式數值 pairs。
比較層次：來源覆蓋見 manifest 與舊 audit workbook_coverage；方法／窗／單位未認證；中間／最終數值、彙整／統計及圖表數值／呈現全部 NOT_EXECUTED。
source_revalidation 逐項保留歷史 source hash 與現存 bytes 差異；封存輸出一致不等於原來源或方法已證實，不對差異給未有依據的因果結論。
下一步依 repo READINESS 補正式名冊／來源 mapping、原 MVC／校正姿勢／通道貼點／公式策略、正式窗與 missing／同步延遲／重取樣、峰／頻譜／ellipse 定義及研究者方法判定。
取得依據後需新增正式 task adapter 的增量 SPEC／VERIFY，完成每套全部 task 輸出與圖表、中間索引／單位／分母及獨立重讀封存；之後才能全批及正式統計。現階段授權已存在，無須再申請研究範圍授權。
所有來源與舊成功／INCOMPLETE 保留。Delsys 官方轉換來源接受，舊五項 NOT_RUN 不變。
'''
        (out / 'REPORT.md').write_text(report, encoding='utf-8', newline='\n')
        from independent import check
        dump(out / 'independent_verification.json', check(root, out))
        seal(out)
        print('DIAGNOSTIC_ARCHIVE_SEALED_RESEARCH_BLOCKED')
        return 0
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_DIAGNOSTIC_STAGE')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
