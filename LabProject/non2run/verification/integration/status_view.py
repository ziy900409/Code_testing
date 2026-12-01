"""Materialize per-source status from the sealed diagnostic, without scientific values."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_io import dump, load, new_archive, provenance, seal, sha, verify_archive


def build(previous):
    verify_archive(previous)
    manifest = load(previous / 'cohort_manifest.json')
    records = load(previous / 'cohort_01/preflight.json')['jobs']
    statuses = {r['job_id']: r for r in records}
    assert len(statuses) == len(manifest['jobs'])
    rows = []
    for identity in manifest['source_identities']:
        canonical = identity['canonical_id']
        jobs = [j for j in manifest['jobs'] if j['source_identity'] == canonical]
        conditions = [r for r in manifest['expected_conditions_from_audit'] if r['canonical_id'] == canonical]
        labels = [r for r in manifest['expected_trials_from_audit'] if r['canonical_id'] == canonical]
        groups = []
        for task, condition in sorted({(j['task'], j['condition']) for j in jobs}):
            subset = [j for j in jobs if j['task'] == task and j['condition'] == condition]
            groups.append(dict(task=task, condition=condition, actual_source_jobs=len(subset),
                work_states=dict(Counter(statuses[j['job_id']]['status'] for j in subset)),
                jobs=[dict(job_id=j['job_id'], capture_trial=j['capture_trial'], staging_trial=j['staging_trial'],
                           source_roles=[s['role'] for s in j['sources']], status=statuses[j['job_id']]['status'],
                           reasons=statuses[j['job_id']]['reasons']) for j in subset]))
        rows.append(dict(source_identity=canonical, system=identity['system'],
            aliases=identity['file_aliases'], person_identity_status=identity['identity_status'],
            research_subject=None, expected_conditions_provisional=conditions, expected_labels_provisional=labels,
            actual_source_jobs=len(jobs), work_states=dict(Counter(statuses[j['job_id']]['status'] for j in jobs)),
            task_condition_statuses=groups, formal_trial_passed=False, formal_subject_passed=False))
    return dict(expected_research_subjects=12, authenticated_subjects=[], source_identity_statuses=rows,
                job_states=dict(Counter(r['status'] for r in records)), all_science_not_executed=True,
                statistical_inclusion=dict(subjects=[], trials=[], method=None),
                comparison=dict(authenticated_pairs=[], numeric_compared=0, causal_conclusions=[],
                    source_coverage='See prior audit workbook_coverage and cohort source/expectation sets.',
                    method_windows_units='UNRESOLVED', intermediate_final_values='NOT_EXECUTED',
                    aggregation_statistics='NOT_EXECUTED', figure_numbers_presentation='NOT_EXECUTED'))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--prior', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args(argv)
    try:
        root = a.data_root.absolute()
        prior = a.prior.absolute()
        if not prior.is_relative_to(root): raise ValueError('Prior outside research root.')
        out = new_archive(root, a.output)
    except Exception:
        print('REJECTED_BEFORE_START')
        return 2
    try:
        prior_seal = sha(prior / 'FINAL_HASHES.json')
        status = build(prior)
        dump(out / 'STATUS.json', status)
        dump(out / 'run.json', dict(status='STATUS_VIEW_COMPLETE_RESEARCH_BLOCKED', provenance=provenance(),
            prior=dict(path=prior.relative_to(root).as_posix(), seal_sha256=prior_seal),
            tool_sha256=sha(Path(__file__)), raw_sources_recomputed=False, science_executed=False,
            note='A derived status view of a sealed diagnostic, not another trial/batch calculation.'))
        assert prior_seal == sha(prior / 'FINAL_HASHES.json')
        text = '''# 十二人需求與來源工作狀態視圖

STATUS.json 按每筆來源身分、task、condition 與 job_id 保存必要來源角色、錄製／分期標籤、狀態與原因。未認證來源與真人關係，不合併別名，research_subject 保持 null。
預期十二研究對象與觀察到的來源資料夾分開；預期條件／試次仍為盤點的 provisional 規則，不宣稱完整研究設計已知。
來源與方法門檻缺件使完整單試次未通過；完整十二人未執行。統計正式納入集合為空、方法未決。舊結果正式配對與數值比較為空，無研究差異或因果結論。
這是對前階段封存的狀態視圖，明示引用 prior seal，不向舊階段追加檔案，也不重跑原來源科學計算。原來源 hash 重驗與獨立核對在 prior 階段。
新舊封存、原工作簿／圖／報告保持；Delsys 官方轉換來源接受，原五項 NOT_RUN 不變。
'''
        (out / 'REPORT.md').write_text(text, encoding='utf-8', newline='\n')
        seal(out)
        print('SEALED_PER_SOURCE_STATUS_VIEW_RESEARCH_BLOCKED')
        return 0
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_STATUS_VIEW')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
