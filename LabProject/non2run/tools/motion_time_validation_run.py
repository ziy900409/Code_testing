"""Append-only private reference audit/validation entry; no Score model imports or calls."""
import argparse
from collections import Counter
import csv
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
from motion_time_validation import raw_speed, compare, reference_quality, split_quality
from motion_time_structure import locate_mouse
from performance_motion_sources import point_data
from reproduction_io import load, dump, source, sha, snapshot, new_archive, seal, verify_archive, no_links
from motion_reference_inventory import inventory

UNIT = Path(__file__).resolve().parents[1]
HERE = UNIT/'verification/motion_time_validation'


def write(path, text):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:f.write(text)


def table(path, rows):
    if not rows:return write(path, '')
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys);w.writeheader()
        w.writerows({k:json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k,v in r.items()} for r in rows)


def verify_upstream(root, config):
    delivery = source(root, config['upstream_delivery'])
    verify_archive(delivery, config['upstream_delivery_seal'])
    if load(delivery/'run.json')['status'] != 'PASS_MOTION_TIME_STRUCTURE_FEASIBILITY_DELIVERY':
        raise ValueError('UPSTREAM_DELIVERY_NOT_PASS')
    refs = load(delivery/'references.json')
    roles = {r['role']:r for r in refs}
    if len(roles) != len(refs):raise ValueError('DUPLICATE_REFERENCE_ROLE')
    for r in refs:verify_archive(source(root, r['path']), r['seal_sha256'])
    report = source(root, roles['motion_only_feasibility']['path'])
    validation = source(root, roles['postseal_independent_validation']['path'])
    rr, vr = load(report/'run.json'), load(validation/'run.json')
    if (rr['status'] != 'MOTION_TIME_STRUCTURE_FEASIBILITY_COMPLETE'
            or vr['status'] != 'PASS_MOTION_TIME_STRUCTURE_POSTSEAL_VALIDATION'
            or vr['report'] != roles['motion_only_feasibility']['path']
            or vr['report_seal_sha256'] != roles['motion_only_feasibility']['seal_sha256']
            or rr['estimated_new_score_associations'] is not False
            or not all(c['passed'] for c in load(validation/'checks.json'))):
        raise ValueError('UPSTREAM_REPORT_VALIDATION_MISMATCH')
    # Also verify nested, explicitly pinned references in the original manifest.
    nested = load(report/'source_manifest.json')['references']
    for r in nested:verify_archive(source(root, r['path']), r['seal_sha256'])
    return report, [dict(role='entry_delivery', path=config['upstream_delivery'], seal_sha256=config['upstream_delivery_seal']), *refs, *nested]


def freeze(out):
    code = out/'code'
    shutil.copytree(UNIT/'tools', code/'tools', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(UNIT/'tests', code/'tests', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(HERE, code/'verification/motion_time_validation',
        ignore=shutil.ignore_patterns('__pycache__', 'evidence_*', 'BASELINE.json'))
    shutil.copyfile(UNIT/'requirements-analysis.lock', code/'requirements-analysis.lock')
    def git(*args):
        p = subprocess.run(['git', *args], cwd=UNIT, capture_output=True)
        return p.stdout.decode('utf-8', 'replace').strip() if p.returncode == 0 else 'FROZEN_REPLAY_NO_GIT'
    dump(out/'code_version.json', dict(head=git('rev-parse', 'HEAD'), base_implementation_commit='4ac5334',
        python=sys.version, executable=sys.executable,
        packages=dict(sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions())),
        code={p.relative_to(code).as_posix():sha(p) for p in code.rglob('*') if p.is_file()},
        git_autocrlf=git('config', '--get', 'core.autocrlf'),
        bytes_policy='Copies use copyfile/copytree bytes; unit .gitattributes -text; no stage/commit/push.'))


def command(out, args):
    def q(value):return "'"+str(value).replace("'", "''")+"'"
    cmd = '& '+q(sys.executable)+' -B '+q(out/'code/tools/motion_time_validation_run.py')+' '+args.mode
    cmd += ' --data-root '+q(args.data_root)+' --output '+q(out.parent/(out.name+'_REPLAY_NEW_NAME'))
    if args.mode == 'audit':cmd += ' --engineering '+q(out/'engineering')
    if args.manifest:cmd += ' --manifest '+q(args.manifest)
    if args.report:cmd += ' --report '+q(args.report)+' --report-seal '+q(args.report_seal)
    write(out/'RUN.ps1', '# Frozen code; use same .venv-analysis and an unused output path.\n'+cmd+'\n')


def contact_sheets(root, out, images):
    from PIL import Image, ImageOps, ImageDraw
    chosen = []
    for prefix in ('photo/', '2.Video/'):
        group = [r for r in images if r['path'].startswith(prefix) and 'error' not in r]
        if group:
            chosen.extend(group[int(i)] for i in np.linspace(0, len(group)-1, min(12, len(group))))
    if not chosen:return
    canvas = Image.new('RGB', (1200, 250*((len(chosen)+3)//4)), 'white');draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(chosen):
        with Image.open(source(root, r['path'])) as im:
            thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'), (294, 220))
            x, y = (i % 4)*300, (i//4)*250;canvas.paste(thumb, (x, y));draw.text((x+4, y+222), f'Sample {i+1} (unmapped)', fill='black')
    canvas.save(out/'visual_contact_sheet.png')
    dump(out/'visual_samples.json', chosen)


def audit(root, out, args, config):
    report, refs = verify_upstream(root, config)
    print('PASS_UPSTREAM_SEALS_AND_POSTSEAL_LINK', flush=True)
    # Explicit source hashes from the accepted report; no score cells are read.
    manifest = load(report/'source_manifest.json')
    expected = manifest['inputs_before']
    before = {}
    for name, old in expected.items():
        now = snapshot(source(root, name))
        if now['sha256'] != old['sha256']:raise ValueError('LEGACY_INPUT_HASH_CHANGED')
        before[name] = now
    eng = args.engineering.resolve()
    e = load(eng/'run.json')
    if e['status'] != 'PASS_SYNTHETIC_ENGINEERING':raise ValueError('ENGINEERING_NOT_PASS')
    for name, digest in e['sources'].items():
        if sha(source(UNIT, name)) != digest:raise ValueError('ENGINEERING_SOURCE_CHANGED')
    shutil.copytree(eng, out/'engineering')
    result = inventory(root, progress=lambda s:print(s, flush=True))
    for key in ('c3d', 'calibration', 'documents', 'video', 'images'):
        dump(out/(key+'_inventory.json'), result[key])
    contact_sheets(root, out, result['images'])
    # Record complete availability criteria, not guessed labels from names.
    dump(out/'reference_inventory.json', {k:v for k,v in result.items() if k not in ('consumed_sources', 'documents')})
    legacy = load(report/'recordings.json')
    recordings = []
    for r in legacy:
        row = {k:r.get(k) for k in ('job_id', 'system', 'task', 'condition', 'capture_trial', 'path', 'sha256',
            'fs', 'raw_indices', 'interval_indices', 'source_unit', 'length_to_mm', 'start_1based',
            'analysis_seconds', 'exposure_s', 'minimum_move_samples')}
        row.update(legacy_computation_status=r['status'], legacy_reason=r.get('reason'),
            independent_reference_status='NOT_ESTIMABLE_NO_CONFIRMED_INDEPENDENT_REFERENCE',
            low_speed_fraction_reliability='NOT_ESTABLISHED', moving_speed_median_reliability='NOT_ESTABLISHED',
            method_status='PROVISIONAL', speed_error_mm_s=None, low_fraction_error=None,
            moving_median_error_mm_s=None, boundary_error_s=None,
            score_association_status='NOT_ASSESSED_THIS_STAGE')
        recordings.append(row)
    dump(out/'recording_validation.json', recordings);table(out/'recording_validation.csv', recordings)
    reasons = Counter(r['independent_reference_status'] for r in recordings)
    dump(out/'not_estimable_reasons.json', dict(recordings=dict(reasons),
        legacy_computation=dict(Counter(r['legacy_computation_status'] for r in recordings)),
        reference_blockers=['NO_CONFIRMED_STATIONARY_MOUSE_INTERVAL', 'NO_MEASURED_KNOWN_SPEED_RECORD',
            'NO_VERIFIED_C3D_REFERENCE_IDENTITY', 'NO_VERIFIED_TIME_MAPPING_AND_ERROR_BOUND',
            'NO_REFERENCE_SPATIAL_TEMPORAL_PRECISION_BUDGET', 'HISTORICAL_CONFIGURATION_COMPATIBILITY_UNCONFIRMED',
            'METHOD_ACCEPTANCE_TOLERANCES_UNSET', 'NO_DISJOINT_SETTING_ACCEPTANCE_RECORDINGS']))
    dump(out/'legacy_numeric_reuse.json', dict(report=refs[1], recomputed=False,
        files={name:sha(report/name) for name in ('recordings.json', 'threshold_sensitivity.json', 'perturbation_sensitivity.json')},
        thresholds_preserved_mm_s=[1, 2, 5, 10, 20, 50], new_score_associations=False))
    for name in ('SPEC.md', 'SPEC_02.md', 'analysis_config.json', 'analysis_config_02.json', 'COLLECTION_PLAN.md', 'FORMAT.md', 'template.json', 'README.md'):
        shutil.copyfile(HERE/name, out/name)
    dump(out/'references.json', refs)
    all_before = {**before, **result['consumed_sources']}
    dump(out/'inputs_before.json', all_before)
    after = {name:snapshot(source(root, name)) for name in all_before}
    assert after == all_before, 'SOURCE_BYTES_OR_METADATA_CHANGED'
    dump(out/'inputs_after.json', after)
    verify_upstream(root, config)
    dump(out/'preservation.json', dict(source_full_hashes_and_metadata_unchanged=True, sources=len(after),
        original_references_seals_unchanged=True, old_results_not_reestimated=True))
    counts = dict(c3d=len(result['c3d']), static_named=sum(r['filename_candidate_only'] for r in result['c3d']),
        calibration=len(result['calibration']), operations=len(result['documents']), video=len(result['video']),
        images=len(result['images']), confirmed_references=0, recordings=len(recordings),
        legacy_computable=sum(r['status'] == 'COMPUTED_PROVISIONAL' for r in legacy),
        unresolved_metadata=sum(r['metadata_status'] == 'UNRESOLVED' for r in result['c3d']))
    dump(out/'audit_summary.json', counts)
    write(out/'RESEARCHER_FACTS.md', '''# 待研究者確認的實驗事實

| 事實 | 需要的紀錄 | 目前狀態／回答 |
|---|---|---|
| 靜態段滑鼠是否確實固定 | 夾具／獨立觀測及對應C3D hash、明確區間 | 未確認 |
| 是否錄過已知位移或速度 | 實際編碼器量測、精度與操作日誌；非指令值 | 未確認 |
| 影片與哪一C3D同錄製 | 錄製ID／同步事件原始紀錄；非相似檔名 | 未確認 |
| 時間映射及其誤差 | 至少兩fit、一獨立check、漂移及標註誤差界 | 未確認 |
| 當年相機／校正／fs／標記／追蹤處理 | 原校正、設定及處理履歷；是否預先平滑 | 部分metadata可讀，物理相容性未確認 |
| 參考空間時間精度 | 證書、尺度、曝光、遮擋與標註誤差 | 未確認 |
| 方法誤差預算及用途 | 速度、比例、邊界、持續時間與參考容差 | 待判定；status.judge留白 |

以上缺項不以AI推斷補齊。新配置補錄只證明新配置可行性，不能直接驗證舊研究錄製。
''')
    text = f'''# 動作時間結構的獨立分段驗證與可行性分析

工程層通過；現有獨立參考不足；方法層 PROVISIONAL。本輪未計算任何新 Score 關聯，全部關聯仍為未評估。

盤點原生C3D {counts['c3d']}份、檔名候選靜態／校正 {counts['static_named']}份、相機／校正／側錄設定 {counts['calibration']}份、操作／說明文件 {counts['operations']}份、影片 {counts['video']}份及照片／截圖 {counts['images']}份。原錄製母集合 {counts['recordings']}筆，其中 {counts['legacy_computable']}筆沿既有結果可算速度；本輪不重估舊主分析、SmallFlick M2或缺失。

## 參考可用性及可回答範圍

已確認可作獨立定量真值的參考為0。C3D與相機側錄提供原生fs、標籤、配置線索；操作文件及影像保留於清單，不能單憑檔名、姿勢、游標或名義影格率建立速度真值。
靜止、已知慢速、較快速度、切換及短片段均缺可核實的實體操作、同錄製識別與精度／時間誤差界。故不執行無真值的真實準確率計算。
缺參考不等於證明方法失敗；也不等於證明方法有效。可確認的範圍是程式契約、既有來源完整性、參考檢查機制及合成情境表現。

文件以原生Office XML／儲存格唯讀擷取，保留locator；目前環境無既有PDF解析器、影像OCR及影片解碼器，未安裝依賴。PDF、影片內容與未檢視影像不能據此宣稱不存在額外紀錄。影片只讀容器Info／Tracks；接觸表只作配置線索，不提供時間或速度真值。
未解metadata C3D {counts['unresolved_metadata']}份原因逐筆保存。原始packed第四座標只作有效性，不當成精度量級。剛性距離變化不涵蓋共同平移，也不代表手指皮膚全部誤差。

## 工程、參考與方法分開

工程證據見 engineering/run.json、checks.json、independent_checks.json、mutations.json及regression.json；M0、assertion failures、errors及exit分欄，崩潰不算攔截。repository包裝引用同一合成案例，不冒稱第二個獨立測試集。
獨立數值核對使用BA filtfilt、逐元素分段及純量分母／中位數／區間分割。合成已知真值及假設雜訊不能替代實驗參考。
參考檢查獨立性、hash身分、原生軸、同步fit/check、誤差界、設定／驗收分割及配置；仍須由研究者核實證據內容。所有方法容忍度與參考精度要求為null，不把工程容差升格。

## 門檻、規則與時序

保留1/2/5/10/20/50 mm/s全部舊結果，沒有獨立支持的較窄範圍與主要T。操作性低速是規則處理後的低速區間，用途僅為動作時間結構候選量測，不命名為瞄準、修正、擊發或停穩。
先取原窗、一次二階12.468827930174562 Hz雙向濾波、前向水平質心速度；時間分母(N−1)/fs。先合併內部<0.05秒低速缺口，再去除<0.10秒移動島，等號保留；窗首尾censored。上述門檻及片段規則全部暫定。
速度非零不代表高於T；參考誤差跨T時分類不可估，低於T的真實位移不是漏檢。時間誤差跨切換的區間亦不可判。nominal誤差與完整確定覆蓋的誤差分開。
時序PNG／SVG與原生fs、獨立／共同平移擾動示例見 engineering/figures，均明示 SYNTHETIC ONLY。T=5只是圖示，不是新選定門檻。真實資料無確認參考，故不呈現假造真值時序。

## 六項研究回答

1. 已確認可用的獨立定量參考：無；原生中繼資料、配置與影像只供可用性查核。
2. 兩項指標工程上可依定義計算；真實低速比例與移動段速度中位數的可靠性目前不能確認。
3. 本輪合成工程驗收通過；實驗驗證不可估來自參考／同步／精度不足。方法適用性尚未判定，沒有將不可估寫成方法失敗。
4. 六T、0.10秒去島、0.05秒合併及濾波／邊界均缺獨立研究驗收支持，保持暫定；不存在新主要T。
5. 合成與未來新配置證據不能自動外推舊錄製；須證明當年配置與處理相容，兩儀器保持未確認可比。
6. 尚不具備另開下一階段Score關聯規格的條件；先取得獨立參考、誤差預算、分離驗收及研究者方法判定。

## 補錄與重播

最小方案見 COLLECTION_PLAN.md；可機讀欄位與同步規則見 FORMAT.md、template.json；待確認事實集中 RESEARCHER_FACTS.md。補錄資料到位後可直接執行 reference-check／references，命令見 README.md。
來源與舊封存前後完整SHA256保持一致，詳 preservation.json。版本與套件、凍結code及重播命令見 code_version.json、RUN.ps1；FINAL_HASHES.json保護本階段全部bytes，封存後驗證另建新階段。
'''
    write(out/'REPORT.md', text)
    links = ''.join(f'<li><a href="engineering/{html.escape(r["figure"])}">{html.escape(r["recording_id"])}</a></li>' for r in load(out/'engineering/examples.json'))
    write(out/'REPORT.html', '<!doctype html><meta charset="utf-8"><title>獨立分段驗證</title><style>body{max-width:1100px;margin:2em auto;font:17px sans-serif}pre{white-space:pre-wrap;line-height:1.6}</style><pre>'+html.escape(text)+'</pre><ul>'+links+'</ul>')
    return dict(status='PASS_REFERENCE_FEASIBILITY_AUDIT_REFERENCE_INSUFFICIENT', engineering_passed=True,
        reference_status='REFERENCE_INSUFFICIENT', confirmed_usable_references=0,
        method_status='PROVISIONAL', method_judge=None, score_gate=config['score_gate'],
        estimated_new_score_associations=False, ready_for_score_specification=False,
        source_and_legacy_seals_unchanged=True, counts=counts)


def prepare_reference(root, ref, config, used=None):
    ref = dict(ref);ref.pop('evidence_verified', None)
    role_set = set(); evidence_ok = True; used = {} if used is None else used
    for e in ref.get('evidence', []):
        p = source(root, e['path']); used[e['path']] = snapshot(p)
        if (used[e['path']]['sha256'] != e['sha256'] or e.get('review_status') != 'human_verified'
                or not e.get('confirmed_by')):evidence_ok = False
        role_set.add(e['role'])
    expected = {'identity', 'motion_reference', 'precision', 'synchronization', 'configuration', 'processing'}
    ref['evidence_verified'] = evidence_ok and expected <= role_set
    p = source(root, ref['c3d_path']);used[ref['c3d_path']] = snapshot(p)
    points, residual, native = point_data(p)
    meta = dict(c3d_sha256=used[ref['c3d_path']]['sha256'], fs=native['fs'], raw_indices=ref['raw_indices'],
        system=ref['system'], configuration_id=ref['configuration_id'], first_frame=native['first_frame'],
        source_unit=native['source_unit'], length_to_mm=native['length_to_mm'])
    ix = locate_mouse(native['labels'], ref['system'])
    raw = raw_speed(points[:, ix], residual[:, ix], native['fs'], *ref['raw_indices'],
        native['length_to_mm'], config, ref.get('processing_state'))
    return ref, meta, raw, used


def references(root, out, args, config):
    manifest_path = source(root, args.manifest); data = load(manifest_path)
    refs = data['references'];before = {args.manifest:snapshot(manifest_path)}
    if len({r['recording_id'] for r in refs}) != len(refs):raise ValueError('DUPLICATE_RECORDING_ID')
    split = split_quality(refs)
    policy_checks = []
    try:
        policy_ref = data['policy'];path = source(root, policy_ref['path']);before[policy_ref['path']] = snapshot(path)
        policy = load(path)
        policy_checks = [sha(path) == policy_ref['sha256'], policy['config_sha256'] == sha(HERE/'analysis_config_02.json'),
            policy['frozen_before_acceptance'] is True, bool(policy['confirmed_by']),
            set(policy['setting_c3d_sha256']) == {r['c3d_sha256'] for r in refs if r['split'] == 'setting'},
            set(policy['acceptance_c3d_sha256']) == {r['c3d_sha256'] for r in refs if r['split'] == 'acceptance'}]
    except (ValueError, KeyError, TypeError, OSError):pass
    policy_ok = len(policy_checks) == 6 and all(policy_checks)
    rows = []; comparisons = []
    for r in refs:
        try:
            ref, meta, raw, used = prepare_reference(root, r, config, before)
            quality = reference_quality(ref, meta, config)
            rows.append(dict(recording_id=r['recording_id'], meta=meta, split=r['split'], quality=quality,
                scenarios=r.get('scenarios', []), status='REFERENCE_DESCRIPTIVE_ELIGIBLE' if not quality['blockers'] else 'NOT_ESTIMABLE_REFERENCE_INVALID'))
            if args.mode == 'references' and not quality['blockers'] and policy_ok and not split['blockers']:
                for t in config['thresholds_mm_s']:
                    comparisons.append(dict(recording_id=r['recording_id'], split=r['split'], **compare(raw, ref, meta, t, config)))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            rows.append(dict(recording_id=r.get('recording_id'), status='NOT_ESTIMABLE_REFERENCE_INPUT_INVALID',
                reason=type(exc).__name__+':'+str(exc)))
    coverage = {}
    for row in rows:
        if row['status'] != 'REFERENCE_DESCRIPTIVE_ELIGIBLE':continue
        key = '|'.join(str(row['meta'][k]) for k in ('system', 'configuration_id', 'fs'))+'|'+row['split']
        coverage.setdefault(key, set()).update(row['scenarios'])
    required = {'stationary', 'slow', 'fast', 'switch', 'short'}
    coverage = {k:dict(present=sorted(v), missing=sorted(required-v)) for k,v in coverage.items()}
    dump(out/'reference_checks.json', rows);dump(out/'comparisons.json', comparisons)
    table(out/'recording_validation.csv', rows)
    dump(out/'policy_and_splits.json', dict(split=split, policy_verified=policy_ok, scenario_coverage=coverage))
    dump(out/'inputs_before.json', before)
    after = {name:snapshot(source(root, name)) for name in before}
    assert after == before;dump(out/'inputs_after.json', after)
    shutil.copyfile(manifest_path, out/'reference_manifest.json')
    write(out/'REPORT.md', '# 獨立參考檢查／比較\n\n'+
        f'錄製{len(rows)}筆，比較{len(comparisons)}列。政策證據通過={policy_ok}；分割原因={split["blockers"]}。\n\n'+
        '數值只作描述；方法PROVISIONAL、容差待判定、Score永久關閉。參考證據的實驗內容仍由研究者核實。\n'+
        '原始分類、片段規則後分類、nominal與確定覆蓋差異分列 comparisons.json；不可估逐筆保留。\n')
    return dict(status='REFERENCE_CHECK_OR_DESCRIPTIVE_COMPARISON_COMPLETE', references=len(rows), comparisons=len(comparisons),
        split=split, policy_verified=policy_ok, scenario_coverage=coverage, method_status='PROVISIONAL',
        method_acceptance='NOT_ASSESSED_NO_RESEARCHER_JUDGEMENT', estimated_new_score_associations=False)


def validate(root, out, args, config):
    report = source(root, args.report);verify_archive(report, args.report_seal)
    run = load(report/'run.json');assert run['status'] == 'PASS_REFERENCE_FEASIBILITY_AUDIT_REFERENCE_INSUFFICIENT'
    assert run['estimated_new_score_associations'] is False and run['ready_for_score_specification'] is False
    old, _ = verify_upstream(root, config)
    original = load(old/'recordings.json'); rows = load(report/'recording_validation.json')
    assert len(rows) == len(original) and len({r['job_id'] for r in rows}) == len(rows)
    mapping = {r['job_id']:r for r in original}
    with (report/'recording_validation.csv').open(encoding='utf-8-sig', newline='') as f:csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(rows)
    for row, csv_row in zip(rows, csv_rows):
        oldrow = mapping[row['job_id']]
        for key in ('path', 'sha256', 'fs', 'raw_indices', 'interval_indices', 'exposure_s', 'source_unit', 'length_to_mm'):
            assert row[key] == oldrow.get(key)
        assert row['legacy_computation_status'] == oldrow['status']
        assert csv_row['job_id'] == row['job_id']
        assert row['speed_error_mm_s'] is None and row['low_fraction_error'] is None
        if row['legacy_computation_status'] == 'COMPUTED_PROVISIONAL':
            lo, hi = row['raw_indices']; assert row['interval_indices'] == [lo, hi-1]
            assert abs(row['exposure_s']-(hi-lo-1)/row['fs']) < 1e-10
            assert hi-lo == round(row['analysis_seconds']*row['fs'])
    before = load(report/'inputs_before.json')
    after = {name:snapshot(source(root, name)) for name in before};assert before == after
    dump(out/'inputs_after.json', after)
    engineering = load(report/'engineering/run.json')
    checks = load(report/'engineering/independent_checks.json')
    assert len(checks) == engineering['comparisons'] and all(c['scalar_summary_partition_passed'] for c in checks)
    mutations = load(report/'engineering/mutations.json')['rows']
    assert all(r['classification'] == 'assertion_killed' and r['checks']['errors'] == r['repository']['errors'] == 0 for r in mutations[1:])
    assert load(report/'engineering/regression.json')['exit_code'] == 0
    # Validate report links/figures through a different reader.
    from PIL import Image
    figure_checks = []
    for e in load(report/'engineering/examples.json'):
        p = report/'engineering'/e['figure']
        with Image.open(p) as im:assert np.asarray(im).std() > 1
        svg = p.with_suffix('.svg').read_text(encoding='utf-8');assert 'SYNTHETIC ONLY' in svg
        figure_checks.append(dict(path=p.relative_to(report).as_posix(), passed=True))
    dump(out/'checks.json', dict(recordings=len(rows), scalar_axis_checks_passed=True,
        csv_json_identity_passed=True, independent_synthetic_checks=len(checks), figures=figure_checks,
        source_full_hashes_unchanged=True, seals_passed=True,
        limitations='Shares archive hash reader and C3D reader; does not create physical reference truth.'))
    dump(out/'references.json', [dict(role='audit', path=args.report, seal_sha256=args.report_seal)])
    verify_archive(report, args.report_seal)
    return dict(status='PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL', report=args.report,
        report_seal_sha256=args.report_seal, method_status='PROVISIONAL',
        reference_status='REFERENCE_INSUFFICIENT', estimated_new_score_associations=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['audit', 'reference-check', 'references', 'validate'])
    ap.add_argument('--data-root', type=Path, required=True);ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--engineering', type=Path);ap.add_argument('--manifest')
    ap.add_argument('--report');ap.add_argument('--report-seal')
    args = ap.parse_args(argv)
    no_links(args.output.absolute(), args.data_root.absolute())
    root = args.data_root.resolve();output = args.output.resolve()
    if not output.is_relative_to(root/'6.Reproducibility'):raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    if args.mode == 'audit' and args.engineering is None:ap.error('--engineering required')
    if args.mode in ('reference-check', 'references') and not args.manifest:ap.error('--manifest required')
    if args.mode == 'validate' and not (args.report and args.report_seal):ap.error('--report and --report-seal required')
    config = load(HERE/'analysis_config_02.json');out = new_archive(root, output)
    try:
        if args.mode == 'audit':run = audit(root, out, args, config)
        elif args.mode == 'validate':run = validate(root, out, args, config)
        else:run = references(root, out, args, config)
        freeze(out);command(out, args);dump(out/'analysis_config_used.json', config);dump(out/'run.json', run)
        digest = seal(out);print(run['status'], digest, flush=True)
    except Exception:
        write(out/'failure.txt', traceback.format_exc());print('INCOMPLETE_SEE_NEW_STAGE', flush=True)
        return 2
    return 0


if __name__ == '__main__':raise SystemExit(main())
